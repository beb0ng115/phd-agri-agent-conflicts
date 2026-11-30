"""Iter 14: POLICY-CI — the agent writes the decision policy as code; a CI harness tests it before release.

Software-engineering flow applied to the advisor (spec -> code -> tests -> gated release):
  spec     the policy must be a JSON decision list in a small rule language over 7 named features
  author   every morning the agent (LLM) sees a profile of this compartment's past days, recent cases with
           their measured outcome and the CI report of the deployed policy, and proposes a new version
  CI       the harness checks the schema, compiles every rule with a whitelisting parser, runs the policy
           on all past days (the regression suite) and reports failures; one fix round if the build breaks
  gate     a candidate is released only if it beats the deployed policy on the regression suite
           (Brier score, margin 0.002); otherwise the deployed version stays
  runtime  decisions of day D are made by the released policy: no LLM call per decision, fully auditable

Online protocol: the policy for day D of a compartment uses cases of that compartment from days < D only.
The same 7 features as the gradient-boosting model tool, so the comparison is 'same evidence'.

Usage:
  python policy_ci.py <timeseries_dir> <out_dir> run <model>[,<model>...]
  python policy_ci.py <timeseries_dir> <out_dir> report
"""
import ast
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ARGS = list(sys.argv)
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import system as SY  # noqa: E402
from agc_cases_v2 import CONTEXT, DEF  # noqa: E402
from llm_runner import call  # noqa: E402

FEATS = SY.FEATS
MAX_RULES = 10
GATE_MARGIN = 0.002
BUDGET_USD = 2.5
LOCK = threading.Lock()
SPENT = [0.0]

FEATURE_DOC = (
    "hour   local hour of the decision (7-17)\n"
    "idx    probe wetness index from the three substrate probes: about 0 = as dry as just before the first shot of the "
    "morning on nearby days, about 1 = as wet as soon after a midday watering (can go below 0 or above 1)\n"
    "h      hours since the last logged irrigation shot\n"
    "rad    outside radiation so far today, MJ/m2\n"
    "drain  cumulative drain today, l/m2\n"
    "irr    cumulative irrigation minutes today\n"
    "dprobe change of the mean probe reading over the last 3 hours (permittivity %, negative = drying)")

SYS_PROMPT = (
    "You are the engineer who maintains the decision policy of an irrigation advisor. The policy is code, not prose: a "
    "decision list that maps seven features to the probability that the pot is short of water. A test harness runs every "
    "version on all past cases of this compartment (outcome measured afterwards by a scale) and releases a new version only "
    "if it beats the deployed one, so write rules that generalise to coming days, not rules that memorise single cases.\n\n"
    "Policy format (reply with ONE JSON object and nothing else):\n"
    "{\"rules\": [{\"when\": \"<condition>\", \"p_dry\": <number 0-1>, \"why\": \"<short reason>\"}, ...], "
    "\"default_p_dry\": <number 0-1>, \"change_note\": \"<what you changed and why, one sentence>\"}\n"
    "Rules are tried in order; the first rule whose condition is true gives p_dry; if none is true, default_p_dry is used. "
    f"At most {MAX_RULES} rules. A condition is a Python-style boolean expression using only the feature names "
    "hour, idx, h, rad, drain, irr, dprobe, numbers, + - * /, comparisons, and / or / not, and abs(), min(), max(). "
    "Use graded probabilities (for example 0.1, 0.3, 0.7, 0.9), not only 0 and 1: p_dry should be the share of similar past "
    "cases that were short of water.")

ALLOWED_NODES = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.UAdd, ast.BinOp, ast.Add,
                 ast.Sub, ast.Mult, ast.Div, ast.Compare, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq, ast.Name,
                 ast.Load, ast.Constant, ast.Call)
ALLOWED_FUNCS = {"abs": abs, "min": min, "max": max}


def compile_condition(expr):
    """Whitelisting compiler for one rule condition; raises ValueError with a message the agent can act on."""
    if not isinstance(expr, str) or len(expr) > 300:
        raise ValueError("condition must be a string of at most 300 characters")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"syntax error in condition '{expr}': {e.msg}") from e
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise ValueError(f"'{type(node).__name__}' is not allowed in condition '{expr}'")
        if isinstance(node, ast.Name) and node.id not in FEATS and node.id not in ALLOWED_FUNCS:
            raise ValueError(f"unknown name '{node.id}' in condition '{expr}'")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in ALLOWED_FUNCS):
            raise ValueError(f"only abs(), min(), max() may be called in condition '{expr}'")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ValueError(f"only numbers are allowed as constants in condition '{expr}'")
    return compile(tree, "<rule>", "eval")


def build_policy(obj):
    """Schema check + compile. Returns a callable policy dict or raises ValueError (the 'build error')."""
    if not isinstance(obj, dict) or not isinstance(obj.get("rules"), list):
        raise ValueError("top level must be an object with a 'rules' list")
    if len(obj["rules"]) > MAX_RULES:
        raise ValueError(f"too many rules ({len(obj['rules'])}); at most {MAX_RULES}")
    try:
        default = float(obj.get("default_p_dry"))
    except (TypeError, ValueError) as e:
        raise ValueError("default_p_dry must be a number between 0 and 1") from e
    if not 0 <= default <= 1:
        raise ValueError("default_p_dry must be between 0 and 1")
    rules = []
    for i, r in enumerate(obj["rules"]):
        if not isinstance(r, dict) or "when" not in r or "p_dry" not in r:
            raise ValueError(f"rule {i + 1} needs 'when' and 'p_dry'")
        try:
            p = float(r["p_dry"])
        except (TypeError, ValueError) as e:
            raise ValueError(f"rule {i + 1}: p_dry must be a number") from e
        if not 0 <= p <= 1:
            raise ValueError(f"rule {i + 1}: p_dry must be between 0 and 1")
        rules.append((compile_condition(r["when"]), p, r["when"]))
    return {"rules": rules, "default": default, "src": obj}


def run_policy(pol, X):
    """Probability and index of the firing rule (-1 = default) for every row of X (DataFrame with FEATS)."""
    ps, fired = [], []
    for row in X[FEATS].astype(float).itertuples(index=False):
        env = dict(zip(FEATS, row))
        p, k = pol["default"], -1
        for i, (code, pr, _) in enumerate(pol["rules"]):
            try:
                ok = bool(eval(code, {"__builtins__": {}}, {**ALLOWED_FUNCS, **env}))  # noqa: S307 - whitelisted AST
            except ZeroDivisionError:
                ok = False
            if ok:
                p, k = pr, i
                break
        ps.append(p); fired.append(k)
    return np.array(ps), np.array(fired)


def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def case_rows(H, extra=None):
    cols = ["date", "hour", "idx", "h", "rad", "drain", "irr", "dprobe"] + (list(extra) if extra else []) + ["outcome"]
    lines = ["\t".join(cols)]
    for r in H.itertuples():
        v = [f"{r.t:%m-%d}", f"{int(r.hour)}", f"{r.idx:.2f}", f"{r.h:.1f}", f"{r.rad:.1f}", f"{r.drain:.2f}", f"{r.irr:.0f}", f"{r.dprobe:+.2f}"]
        if extra:
            v += [str(getattr(r, e)) for e in extra]
        lines.append("\t".join(v + ["SHORT" if r.dry else "adequate"]))
    return "\n".join(lines)


def profile(H):
    sh, ad = H[H.dry == 1], H[H.dry == 0]
    out = [f"Past record of this compartment: {len(H)} decision hours on {H.day.nunique()} days; "
           f"{H.dry.mean():.0%} were SHORT of water.",
           "Share SHORT by hour: " + ", ".join(f"{int(h)}h {g.dry.mean():.0%}" for h, g in H.groupby("hour")) + ".",
           "Feature quantiles (10% / 50% / 90%) for SHORT vs ADEQUATE cases:"]
    for f in FEATS[1:]:
        q = lambda g: " / ".join(f"{x:.2f}" for x in g[f].quantile([0.1, 0.5, 0.9])) if len(g) else "n/a"  # noqa: E731
        out.append(f"  {f}: SHORT {q(sh)} | ADEQUATE {q(ad)}")
    return "\n".join(out)


def ci_report(pol, H):
    p, fired = run_policy(pol, H)
    y = H.dry.values
    dec = (p >= 0.5).astype(int)
    lines = [f"CI report of the deployed policy on all {len(H)} past cases: Brier score {brier(p, y):.3f} (lower is better; "
             f"always answering the base rate gives {brier(np.full(len(y), y.mean()), y):.3f}), error rate {np.mean(dec != y):.2f}, "
             f"missed SHORT {np.mean(dec[y == 1] == 0) if (y == 1).any() else 0:.2f}, false 'short' {np.mean(dec[y == 0] == 1) if (y == 0).any() else 0:.2f}.",
             "Per rule (cases matched, measured share SHORT, your p_dry):"]
    for i, (_, pr, src) in enumerate(pol["rules"]):
        m = fired == i
        lines.append(f"  rule {i + 1} [{src}]: n = {m.sum()}, share SHORT = {y[m].mean():.2f}, p_dry = {pr:.2f}" if m.any()
                     else f"  rule {i + 1} [{src}]: never fired")
    m = fired == -1
    lines.append(f"  default: n = {m.sum()}, share SHORT = {y[m].mean():.2f}, p_dry = {pol['default']:.2f}" if m.any() else "  default: never used")
    G = H.assign(p=p, rule=np.where(fired >= 0, fired + 1, 0)).copy()
    G["miss"] = (G.p - G.dry).abs()
    recent = G[G.day >= sorted(G.day.unique())[-7:][0]]
    worst = recent.sort_values("miss", ascending=False).head(15).sort_values("t")
    worst = worst.assign(p_dry_given=worst.p.map(lambda x: f"{x:.2f}"), rule_fired=worst.rule.map(lambda k: f"rule{k}" if k else "default"))
    lines.append("Failing tests - the 15 worst-predicted cases of the last 7 days:\n" + case_rows(worst, ["rule_fired", "p_dry_given"]))
    return "\n".join(lines)


class Cache:
    def __init__(self, path):
        self.path, self.d = Path(path), {}
        if self.path.exists():
            for line in open(self.path):
                r = json.loads(line); self.d[r["key"]] = r
        self.fh = open(self.path, "a")

    def get(self, key, model, sys_, user):
        key = key + "|" + hashlib.sha1((sys_ + user).encode()).hexdigest()[:10]
        if key in self.d:
            return self.d[key]
        if SPENT[0] > BUDGET_USD:
            return {"key": key, "raw": "", "cost": 0.0, "error": "budget"}
        j = call(model, sys_, user)
        import datetime
        r = {"key": key, "raw": j.get("result") or "", "cost": j.get("total_cost_usd", 0.0) or 0.0, "error": j.get("error"),
             "model": model, "ts": datetime.datetime.now().isoformat(timespec="seconds")}
        with LOCK:
            SPENT[0] += r["cost"]
            if not r["error"]:
                self.d[key] = r
                self.fh.write(json.dumps(r) + "\n"); self.fh.flush()
                # full prompt of every new call, for traceability (side file next to the call log)
                with open(str(self.path) + ".prompts.jsonl", "a") as pf:
                    pf.write(json.dumps({"key": key, "model": model, "ts": r["ts"], "system": sys_, "user": user}) + "\n")
        return r


def parse_json(t):
    import re
    m = re.search(r"\{.*\}", t or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except Exception:  # noqa: BLE001
        return None


REVIEW_SYS = (
    "You are the code reviewer of an irrigation decision policy (a decision list that gives the probability that a pot is "
    "short of water). You get the candidate policy and how each rule performed on past cases. Request changes when: a rule "
    "matched fewer than 5 past cases or never fired; a rule's p_dry differs from the measured share by more than 0.15 with at "
    "least 10 matched cases; a rule singles out one hour or a narrow value range without a physical reason (it memorises "
    "cases); a rule can never fire because an earlier rule covers it; the default is far from the measured share of the "
    "cases it handles. Approve if none of these apply. Reply with ONE JSON object and nothing else: "
    "{\"approve\": true|false, \"issues\": [\"rule k: what is wrong and what to do\", ...]}")


def chain(C, comp, model, K, out, holdback=0, reviewer=None):
    """One online chain: a policy that is rewritten day by day for one compartment by one author model.
    holdback > 0 (Iter 15): the author does not see the last `holdback` past days; the gate tests on those days.
    reviewer (Iter 15): a second model reviews each candidate before the gate; one revision if changes are requested."""
    tag = model.split("/")[-1].split("@")[0]
    D = C[C.comp == comp].sort_values("t")
    days = sorted(D.day.unique())
    deployed, version, log, preds = None, 0, [], []
    for dy in days[3:]:
        H, T = D[D.day < dy], D[D.day == dy]
        if H.dry.nunique() < 2:
            continue
        gate_set, hd = H, sorted(H.day.unique())
        if holdback and len(hd) >= holdback + 3 and H[H.day < hd[-holdback]].dry.nunique() == 2:
            gate_set, H = H[H.day >= hd[-holdback]], H[H.day < hd[-holdback]]  # from here on H = what the author sees
        recent = H[H.day >= sorted(H.day.unique())[-12:][0]]
        parts = [f"Context: {CONTEXT}", DEF, "Features available to the policy:\n" + FEATURE_DOC, profile(H),
                 f"Cases of the last {recent.day.nunique()} days (outcome measured afterwards):\n" + case_rows(recent)]
        if deployed is None:
            parts.append("There is no policy yet. Write version 1.")
        else:
            parts.append("Deployed policy (version %d):\n%s" % (version, json.dumps(deployed["src"])))
            parts.append(ci_report(deployed, H))
            parts.append("Propose the next version. Fix rules whose p_dry is far from the measured share, split or reorder rules "
                         "that mix SHORT and adequate cases, and remove rules that never fire. If the deployed policy cannot be "
                         "improved, return it unchanged.")
        user = "\n\n".join(parts)
        base = f"{tag}|{comp}|{dy}"
        r = K.get(base + "|propose", model, SYS_PROMPT, user)
        cost, calls, cand, err = r["cost"], 1, None, r.get("error")
        if not err:
            try:
                cand = build_policy(parse_json(r["raw"]))
            except ValueError as e:
                # build broke: one fix round with the compiler message, as a CI run would report it
                r2 = K.get(base + "|fix", model, SYS_PROMPT, user + "\n\nYour previous answer:\n" + r["raw"][:3000] +
                           f"\n\nBUILD FAILED: {e}. Return a corrected policy JSON.")
                cost += r2["cost"]; calls += 1
                try:
                    cand = build_policy(parse_json(r2["raw"]))
                except ValueError as e2:
                    err = f"build failed twice: {e2}"
        status, reviewed = "no candidate", ""
        if cand is not None and reviewer:
            rv = K.get(base + "|review", reviewer, REVIEW_SYS, "Features:\n" + FEATURE_DOC + "\n\nCandidate policy:\n" +
                       json.dumps(cand["src"]) + "\n\n" + ci_report(cand, H).replace("deployed policy", "candidate policy"))
            cost += rv["cost"]; calls += 1
            o = parse_json(rv["raw"]) or {}
            reviewed = "approved"
            if o.get("approve") is False and o.get("issues"):
                reviewed = "changes requested"
                r3 = K.get(base + "|revise", model, SYS_PROMPT, user + "\n\nYour candidate:\n" + json.dumps(cand["src"]) +
                           "\n\nCODE REVIEW - changes requested:\n- " + "\n- ".join(str(x)[:300] for x in o["issues"][:10]) +
                           "\n\nReturn the revised policy JSON.")
                cost += r3["cost"]; calls += 1
                try:
                    cand = build_policy(parse_json(r3["raw"]))
                    reviewed = "changes requested, revised"
                except ValueError:
                    reviewed = "changes requested, revision did not build"
        if cand is not None:
            b_new = brier(run_policy(cand, gate_set)[0], gate_set.dry.values)
            b_old = brier(run_policy(deployed, gate_set)[0], gate_set.dry.values) if deployed is not None else np.inf
            if b_new < b_old - GATE_MARGIN:
                deployed, version, status = cand, version + 1, "released"
            else:
                status = "rejected by gate"
            log.append({"model": tag, "comp": comp, "day": str(dy), "status": status, "version": version, "brier_candidate": b_new,
                        "brier_deployed_before": None if not np.isfinite(b_old) else b_old, "n_rules": len(cand["rules"]), "review": reviewed,
                        "calls": calls, "cost": cost, "policy": json.dumps(cand["src"]) if status == "released" else ""})
        else:
            log.append({"model": tag, "comp": comp, "day": str(dy), "status": f"no candidate ({err})", "version": version,
                        "calls": calls, "cost": cost})
        if deployed is not None:
            p, fired = run_policy(deployed, T)
            for pid, pp, ff in zip(T.pid, p, fired):
                preds.append({"model": tag, "pid": pid, "p_policy": pp, "rule": int(ff), "version": version})
        print(f"{tag} {comp} {dy} {status} v{version} spent {SPENT[0]:.3f}", flush=True)
    pd.DataFrame(log).to_csv(out / f"releases_{tag}_{comp}.csv", index=False)
    pd.DataFrame(preds).to_csv(out / f"preds_{tag}_{comp}.csv", index=False)


def main():
    ts, out, mode = ARGS[1], Path(ARGS[2]), ARGS[3]
    out.mkdir(parents=True, exist_ok=True)
    C = SY.build(ts)
    if mode == "run":
        K = Cache(out / "calls.jsonl")
        models = ARGS[4].split(",")
        hb = int(([x.split("=")[1] for x in ARGS if x.startswith("--holdback=")] or [0])[0])
        review = "--review" in ARGS  # each author is reviewed by the next model in the list
        jobs = [(comp, m, models[(i + 1) % len(models)] if review else None) for i, m in enumerate(models) for comp in SY.COMPS]
        with ThreadPoolExecutor(len(jobs)) as ex:
            list(ex.map(lambda j: chain(C, j[0], j[1], K, out, hb, j[2]), jobs))
        print("USD this run:", round(SPENT[0], 3), "| USD in cache:", round(sum(r["cost"] for r in K.d.values()), 3))
        return
    report(out)


def report(out, d_list=(0.2, 0.35)):
    """Dev subset only. Same scoring as Iter 13: online logistic calibration per compartment (>= 4 past days),
    ask-a-person band tuned online on past days, day-block bootstrap for paired differences."""
    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
    from sklearn.metrics import roc_auc_score  # noqa: PLC0415
    rng = np.random.default_rng(0)
    F = pd.read_csv(out.parent / "calibration_iter6.csv")
    tags = sorted({p.name.split("_")[1] for p in out.glob("preds_*.csv")})
    for tag in tags:
        P = pd.concat([pd.read_csv(p) for p in out.glob(f"preds_{tag}_*.csv")])
        F = F.merge(P[["pid", "p_policy"]].rename(columns={"p_policy": f"pol_{tag}"}), on="pid", how="left")
    agent = ["a_p0", "a_pmean", "a_vote"]
    sets = {"model tool only (no agent)": ["p_gb"], "per-case agent + model tool (Iter 13 best)": agent + ["p_gb"]}
    for tag in tags:
        sets[f"policy[{tag}] only"] = [f"pol_{tag}"]
        sets[f"policy[{tag}] + model tool"] = [f"pol_{tag}", "p_gb"]
        sets[f"policy[{tag}] + per-case agent + model tool"] = [f"pol_{tag}"] + agent + ["p_gb"]
    if len(tags) > 1:
        sets["all policies + model tool"] = [f"pol_{t}" for t in tags] + ["p_gb"]
    allc = sorted({c for v in sets.values() for c in v})
    F = F.dropna(subset=allc).copy()
    cal = {k: pd.Series(np.nan, index=F.index) for k in sets}
    for comp in F.comp.unique():
        for dy in sorted(F[F.comp == comp].day.unique()):
            tr, te = F[(F.comp == comp) & (F.day < dy)], F[(F.comp == comp) & (F.day == dy)]
            if tr.day.nunique() < 4 or tr.dry.nunique() < 2:
                continue
            for k, cols in sets.items():
                cal[k].loc[te.index] = LogisticRegression(max_iter=500).fit(tr[cols].values, tr.dry.values).predict_proba(te[cols].values)[:, 1]
    F = F.assign(**{f"cal::{k}": v for k, v in cal.items()}).dropna(subset=[f"cal::{k}" for k in sets])
    Hs = np.round(np.arange(0, 0.5, 0.05), 2)

    def loss(p, y, h, d):
        return np.where(np.abs(p - 0.5) < h, d, ((p >= 0.5).astype(int) != y).astype(float))
    rows, L = [], {}
    for d in d_list:
        for k in sets:
            c = f"cal::{k}"
            lt = pd.Series(np.nan, index=F.index)
            for comp in F.comp.unique():
                for dy in sorted(F[F.comp == comp].day.unique()):
                    tr, te = F[(F.comp == comp) & (F.day < dy)], F[(F.comp == comp) & (F.day == dy)]
                    if tr.day.nunique() < 3:
                        continue
                    h = min(Hs, key=lambda h: loss(tr[c].values, tr.dry.values, h, d).mean())
                    lt.loc[te.index] = loss(te[c].values, te.dry.values, h, d)
            L[(d, k)] = lt
    dev = F[(F.day_no % 2 == 0) & L[(d_list[0], "model tool only (no agent)")].notna()]
    cl = (dev.comp + "|" + dev.day.astype(str)).values
    u = np.unique(cl)
    idx = {k: np.where(cl == k)[0] for k in u}

    def ci(diff):
        bs = [np.concatenate([diff[idx[k]] for k in rng.choice(u, len(u))]).mean() for _ in range(2000)]
        return f"{diff.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"
    for d in d_list:
        ref = L[(d, "model tool only (no agent)")].loc[dev.index].values
        ref2 = L[(d, "per-case agent + model tool (Iter 13 best)")].loc[dev.index].values
        for k in sets:
            a = L[(d, k)].loc[dev.index].values
            p = dev[f"cal::{k}"].values
            rows.append({"d": d, "system": k, "n": len(dev), "cost": round(a.mean(), 3), "asks": round((a == d).mean(), 2),
                         "AUROC": round(roc_auc_score(dev.dry, p), 3), "no-ask error": round(((p >= 0.5) != dev.dry).mean(), 3),
                         "trigger": round(a[(dev.comp == "trigger").values].mean(), 3), "agrifusion": round(a[(dev.comp == "agrifusion").values].mean(), 3),
                         "vs model tool": ci(a - ref), "vs Iter 13 best": ci(a - ref2)})
    T = pd.DataFrame(rows)
    T.to_csv(out / "iter14_policy_ci_dev.csv", index=False)
    print(T.to_string(index=False))
    print("\nRaw (uncalibrated) no-ask error on the same dev cases:")
    print("  model tool p_gb >= 0.5:", round(((dev.p_gb >= 0.5) != dev.dry).mean(), 3))
    for tag in tags:
        print(f"  policy[{tag}] p >= 0.5:", round(((dev[f'pol_{tag}'] >= 0.5) != dev.dry).mean(), 3),
              "| AUROC raw", round(roc_auc_score(dev.dry, dev[f"pol_{tag}"]), 3))
    print("  model tool AUROC raw", round(roc_auc_score(dev.dry, dev.p_gb), 3))
    R = pd.concat([pd.read_csv(p) for p in out.glob("releases_*.csv")])
    g = R.groupby(["model", "comp"])
    print("\nReleases:\n", pd.DataFrame({"days": g.size(), "released": g.status.apply(lambda s: (s == "released").sum()),
                                         "gate rejected": g.status.apply(lambda s: (s == "rejected by gate").sum()),
                                         "build failures": g.status.apply(lambda s: s.str.startswith("no candidate").sum()),
                                         "calls": g.calls.sum(), "USD": g.cost.sum().round(3)}).to_string())
    last = R[R.status == "released"].sort_values("day").groupby(["model", "comp"]).tail(1)
    for r in last.itertuples():
        print(f"\nLast released policy — {r.model} / {r.comp} (v{r.version}, {r.day}):\n{r.policy}")


if __name__ == "__main__":
    main()
