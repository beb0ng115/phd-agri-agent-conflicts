"""Iter 16: FEATURE-CI — the agent designs the features, the harness fits the numbers and gates the release.

Iters 14-15 showed that agents are weak at writing probabilities by hand. Here the work is split as in a
software team: the agent (designer) proposes derived features as expressions over the 7 base features; code
estimates all numbers (a logistic model on base + derived features); the CI harness compiles each
expression, checks it on past days, and releases a feature set only if it beats the deployed set in
leave-one-day-out validation on past days (Brier score, margin 0.002).

Online protocol: everything for day D of a compartment uses that compartment's days < D only.
Outputs per author model (same file layout as policy_ci.py, so policy_ci.report can score them):
  <out>/lr/  preds: logistic model on base + released agent features   (+ tag 'baseLR-no-agent': base only)
  <out>/gb/  preds: gradient boosting on base + released agent features (the model tool with agent features)

Usage:
  python feature_ci.py <timeseries_dir> <out_dir> run <model>[,<model>...]
"""
import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ARGS = list(sys.argv)
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import policy_ci as PC  # noqa: E402
import system as SY  # noqa: E402
from agc_cases_v2 import CONTEXT, DEF  # noqa: E402

FEATS = SY.FEATS
MAX_FEATS = 8
GATE_MARGIN = 0.002

SYS_PROMPT = (
    "You are the feature designer of an irrigation advisor. A statistical model (logistic regression, fitted by code on past "
    "cases with outcomes measured by a scale) predicts whether a pot is short of water. It already gets seven base features. "
    "Your job is to propose DERIVED features that capture what a linear model on the base features cannot: interactions, "
    "thresholds, ratios, time-of-day effects, physical reasoning about water use (radiation drives uptake; irrigation and "
    "drain show supply; probe trend shows drying). Code fits all coefficients; you never set numbers for probabilities. A test "
    "harness validates each feature set on held-out past days and releases it only if it beats the deployed set, so propose "
    "features with a physical reason, not features that single out individual cases.\n\n"
    "Reply with ONE JSON object and nothing else:\n"
    "{\"features\": [{\"name\": \"<short_snake_case>\", \"expr\": \"<expression>\", \"why\": \"<physical reason>\"}, ...], "
    "\"change_note\": \"<what you changed and why, one sentence>\"}\n"
    f"At most {MAX_FEATS} features. An expression is Python-style arithmetic over the names hour, idx, h, rad, drain, irr, "
    "dprobe with numbers, + - * /, abs(), min(), max(); comparisons and and/or/not are allowed and count as 1 (true) or 0 "
    "(false), e.g. \"(h > 3) * rad\" or \"rad / (irr + 1)\".")


def build_features(obj):
    if not isinstance(obj, dict) or not isinstance(obj.get("features"), list):
        raise ValueError("top level must be an object with a 'features' list")
    if len(obj["features"]) > MAX_FEATS:
        raise ValueError(f"too many features ({len(obj['features'])}); at most {MAX_FEATS}")
    out, seen = [], set()
    for i, f in enumerate(obj["features"]):
        if not isinstance(f, dict) or "expr" not in f:
            raise ValueError(f"feature {i + 1} needs 'name' and 'expr'")
        name = str(f.get("name", f"f{i + 1}"))[:40]
        if name in seen or name in FEATS:
            raise ValueError(f"feature name '{name}' is duplicated or is a base feature name")
        seen.add(name)
        out.append((name, PC.compile_condition(f["expr"]), f["expr"]))
    return {"feats": out, "src": obj}


def compute(fs, X):
    """Matrix of base + derived features. Raises ValueError if a derived feature is unusable on X."""
    B = X[FEATS].astype(float).values
    cols = [B]
    for name, code, src in (fs["feats"] if fs else []):
        v = []
        for row in B:
            try:
                v.append(float(eval(code, {"__builtins__": {}}, {**PC.ALLOWED_FUNCS, **dict(zip(FEATS, row))})))  # noqa: S307
            except ZeroDivisionError:
                v.append(0.0)
        v = np.clip(np.nan_to_num(np.array(v), nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6)
        cols.append(v[:, None])
    return np.hstack(cols)


def fit_lr(Xtr, ytr):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    m = LogisticRegression(max_iter=1000, C=1.0).fit((Xtr - mu) / sd, ytr)
    return lambda X: m.predict_proba((X - mu) / sd)[:, 1], m.coef_[0]


def lodo_brier(fs, H):
    """Leave-one-day-out Brier score of the logistic model with feature set fs on past days H."""
    X, y, days = compute(fs, H), H.dry.values, H.day.values
    p = np.full(len(y), np.nan)
    for dy in np.unique(days):
        tr = days != dy
        if len(np.unique(y[tr])) < 2:
            p[~tr] = y[tr].mean()
            continue
        p[~tr] = fit_lr(X[tr], y[tr])[0](X[~tr])
    return float(np.mean((p - y) ** 2)), p


def ci_report(fs, H, b_dep, p_dep, b_base):
    X, y = compute(fs, H), H.dry.values
    _, coef = fit_lr(X, y)
    names = FEATS + [f[0] for f in fs["feats"]]
    lines = [f"CI report of the deployed feature set on {len(H)} past cases (leave-one-day-out validation): Brier score "
             f"{b_dep:.3f}; base features only {b_base:.3f}; always answering the base rate "
             f"{float(np.mean((y.mean() - y) ** 2)):.3f} (lower is better).",
             "Per feature (standardised coefficient in the fitted model; AUROC of the feature alone, 0.5 = useless):"]
    for j, n in enumerate(names):
        col = X[:, j]
        au = roc_auc_score(y, col) if np.std(col) > 0 else 0.5
        expr = "" if j < len(FEATS) else f" [{fs['feats'][j - len(FEATS)][2]}]"
        lines.append(f"  {n}{expr}: coef {coef[j]:+.2f}, AUROC alone {max(au, 1 - au):.2f}" + (" (constant on past data)" if np.std(col) == 0 else ""))
    G = H.assign(miss=np.abs(p_dep - y), p_model=[f"{x:.2f}" for x in p_dep])
    recent = G[G.day >= sorted(G.day.unique())[-7:][0]]
    worst = recent.sort_values("miss", ascending=False).head(15).sort_values("t")
    lines.append("Failing tests - the 15 worst-predicted cases of the last 7 days (p_model = validated probability short):\n" +
                 PC.case_rows(worst, ["p_model"]))
    return "\n".join(lines)


def chain(C, comp, model, K, out):
    tag = model.split("/")[-1].split("@")[0]
    D = C[C.comp == comp].sort_values("t")
    days = sorted(D.day.unique())
    deployed, version, log, plr, pgb, pbase = None, 0, [], [], [], []
    for dy in days[3:]:
        H, T = D[D.day < dy], D[D.day == dy]
        if H.dry.nunique() < 2:
            continue
        b_base, _ = lodo_brier(None, H)
        b_dep, p_dep = lodo_brier(deployed, H) if deployed else (b_base, None)
        recent = H[H.day >= sorted(H.day.unique())[-12:][0]]
        parts = [f"Context: {CONTEXT}", DEF, "Base features:\n" + PC.FEATURE_DOC, PC.profile(H),
                 f"Cases of the last {recent.day.nunique()} days (outcome measured afterwards):\n" + PC.case_rows(recent)]
        if deployed is None:
            parts.append(f"There is no derived feature yet (base features only: validated Brier score {b_base:.3f}). Propose version 1.")
        else:
            parts.append(f"Deployed feature set (version {version}):\n{json.dumps(deployed['src'])}")
            parts.append(ci_report(deployed, H, b_dep, p_dep, b_base))
            parts.append("Propose the next version. Drop features with coefficient near 0 or AUROC near 0.5, keep what works, and "
                         "add features that would separate the failing cases for a physical reason. If the deployed set cannot be "
                         "improved, return it unchanged.")
        user = "\n\n".join(parts)
        base = f"{tag}|{comp}|{dy}"
        r = K.get(base + "|propose", model, SYS_PROMPT, user)
        cost, calls, cand, err = r["cost"], 1, None, r.get("error")
        if not err:
            try:
                cand = build_features(PC.parse_json(r["raw"]))
                compute(cand, H.head(5))
            except ValueError as e:
                r2 = K.get(base + "|fix", model, SYS_PROMPT, user + "\n\nYour previous answer:\n" + r["raw"][:3000] +
                           f"\n\nBUILD FAILED: {e}. Return a corrected JSON.")
                cost += r2["cost"]; calls += 1
                try:
                    cand = build_features(PC.parse_json(r2["raw"]))
                    compute(cand, H.head(5))
                except ValueError as e2:
                    cand, err = None, f"build failed twice: {e2}"
        status = f"no candidate ({err})"
        if cand is not None:
            b_new, _ = lodo_brier(cand, H)
            if b_new < b_dep - GATE_MARGIN:
                deployed, version, status = cand, version + 1, "released"
            else:
                status = "rejected by gate"
        log.append({"model": tag, "comp": comp, "day": str(dy), "status": status, "version": version,
                    "brier_candidate": b_new if cand is not None else None, "brier_deployed_before": b_dep, "brier_base": b_base,
                    "n_rules": len(cand["feats"]) if cand is not None else None, "calls": calls, "cost": cost,
                    "policy": json.dumps(cand["src"]) if status == "released" else ""})
        # runtime: numbers fitted by code on all past days, with the released feature set
        Xh, Xt, y = compute(deployed, H), compute(deployed, T), H.dry.values
        p1 = fit_lr(Xh, y)[0](Xt)
        p2 = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(Xh, y).predict_proba(Xt)[:, 1]
        p0 = fit_lr(Xh[:, :len(FEATS)], y)[0](Xt[:, :len(FEATS)])
        for pid, a, b, c in zip(T.pid, p1, p2, p0):
            plr.append({"model": tag, "pid": pid, "p_policy": a, "version": version})
            pgb.append({"model": tag, "pid": pid, "p_policy": b, "version": version})
            pbase.append({"model": "baseLR-no-agent", "pid": pid, "p_policy": c, "version": 0})
        print(f"{tag} {comp} {dy} {status} v{version} spent {PC.SPENT[0]:.3f}", flush=True)
    for sub, rows in (("lr", plr), ("gb", pgb)):
        (out / sub).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out / sub / f"preds_{tag}_{comp}.csv", index=False)
        pd.DataFrame(log).to_csv(out / sub / f"releases_{tag}_{comp}.csv", index=False)
    pd.DataFrame(pbase).to_csv(out / "lr" / f"preds_baseLR-no-agent_{comp}.csv", index=False)


def main():
    ts, out = ARGS[1], Path(ARGS[2])
    out.mkdir(parents=True, exist_ok=True)
    C = SY.build(ts)
    K = PC.Cache(out / "calls.jsonl")
    jobs = [(comp, m) for m in ARGS[4].split(",") for comp in SY.COMPS]
    with ThreadPoolExecutor(len(jobs)) as ex:
        list(ex.map(lambda j: chain(C, j[0], j[1], K, out), jobs))
    print("USD this run:", round(PC.SPENT[0], 3), flush=True)
    for sub in ("lr", "gb"):
        # calibration_iter6.csv lives one level above the experiment directory
        import shutil
        shutil.copy(out.parent / "calibration_iter6.csv", out / "calibration_iter6.csv")
        print(f"\n######## REPORT {sub}: {'logistic model' if sub == 'lr' else 'gradient boosting'} on base + agent-designed features", flush=True)
        PC.report(out / sub)


if __name__ == "__main__":
    main()
