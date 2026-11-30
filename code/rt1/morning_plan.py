"""Iter 18: MORNING PLAN (from AI-DLC: the AI plans first, deviations from the plan trigger a check).

At the first decision hour of each day the agent writes a plan for the whole day from this compartment's
past days and the morning readings: for every hour 7-17 the expected probe wetness index, the expected
hours since the last irrigation shot and the probability that the pot will be short of water.
During the day no LLM is called. Each decision hour gets, from code:
  plan_p    the planned probability short of water for that hour
  dev_idx   actual wetness index minus planned
  dev_h     actual hours since last shot minus planned
  dev_abs   size of the deviation (standardised on past days)
Hypothesis: the plan and, above all, the deviation from it add signal and tell when to ask a person.
Control without an agent: the same features from a statistical plan (this hour's medians and share short
on past days).

Online protocol: the plan for day D uses this compartment's days < D and the first reading of day D only.
Scoring as in Iters 13-17: online logistic calibration, ask band tuned online, dev subset, day-block bootstrap.

Usage: python morning_plan.py <timeseries_dir> <out_dir> [model,model...]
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
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import policy_ci as PC  # noqa: E402
import system as SY  # noqa: E402
from agc_cases_v2 import CONTEXT, DEF  # noqa: E402

HOURS = list(range(7, 18))
SYS_PROMPT = (
    "You are the irrigation planner of a greenhouse compartment. It is early morning. From the record of past days and this "
    "morning's readings, write the plan for today BEFORE the day unfolds: for every hour from 7 to 17, what you expect the "
    "probe wetness index to be, how many hours you expect since the last irrigation shot at that time (this compartment's "
    "team follows its own irrigation routine - read it from the past days), and the probability that the pot is short of "
    "water at that hour. The plan is used later in the day: when the readings deviate from your plan, the advisor will take "
    "a closer look or ask a person, so the plan must reflect what a normal day looks like here, adjusted for how today "
    "starts.\n\nReply with ONE JSON object and nothing else:\n"
    "{\"plan\": [{\"hour\": 7, \"expect_idx\": <number>, \"expect_h\": <number>, \"p_dry\": <number 0-1>}, ... one entry per "
    "hour 7..17], \"assumptions\": \"<one sentence: what kind of day you expect and why>\"}")


def hour_table(H):
    lines = ["hour\tshare_SHORT\tmedian_idx\tmedian_h\tmedian_irr_min\tmedian_rad"]
    for h, g in H.groupby("hour"):
        lines.append(f"{int(h)}\t{g.dry.mean():.2f}\t{g.idx.median():.2f}\t{g.h.median():.1f}\t{g.irr.median():.0f}\t{g.rad.median():.1f}")
    return "\n".join(lines)


def plan_day(C, comp, dy, model, tag, K):
    D = C[C.comp == comp]
    H, T = D[D.day < dy], D[D.day == dy].sort_values("t")
    first = T.iloc[0]
    recent = H[H.day >= sorted(H.day.unique())[-4:][0]]
    user = "\n\n".join([
        f"Context: {CONTEXT}", DEF, "Quantities:\n" + PC.FEATURE_DOC, PC.profile(H),
        "What each hour usually looks like in this compartment (past days):\n" + hour_table(H),
        f"The last {recent.day.nunique()} days, hour by hour (outcome measured afterwards):\n" + PC.case_rows(recent),
        f"This morning ({first.t:%Y-%m-%d}, {int(first.hour):02d}:00): idx = {first.idx:.2f}, h = {first.h:.1f}, rad so far = {first.rad:.1f}, "
        f"irr so far = {first.irr:.0f} min, drain so far = {first.drain:.2f}, dprobe = {first.dprobe:+.2f}.",
        "Write today's plan."])
    r = K.get(f"{tag}|{comp}|{dy}|plan", model, SYS_PROMPT, user)
    o = PC.parse_json(r["raw"]) or {}
    plan = {}
    for e in o.get("plan", []) if isinstance(o.get("plan"), list) else []:
        try:
            plan[int(e["hour"])] = (float(e["expect_idx"]), float(e["expect_h"]), min(max(float(e["p_dry"]), 0.0), 1.0))
        except (KeyError, TypeError, ValueError):
            continue
    return comp, dy, plan, r["cost"], bool(plan)


def score_sets(F, sets, ref="model tool only (no agent)", ref2="per-case agent + model tool (Iter 13 best)", d_list=(0.2, 0.35)):
    """Same scoring as policy_ci.report, for arbitrary column sets."""
    rng = np.random.default_rng(0)
    F = F.dropna(subset=sorted({c for v in sets.values() for c in v})).copy()
    cal = {k: pd.Series(np.nan, index=F.index) for k in sets}
    for comp in F.comp.unique():
        for dy in sorted(F[F.comp == comp].day.unique()):
            tr, te = F[(F.comp == comp) & (F.day < dy)], F[(F.comp == comp) & (F.day == dy)]
            if tr.day.nunique() < 4 or tr.dry.nunique() < 2:
                continue
            for k, cols in sets.items():
                # no standardisation, as in Iters 6-17, so the reference rows reproduce exactly
                m = LogisticRegression(max_iter=1000).fit(tr[cols].values, tr.dry.values)
                cal[k].loc[te.index] = m.predict_proba(te[cols].values)[:, 1]
    F = F.assign(**{f"cal::{k}": v for k, v in cal.items()}).dropna(subset=[f"cal::{k}" for k in sets])
    Hs = np.round(np.arange(0, 0.5, 0.05), 2)

    def loss(p, y, h, d):
        return np.where(np.abs(p - 0.5) < h, d, ((p >= 0.5).astype(int) != y).astype(float))
    L = {}
    for d in d_list:
        for k in sets:
            c, lt = f"cal::{k}", pd.Series(np.nan, index=F.index)
            for comp in F.comp.unique():
                for dy in sorted(F[F.comp == comp].day.unique()):
                    tr, te = F[(F.comp == comp) & (F.day < dy)], F[(F.comp == comp) & (F.day == dy)]
                    if tr.day.nunique() < 3:
                        continue
                    h = min(Hs, key=lambda h: loss(tr[c].values, tr.dry.values, h, d).mean())
                    lt.loc[te.index] = loss(te[c].values, te.dry.values, h, d)
            L[(d, k)] = lt
    dev = F[(F.day_no % 2 == 0) & L[(d_list[0], ref)].notna()]
    cl = (dev.comp + "|" + dev.day.astype(str)).values
    u = np.unique(cl)
    idx = {k: np.where(cl == k)[0] for k in u}

    def ci(diff):
        bs = [np.concatenate([diff[idx[k]] for k in rng.choice(u, len(u))]).mean() for _ in range(2000)]
        return f"{diff.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"
    rows = []
    for d in d_list:
        a0, a1 = L[(d, ref)].loc[dev.index].values, L[(d, ref2)].loc[dev.index].values
        for k in sets:
            a, p = L[(d, k)].loc[dev.index].values, dev[f"cal::{k}"].values
            rows.append({"d": d, "system": k, "n": len(dev), "cost": round(a.mean(), 3), "asks": round((a == d).mean(), 2),
                         "AUROC": round(roc_auc_score(dev.dry, p), 3), "no-ask error": round(((p >= 0.5) != dev.dry).mean(), 3),
                         "vs model tool": ci(a - a0), "vs Iter 13 best": ci(a - a1)})
    return pd.DataFrame(rows)


def main():
    ts, out = ARGS[1], Path(ARGS[2])
    models = (ARGS[3] if len(ARGS) > 3 else "or:mistralai/mistral-small-3.2-24b-instruct@t0,or:qwen/qwen3-235b-a22b-2507@t0").split(",")
    out.mkdir(parents=True, exist_ok=True)
    C = SY.build(ts)
    K = PC.Cache(out / "calls.jsonl")
    F = pd.read_csv(out.parent / "calibration_iter6.csv")
    F["day"] = F["day"].astype(str)
    jobs = []
    for comp in SY.COMPS:
        days = sorted(C[C.comp == comp].day.unique())
        jobs += [(comp, dy) for dy in days[3:] if C[(C.comp == comp) & (C.day < dy)].dry.nunique() == 2]
    # statistical plan (no agent): this hour's medians and share short on past days
    rows = []
    for comp, dy in jobs:
        D = C[C.comp == comp]
        H, T = D[D.day < dy], D[D.day == dy]
        g = H.groupby("hour").agg(p=("dry", "mean"), i=("idx", "median"), h=("h", "median"))
        si, sh = max(H.idx.std(), 1e-6), max(H.h.std(), 1e-6)
        for c in T.itertuples():
            if c.hour in g.index:
                rows.append({"pid": c.pid, "stat_plan_p": g.p[c.hour], "stat_dev_idx": c.idx - g.i[c.hour], "stat_dev_h": c.h - g.h[c.hour],
                             "stat_dev_abs": abs(c.idx - g.i[c.hour]) / si + abs(c.h - g.h[c.hour]) / sh, "_si": si, "_sh": sh})
    P = pd.DataFrame(rows)
    F = F.merge(P.drop(columns=["_si", "_sh"]), on="pid", how="left")
    scale = P.set_index("pid")[["_si", "_sh"]]
    tags = []
    for model in models:
        tag = model.split("/")[-1].split("@")[0].split("-")[0]
        tags.append(tag)
        with ThreadPoolExecutor(16) as ex:
            plans = list(ex.map(lambda j: plan_day(C, j[0], j[1], model, tag, K), jobs))
        rows, n_ok = [], 0
        for comp, dy, plan, cost, ok in plans:
            n_ok += ok
            for c in C[(C.comp == comp) & (C.day == dy)].itertuples():
                if int(c.hour) in plan and c.pid in scale.index:
                    ei, eh, pp = plan[int(c.hour)]
                    rows.append({"pid": c.pid, f"{tag}_plan_p": pp, f"{tag}_dev_idx": c.idx - ei, f"{tag}_dev_h": c.h - eh,
                                 f"{tag}_dev_abs": abs(c.idx - ei) / scale.loc[c.pid, "_si"] + abs(c.h - eh) / scale.loc[c.pid, "_sh"]})
        A = pd.DataFrame(rows)
        A.to_csv(out / f"plan_features_{tag}.csv", index=False)
        F = F.merge(A, on="pid", how="left")
        print(f"{tag}: plans {n_ok}/{len(plans)} parsed, USD {sum(p[3] for p in plans):.3f}, hours covered {len(A)}", flush=True)
    agent = ["a_p0", "a_pmean", "a_vote"]
    sets = {"model tool only (no agent)": ["p_gb"], "per-case agent + model tool (Iter 13 best)": agent + ["p_gb"]}
    for t in ["stat"] + tags:
        name = "statistical plan (no agent)" if t == "stat" else f"agent plan [{t}]"
        dv = [f"{t}_dev_idx", f"{t}_dev_h", f"{t}_dev_abs"]
        sets[f"{name}: planned p only"] = [f"{t}_plan_p"]
        sets[f"{name}: plan + deviations"] = [f"{t}_plan_p"] + dv
        sets[f"{name}: plan + deviations + model tool"] = [f"{t}_plan_p"] + dv + ["p_gb"]
        sets[f"{name}: plan + deviations + per-case agent + model tool"] = [f"{t}_plan_p"] + dv + agent + ["p_gb"]
    T = score_sets(F, sets)
    T.to_csv(out / "iter18_morning_plan_dev.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.to_string(index=False))
    print("USD this run:", round(PC.SPENT[0], 3))


if __name__ == "__main__":
    main()
