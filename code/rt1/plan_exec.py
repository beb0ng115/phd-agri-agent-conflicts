"""Iter 20: PLAN with ACCEPTANCE CRITERIA -> separate EXECUTION flow (user's design, from AI-DLC).

Planning flow (morning, one LLM call per compartment-day): for every hour 7-17 the planner writes a
checkpoint: an acceptance criterion (AC, a machine-checkable condition over the seven features), the
decision that holds if the AC is met, and its probability short of water.
Execution flow (every decision hour, separate from planning):
  AC met      -> follow the plan; no LLM call
  AC not met  -> exception: the case goes to the execution agent, which sees the full evidence package.
                 Here the execution agent is SYS (Iters 1-13); its outputs are cached, so this iteration
                 needs no new per-case calls and the comparison with SYS on every case is exact.
Control without an agent: a statistical plan — AC = "wetness index and hours-since-shot within this hour's
past 20-80% range", decision = this hour's majority outcome on past days.

Measures (dev subset): share of hours settled by the plan (LLM calls saved), error of plan decisions vs
SYS on the same hours, whether 'AC failed' marks the hours where the model tool errs, and the calibrated
cost as in Iters 13-19.

Usage: python plan_exec.py <timeseries_dir> <out_dir> [model,model...]
"""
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

import morning_plan as MP  # noqa: E402
import policy_ci as PC  # noqa: E402
import system as SY  # noqa: E402
from agc_cases_v2 import CONTEXT, DEF  # noqa: E402

FEATS = SY.FEATS
SYS_PROMPT = (
    "You are the irrigation planner of a greenhouse compartment. It is early morning. Write today's plan as checkpoints with "
    "acceptance criteria, the way a software team writes a plan before execution. For every hour from 7 to 17 give:\n"
    "- ac: an acceptance criterion - a condition on the readings at that hour that should hold if the day runs the way you "
    "expect. It is checked by code. Use only the names hour, idx, h, rad, drain, irr, dprobe with numbers, comparisons, "
    "and / or / not, + - * /, abs(), min(), max(). Example: \"idx >= 0.5 and h <= 2 and drain > 0\".\n"
    "- decision_if_met: water_now (the pot is short of water) or no_water_now, valid when the criterion holds.\n"
    "- p_dry_if_met: probability that the pot is short of water when the criterion holds.\n"
    "How the plan is executed: at each hour code checks the criterion. If it holds, your decision is applied without any "
    "further review. If it fails, the hour is handed to a specialist agent, which costs time and money. So write criteria "
    "that (1) hold on a normal day here, (2) are strict enough that your decision is safe whenever they hold, and (3) fail "
    "when the readings show the day has left the plan. Base them on how this compartment behaved on past days.\n\n"
    "Reply with ONE JSON object and nothing else:\n"
    "{\"checkpoints\": [{\"hour\": 7, \"ac\": \"<condition>\", \"decision_if_met\": \"water_now|no_water_now\", "
    "\"p_dry_if_met\": <number 0-1>}, ... one per hour 7..17], \"assumptions\": \"<one sentence>\"}")


def plan_day(C, comp, dy, model, tag, K):
    D = C[C.comp == comp]
    H, T = D[D.day < dy], D[D.day == dy].sort_values("t")
    first = T.iloc[0]
    recent = H[H.day >= sorted(H.day.unique())[-4:][0]]
    hq = ["hour\tshare_SHORT\tidx_when_SHORT\tidx_when_adequate\th_when_SHORT\th_when_adequate\tdrain_when_SHORT\tdrain_when_adequate"]
    for h, g in H.groupby("hour"):
        s, a = g[g.dry == 1], g[g.dry == 0]
        m = lambda x, c: f"{x[c].median():.2f}" if len(x) else "n/a"  # noqa: E731
        hq.append(f"{int(h)}\t{g.dry.mean():.2f}\t{m(s, 'idx')}\t{m(a, 'idx')}\t{m(s, 'h')}\t{m(a, 'h')}\t{m(s, 'drain')}\t{m(a, 'drain')}")
    user = "\n\n".join([
        f"Context: {CONTEXT}", DEF, "Quantities:\n" + PC.FEATURE_DOC, PC.profile(H),
        "Each hour on past days (medians for hours that turned out SHORT vs adequate):\n" + "\n".join(hq),
        f"The last {recent.day.nunique()} days, hour by hour (outcome measured afterwards):\n" + PC.case_rows(recent),
        f"This morning ({first.t:%Y-%m-%d}, {int(first.hour):02d}:00): idx = {first.idx:.2f}, h = {first.h:.1f}, rad so far = {first.rad:.1f}, "
        f"irr so far = {first.irr:.0f} min, drain so far = {first.drain:.2f}, dprobe = {first.dprobe:+.2f}.",
        "Write today's plan with acceptance criteria."])
    r = K.get(f"{tag}|{comp}|{dy}|plan", model, SYS_PROMPT, user)
    o = PC.parse_json(r["raw"]) or {}
    plan, bad = {}, 0
    for e in o.get("checkpoints", []) if isinstance(o.get("checkpoints"), list) else []:
        try:
            dec = str(e["decision_if_met"]).lower()
            if dec not in ("water_now", "no_water_now"):
                raise ValueError("decision")
            plan[int(e["hour"])] = (PC.compile_condition(e["ac"]), int(dec == "water_now"), min(max(float(e["p_dry_if_met"]), 0.0), 1.0), e["ac"])
        except (KeyError, TypeError, ValueError):
            bad += 1
    rows = []
    for c in T.itertuples():
        met, dec, pp, src = False, np.nan, np.nan, ""
        if int(c.hour) in plan:
            code, dec, pp, src = plan[int(c.hour)]
            try:
                met = bool(eval(code, {"__builtins__": {}}, {**PC.ALLOWED_FUNCS, **{f: float(getattr(c, f)) for f in FEATS}}))  # noqa: S307
            except ZeroDivisionError:
                met = False
        rows.append({"pid": c.pid, f"{tag}_met": float(met), f"{tag}_plan_dec": dec, f"{tag}_plan_p": pp, f"{tag}_ac": src})
    return rows, r["cost"], bad


def stat_plan(C, jobs):
    rows = []
    for comp, dy in jobs:
        D = C[C.comp == comp]
        H, T = D[D.day < dy], D[D.day == dy]
        for c in T.itertuples():
            g = H[H.hour == c.hour]
            if len(g) < 3:
                rows.append({"pid": c.pid, "stat_met": 0.0, "stat_plan_dec": np.nan, "stat_plan_p": np.nan})
                continue
            met = (g.idx.quantile(0.2) <= c.idx <= g.idx.quantile(0.8)) and (g.h.quantile(0.2) <= c.h <= g.h.quantile(0.8))
            rows.append({"pid": c.pid, "stat_met": float(met), "stat_plan_dec": float(g.dry.mean() >= 0.5), "stat_plan_p": g.dry.mean()})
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
    F = F.merge(stat_plan(C, jobs), on="pid", how="left")
    tags = ["stat"]
    for model in models:
        tag = model.split("/")[-1].split("@")[0].split("-")[0]
        tags.append(tag)
        with ThreadPoolExecutor(16) as ex:
            res = list(ex.map(lambda j: plan_day(C, j[0], j[1], model, tag, K), jobs))
        A = pd.DataFrame([r for rows, _, _ in res for r in rows])
        A.to_csv(out / f"exec_{tag}.csv", index=False)
        F = F.merge(A, on="pid", how="left")
        print(f"{tag}: plans {len(res)}, USD {sum(r[1] for r in res):.3f}, checkpoints that did not compile {sum(r[2] for r in res)}", flush=True)
    report(F, tags, out, "iter20_plan_exec_dev.csv")


def report(F, tags, out, fname):
    """Execution-flow measures and calibrated scoring for the planners in `tags` (columns <tag>_met, _plan_dec, _plan_p, _ac)."""
    F["sys_dec"] = (F.a_vote > 0.5).astype(float)   # SYS majority decision (primary + ladder votes)
    F["gb_dec"] = (F.p_gb >= 0.5).astype(float)
    dev = F[F.day_no % 2 == 0].dropna(subset=["p_gb"])
    print(f"\nExecution flow on dev (n = {len(dev)}). SYS on all hours: error {(dev.sys_dec != dev.dry).mean():.3f}; model tool: {(dev.gb_dec != dev.dry).mean():.3f}")
    print("planner | AC met (hours settled by plan, no LLM) | plan error when met | SYS error on same hours | model-tool error on same hours | "
          "SYS error when AC failed | model-tool error when AC failed | flow error (plan if met, else SYS)")
    for t in tags:
        m = dev[f"{t}_met"] == 1
        A_, B_ = dev[m], dev[~m]
        flow = np.where(m, dev[f"{t}_plan_dec"], dev.sys_dec)
        print(f"  {t}: {m.mean():.2f} | {(A_[f'{t}_plan_dec'] != A_.dry).mean():.3f} | {(A_.sys_dec != A_.dry).mean():.3f} | {(A_.gb_dec != A_.dry).mean():.3f} | "
              f"{(B_.sys_dec != B_.dry).mean():.3f} | {(B_.gb_dec != B_.dry).mean():.3f} | {(flow != dev.dry.values).mean():.3f}")
        for comp in SY.COMPS:
            g = dev[dev.comp == comp]
            mm = g[f"{t}_met"] == 1
            print(f"      {comp}: AC met {mm.mean():.2f}, plan error when met {(g[mm][f'{t}_plan_dec'] != g[mm].dry).mean():.3f}, "
                  f"model-tool error when met {(g[mm].gb_dec != g[mm].dry).mean():.3f} / when failed {(g[~mm].gb_dec != g[~mm].dry).mean():.3f}")
    # calibrated scoring: executed probability = plan p if AC met, else SYS mean p_dry; plus the AC flag
    agent = ["a_p0", "a_pmean", "a_vote"]
    sets = {"model tool only (no agent)": ["p_gb"], "per-case agent + model tool (Iter 13 best)": agent + ["p_gb"]}
    for t in tags:
        F[f"{t}_exec_p"] = np.where(F[f"{t}_met"] == 1, F[f"{t}_plan_p"], F.a_pmean)
        F[f"{t}_exec_p"] = F[f"{t}_exec_p"].fillna(F.a_pmean)
        name = "statistical plan (no agent)" if t == "stat" else f"plan+AC [{t}]"
        sets[f"{name}: execution flow (plan if AC met, else SYS)"] = [f"{t}_exec_p", f"{t}_met"]
        sets[f"{name}: execution flow + model tool"] = [f"{t}_exec_p", f"{t}_met", "p_gb"]
        sets[f"{name}: AC flag + per-case agent + model tool"] = [f"{t}_met"] + agent + ["p_gb"]
    keep = ["pid", "comp", "day", "day_no", "dry"] + sorted({c for v in sets.values() for c in v})
    T = MP.score_sets(F[keep], sets)
    T.to_csv(out / fname, index=False)
    pd.set_option("display.width", 250)
    print(T.to_string(index=False))
    for t in [x for x in tags if x != "stat"]:
        ex = F.dropna(subset=[f"{t}_ac"])
        ex = ex[ex[f"{t}_ac"] != ""].tail(6)
        print(f"\nSample acceptance criteria [{t}]:")
        for r in ex.itertuples():
            print(f"  {r.pid}: {getattr(r, t + '_ac')[:110]} -> met {int(getattr(r, t + '_met'))}, outcome {'SHORT' if r.dry else 'adequate'}")
    print("USD this run:", round(PC.SPENT[0], 3))


if __name__ == "__main__":
    main()
