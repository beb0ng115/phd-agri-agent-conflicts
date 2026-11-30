"""Iter 19: MORNING PLAN + DAILY RETROSPECTIVE stored as a lesson memory (RAG).

Plan -> do -> review loop per compartment, day by day:
  morning  the agent writes the day plan (same prompt as Iter 18) plus the lessons retrieved from the
           lesson store: those written after the 3 past days whose morning looked most like today's,
           and the 2 most recent ones
  evening  the agent gets its plan next to what happened (hour by hour, with the scale outcome) and
           writes at most 3 short, descriptive lessons; they are stored with that day's morning readings
Hypothesis: with daily retrospectives the plans get better (lower Brier score of planned p_dry, smaller
error of expected wetness index and hours since shot) and so do the plan-based features.
Control: Iter 18 plans (no retrospective), read from <iter18_dir>/plan_features_<tag>.csv.

Online protocol: lessons used on day D come from days < D only. Dev subset only for scoring.

Usage: python morning_plan_retro.py <timeseries_dir> <out_dir> <iter18_dir> [model,model...]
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

import morning_plan as MP  # noqa: E402
import policy_ci as PC  # noqa: E402
import system as SY  # noqa: E402
from agc_cases_v2 import CONTEXT, DEF  # noqa: E402

RETRO_SYS = (
    "You are the irrigation planner of a greenhouse compartment, holding the end-of-day retrospective. You see the plan you "
    "wrote this morning next to what actually happened, hour by hour, with the outcome measured by a scale. Write what you "
    "learned for future mornings. Rules for a lesson: it describes how days in this compartment behave (\"when the morning "
    "starts with X, by hour H the pot is usually Y\"), it names the condition under which it applies, it is about something "
    "that will be visible on a future morning or during the day, and it is not a command about how often to water. If the "
    "plan was right, say what made the day predictable. At most 3 lessons, each at most 35 words.\n\n"
    "Reply with ONE JSON object and nothing else:\n"
    "{\"plan_error\": \"<one sentence: where the plan was most wrong and why>\", "
    "\"lessons\": [{\"applies_when\": \"<condition>\", \"lesson\": \"<what to expect>\"}, ...]}")


def chain(C, comp, model, tag, K):
    D = C[C.comp == comp].sort_values("t")
    days = sorted(D.day.unique())
    store, feats, n_lessons, cost = [], [], 0, 0.0   # store: {day, morning (idx, h, dprobe), lessons}
    for dy in days[3:]:
        H, T = D[D.day < dy], D[D.day == dy]
        if H.dry.nunique() < 2:
            continue
        first = T.iloc[0]
        recent = H[H.day >= sorted(H.day.unique())[-4:][0]]
        parts = [f"Context: {CONTEXT}", DEF, "Quantities:\n" + PC.FEATURE_DOC, PC.profile(H),
                 "What each hour usually looks like in this compartment (past days):\n" + MP.hour_table(H),
                 f"The last {recent.day.nunique()} days, hour by hour (outcome measured afterwards):\n" + PC.case_rows(recent),
                 f"This morning ({first.t:%Y-%m-%d}, {int(first.hour):02d}:00): idx = {first.idx:.2f}, h = {first.h:.1f}, rad so far = {first.rad:.1f}, "
                 f"irr so far = {first.irr:.0f} min, drain so far = {first.drain:.2f}, dprobe = {first.dprobe:+.2f}."]
        if store:
            si, sh, sdp = max(H.idx.std(), 1e-6), max(H.h.std(), 1e-6), max(H.dprobe.std(), 1e-6)
            dist = lambda s: abs(s["m"][0] - first.idx) / si + abs(s["m"][1] - first.h) / sh + abs(s["m"][2] - first.dprobe) / sdp  # noqa: E731
            picked = sorted(store, key=dist)[:3]
            picked += [s for s in store[-2:] if s not in picked]
            lines = [f"- [{s['day']}, morning idx {s['m'][0]:.2f}, h {s['m'][1]:.1f}] when {l['applies_when']}: {l['lesson']}"
                     for s in picked for l in s["lessons"]]
            if lines:
                parts.append("Lessons from your retrospectives on earlier days (most similar mornings first):\n" + "\n".join(lines))
        parts.append("Write today's plan.")
        r = K.get(f"{tag}|{comp}|{dy}|plan", model, MP.SYS_PROMPT, "\n\n".join(parts))
        cost += r["cost"]
        o = PC.parse_json(r["raw"]) or {}
        plan = {}
        for e in o.get("plan", []) if isinstance(o.get("plan"), list) else []:
            try:
                plan[int(e["hour"])] = (float(e["expect_idx"]), float(e["expect_h"]), min(max(float(e["p_dry"]), 0.0), 1.0))
            except (KeyError, TypeError, ValueError):
                continue
        si, sh = max(H.idx.std(), 1e-6), max(H.h.std(), 1e-6)
        rows = ["hour\tplanned_idx\tactual_idx\tplanned_h\tactual_h\tplanned_p_dry\toutcome"]
        for c in T.itertuples():
            if int(c.hour) in plan:
                ei, eh, pp = plan[int(c.hour)]
                feats.append({"pid": c.pid, f"{tag}_plan_p": pp, f"{tag}_dev_idx": c.idx - ei, f"{tag}_dev_h": c.h - eh,
                              f"{tag}_dev_abs": abs(c.idx - ei) / si + abs(c.h - eh) / sh})
                rows.append(f"{int(c.hour)}\t{ei:.2f}\t{c.idx:.2f}\t{eh:.1f}\t{c.h:.1f}\t{pp:.2f}\t{'SHORT' if c.dry else 'adequate'}")
        if len(rows) > 1:
            # evening retrospective: plan vs actual of day D; lessons become available from day D+1
            ru = "\n\n".join([f"Compartment record so far: {H.day.nunique()} days. Today: {dy}.",
                              f"Your assumptions this morning: {str(o.get('assumptions', ''))[:300]}",
                              "Plan vs actual:\n" + "\n".join(rows), "Write the retrospective."])
            rr = K.get(f"{tag}|{comp}|{dy}|retro", model, RETRO_SYS, ru)
            cost += rr["cost"]
            ro = PC.parse_json(rr["raw"]) or {}
            ls = [{"applies_when": str(l.get("applies_when", ""))[:200], "lesson": str(l.get("lesson", ""))[:300]}
                  for l in (ro.get("lessons") if isinstance(ro.get("lessons"), list) else [])[:3] if isinstance(l, dict) and l.get("lesson")]
            if ls:
                store.append({"day": str(dy), "m": (float(first.idx), float(first.h), float(first.dprobe)), "lessons": ls,
                              "plan_error": str(ro.get("plan_error", ""))[:300]})
                n_lessons += len(ls)
        print(f"{tag} {comp} {dy} lessons in store {n_lessons} spent {PC.SPENT[0]:.3f}", flush=True)
    return pd.DataFrame(feats), store, cost


def main():
    ts, out, it18 = ARGS[1], Path(ARGS[2]), Path(ARGS[3])
    models = (ARGS[4] if len(ARGS) > 4 else "or:mistralai/mistral-small-3.2-24b-instruct@t0,or:qwen/qwen3-235b-a22b-2507@t0").split(",")
    out.mkdir(parents=True, exist_ok=True)
    C = SY.build(ts)
    K = PC.Cache(out / "calls.jsonl")
    F = pd.read_csv(out.parent / "calibration_iter6.csv")
    F["day"] = F["day"].astype(str)
    jobs = [(m, m.split("/")[-1].split("@")[0].split("-")[0], comp) for m in models for comp in SY.COMPS]
    with ThreadPoolExecutor(len(jobs)) as ex:
        res = list(ex.map(lambda j: chain(C, j[2], j[0], j[1] + "R", K), jobs))
    tags = sorted({j[1] for j in jobs})
    for t in tags:
        A = pd.concat([r[0] for j, r in zip(jobs, res) if j[1] == t])
        A.to_csv(out / f"plan_features_{t}R.csv", index=False)
        F = F.merge(A, on="pid", how="left").merge(pd.read_csv(it18 / f"plan_features_{t}.csv"), on="pid", how="left")
        json.dump({j[2]: r[1] for j, r in zip(jobs, res) if j[1] == t}, open(out / f"lesson_store_{t}.json", "w"), indent=1)
        print(f"{t}: USD {sum(r[2] for j, r in zip(jobs, res) if j[1] == t):.3f}; lessons stored "
              f"{sum(len(s['lessons']) for j, r in zip(jobs, res) if j[1] == t for s in r[1])}", flush=True)
    # 1) plan quality on dev days: does the retrospective make the PLAN better?
    dev = F[(F.day_no % 2 == 0)].dropna(subset=[f"{t}{s}_plan_p" for t in tags for s in ("", "R")])
    print(f"\nPlan quality on dev (n = {len(dev)}): Brier of planned p_dry | mean abs error of expected idx | of expected h")
    for t in tags:
        for s, name in (("", "no retrospective (Iter 18)"), ("R", "with daily retrospective")):
            k = f"{t}{s}"
            print(f"  {t} {name}: {np.mean((dev[k + '_plan_p'] - dev.dry) ** 2):.3f} | {dev[k + '_dev_idx'].abs().mean():.3f} | {dev[k + '_dev_h'].abs().mean():.2f}")
        rng = np.random.default_rng(0)
        diff = ((dev[f"{t}R_plan_p"] - dev.dry) ** 2 - (dev[f"{t}_plan_p"] - dev.dry) ** 2).values
        cl = (dev.comp + "|" + dev.day).values
        u = np.unique(cl)
        bs = [np.concatenate([diff[cl == k] for k in rng.choice(u, len(u))]).mean() for _ in range(2000)]
        print(f"  {t} Brier difference (retro - none): {diff.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
    # 2) plan-based features in the calibrated system, same scoring as Iters 13-18
    agent = ["a_p0", "a_pmean", "a_vote"]
    sets = {"model tool only (no agent)": ["p_gb"], "per-case agent + model tool (Iter 13 best)": agent + ["p_gb"]}
    for t in tags:
        for s, name in (("", "plan"), ("R", "plan with retro")):
            k = f"{t}{s}"
            cols = [f"{k}_plan_p", f"{k}_dev_idx", f"{k}_dev_h", f"{k}_dev_abs"]
            sets[f"{name} [{t}]: plan + deviations"] = cols
            sets[f"{name} [{t}]: plan + deviations + model tool"] = cols + ["p_gb"]
            sets[f"{name} [{t}]: plan + deviations + per-case agent + model tool"] = cols + agent + ["p_gb"]
    T = MP.score_sets(F, sets)
    T.to_csv(out / "iter19_retro_dev.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.to_string(index=False))
    print("USD this run:", round(PC.SPENT[0], 3))


if __name__ == "__main__":
    main()
