"""Iter 21: DAILY SPRINT PLANNING BY A TEAM (user's design: software development process on the farm; 1 sprint = 1 day).

Sprint planning each morning, per compartment, by a team of three roles (three LLM calls):
  1 agronomist (product owner)   sprint goal and day outlook: what kind of day, which hours are at risk
  2 irrigation engineer (dev)    drafts the plan: one checkpoint per hour 7-17 with an acceptance criterion
                                 (AC), the decision if it is met and its probability short of water
  3 QA engineer (tester)         gets the draft plus a BACKTEST of every AC on this compartment's past days
                                 (how often it was met at that hour, share SHORT when met) and releases
                                 the final plan: fixes criteria that the backtest shows to be unsafe,
                                 too loose or never met
Control 'solo + backtest': one planner (the Iter 20 prompt) then the same planner revises with the same
backtest — two calls, no roles. Iter 20 itself is 'solo, no backtest'.
Execution flow and scoring are those of Iter 20 (plan if AC met, else SYS; dev subset only).

Usage: python plan_team.py <timeseries_dir> <out_dir> <iter20_dir> [model,model...]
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

import plan_exec as PE  # noqa: E402
import policy_ci as PC  # noqa: E402
import system as SY  # noqa: E402
from agc_cases_v2 import CONTEXT, DEF  # noqa: E402

FEATS = SY.FEATS
FORMAT = ("{\"checkpoints\": [{\"hour\": 7, \"ac\": \"<condition>\", \"decision_if_met\": \"water_now|no_water_now\", "
          "\"p_dry_if_met\": <number 0-1>}, ... one per hour 7..17], \"assumptions\": \"<one sentence>\"}")
AC_RULES = ("An acceptance criterion (ac) is a condition on the readings at that hour, checked by code; use only the names hour, "
            "idx, h, rad, drain, irr, dprobe with numbers, comparisons, and / or / not, + - * /, abs(), min(), max(). At each "
            "hour, if the criterion holds the planned decision is applied without review; if it fails the hour is handed to a "
            "specialist agent, which costs time and money.")
PO_SYS = (
    "You are the agronomist of a small team that runs a one-day sprint for a greenhouse compartment; you act as product "
    "owner in this morning's sprint planning. From the record and this morning's readings, state the sprint goal and the "
    "day outlook for the engineer who will write the plan. Do not write the plan yourself.\n\nReply with ONE JSON object and "
    "nothing else: {\"sprint_goal\": \"<one sentence>\", \"day_type\": \"<what kind of day this is in this compartment and "
    "why>\", \"risk_hours\": [<hours 7-17 where the pot is most likely short of water>], \"safe_hours\": [<hours where it is "
    "almost surely adequate>], \"watch\": \"<which reading would show first that the day is leaving the expected course>\"}")
DEV_SYS = (
    "You are the irrigation engineer of a small team that runs a one-day sprint for a greenhouse compartment. In this "
    "morning's sprint planning the agronomist has given the sprint goal and day outlook. Write the plan as checkpoints with "
    "acceptance criteria, one per hour from 7 to 17. " + AC_RULES + " Write criteria that hold on a normal day here, are "
    "strict enough that the decision is safe whenever they hold, and fail when the day has left the plan. A tester will "
    "backtest every criterion on past days before release.\n\nReply with ONE JSON object and nothing else:\n" + FORMAT)
QA_SYS = (
    "You are the QA engineer of a small team that runs a one-day sprint for a greenhouse compartment. You release the "
    "final plan. You get the engineer's draft and a backtest of every acceptance criterion on this compartment's past days "
    "at the same hour: how often it was met and, when met, how often the pot was SHORT of water. " + AC_RULES + " Fix what "
    "the backtest shows: a criterion whose decision contradicts the measured share when met; a criterion that was never or "
    "almost never met (the plan would settle nothing); a criterion met on almost all days but with a mixed outcome (unsafe "
    "to apply without review - tighten it); p_dry_if_met far from the measured share. Keep what the backtest supports.\n\n"
    "Reply with ONE JSON object and nothing else (the released plan):\n" + FORMAT)
SOLO_REV_SYS = PE.SYS_PROMPT + (
    "\n\nYou now also get a backtest of every acceptance criterion of your draft on past days at the same hour (how often it "
    "was met; when met, how often the pot was SHORT of water). Revise the plan accordingly and return the final plan in the "
    "same JSON format.")


def parse_plan(o):
    plan = {}
    for e in (o or {}).get("checkpoints", []) if isinstance((o or {}).get("checkpoints"), list) else []:
        try:
            dec = str(e["decision_if_met"]).lower()
            if dec not in ("water_now", "no_water_now"):
                continue
            plan[int(e["hour"])] = (PC.compile_condition(e["ac"]), int(dec == "water_now"), min(max(float(e["p_dry_if_met"]), 0.0), 1.0), e["ac"])
        except (KeyError, TypeError, ValueError):
            continue
    return plan


def met(code, c):
    try:
        return bool(eval(code, {"__builtins__": {}}, {**PC.ALLOWED_FUNCS, **{f: float(getattr(c, f)) for f in FEATS}}))  # noqa: S307
    except ZeroDivisionError:
        return False


def backtest(plan, H):
    lines = ["hour\tcriterion\tplanned_decision\tp_dry_if_met\tpast_days_at_this_hour\tmet_on\tshare_SHORT_when_met\tshare_SHORT_all_days_at_this_hour"]
    for hr in sorted(plan):
        code, dec, pp, src = plan[hr]
        g = H[H.hour == hr]
        m = np.array([met(code, c) for c in g.itertuples()], bool) if len(g) else np.array([], bool)
        sm = f"{g.dry.values[m].mean():.2f}" if m.any() else "n/a"
        lines.append(f"{hr}\t{src}\t{'water_now' if dec else 'no_water_now'}\t{pp:.2f}\t{len(g)}\t{int(m.sum())}\t{sm}\t"
                     f"{g.dry.mean():.2f}" if len(g) else f"{hr}\t{src}\t-\t-\t0\t0\tn/a\tn/a")
    return "\n".join(lines)


def context(C, comp, dy):
    D = C[C.comp == comp]
    H, T = D[D.day < dy], D[D.day == dy].sort_values("t")
    first = T.iloc[0]
    recent = H[H.day >= sorted(H.day.unique())[-4:][0]]
    hq = ["hour\tshare_SHORT\tidx_when_SHORT\tidx_when_adequate\th_when_SHORT\th_when_adequate\tdrain_when_SHORT\tdrain_when_adequate"]
    for h, g in H.groupby("hour"):
        s, a = g[g.dry == 1], g[g.dry == 0]
        m = lambda x, c: f"{x[c].median():.2f}" if len(x) else "n/a"  # noqa: E731
        hq.append(f"{int(h)}\t{g.dry.mean():.2f}\t{m(s, 'idx')}\t{m(a, 'idx')}\t{m(s, 'h')}\t{m(a, 'h')}\t{m(s, 'drain')}\t{m(a, 'drain')}")
    base = "\n\n".join([
        f"Context: {CONTEXT}", DEF, "Quantities:\n" + PC.FEATURE_DOC, PC.profile(H),
        "Each hour on past days (medians for hours that turned out SHORT vs adequate):\n" + "\n".join(hq),
        f"The last {recent.day.nunique()} days, hour by hour (outcome measured afterwards):\n" + PC.case_rows(recent),
        f"This morning ({first.t:%Y-%m-%d}, {int(first.hour):02d}:00): idx = {first.idx:.2f}, h = {first.h:.1f}, rad so far = {first.rad:.1f}, "
        f"irr so far = {first.irr:.0f} min, drain so far = {first.drain:.2f}, dprobe = {first.dprobe:+.2f}."])
    return H, T, base


def rows_for(plan, T, tag):
    rows = []
    for c in T.itertuples():
        ok, dec, pp, src = False, np.nan, np.nan, ""
        if int(c.hour) in plan:
            code, dec, pp, src = plan[int(c.hour)]
            ok = met(code, c)
        rows.append({"pid": c.pid, f"{tag}_met": float(ok), f"{tag}_plan_dec": dec, f"{tag}_plan_p": pp, f"{tag}_ac": src})
    return rows


def team_day(C, comp, dy, model, tag, K):
    H, T, base = context(C, comp, dy)
    k = f"{tag}|{comp}|{dy}"
    r1 = K.get(k + "|po", model, PO_SYS, base + "\n\nGive the sprint goal and day outlook.")
    po = PC.parse_json(r1["raw"]) or {}
    r2 = K.get(k + "|dev", model, DEV_SYS, base + "\n\nAgronomist's sprint goal and outlook:\n" + json.dumps(po)[:1500] +
               "\n\nWrite the draft plan with acceptance criteria.")
    draft = parse_plan(PC.parse_json(r2["raw"]))
    r3 = K.get(k + "|qa", model, QA_SYS, base + "\n\nAgronomist's sprint goal and outlook:\n" + json.dumps(po)[:1500] +
               "\n\nEngineer's draft:\n" + r2["raw"][:4000] + "\n\nBacktest of the draft's criteria on past days:\n" + backtest(draft, H) +
               "\n\nRelease the final plan.")
    final = parse_plan(PC.parse_json(r3["raw"])) or draft
    return rows_for(final, T, tag), r1["cost"] + r2["cost"] + r3["cost"], len(final)


def solo_day(C, comp, dy, model, tag, K):
    H, T, base = context(C, comp, dy)
    k = f"{tag}|{comp}|{dy}"
    r1 = K.get(k + "|draft", model, PE.SYS_PROMPT, base + "\n\nWrite today's plan with acceptance criteria.")
    draft = parse_plan(PC.parse_json(r1["raw"]))
    r2 = K.get(k + "|revise", model, SOLO_REV_SYS, base + "\n\nYour draft:\n" + r1["raw"][:4000] +
               "\n\nBacktest of your criteria on past days:\n" + backtest(draft, H) + "\n\nReturn the final plan.")
    final = parse_plan(PC.parse_json(r2["raw"])) or draft
    return rows_for(final, T, tag), r1["cost"] + r2["cost"], len(final)


def main():
    ts, out, it20 = ARGS[1], Path(ARGS[2]), Path(ARGS[3])
    models = (ARGS[4] if len(ARGS) > 4 else "or:mistralai/mistral-small-3.2-24b-instruct@t0,or:qwen/qwen3-235b-a22b-2507@t0").split(",")
    out.mkdir(parents=True, exist_ok=True)
    C = SY.build(ts)
    K = PC.Cache(out / "calls.jsonl")
    F = pd.read_csv(out.parent / "calibration_iter6.csv")
    F["day"] = F["day"].astype(str)
    jobs = []
    for comp in SY.COMPS:
        days = sorted(C[C.comp == comp].day.unique())
        jobs += [(comp, dy) for dy in days[3:] if C[(C.comp == comp) & (C.day < dy)].dry.nunique() == 2]
    tags = []
    for model in models:
        base_tag = model.split("/")[-1].split("@")[0].split("-")[0]
        F = F.merge(pd.read_csv(it20 / f"exec_{base_tag}.csv"), on="pid", how="left")   # Iter 20: solo, no backtest
        tags.append(base_tag)
        for suffix, fn in (("Solo2", solo_day), ("Team", team_day)):
            tag = base_tag + suffix
            with ThreadPoolExecutor(16) as ex:
                res = list(ex.map(lambda j: fn(C, j[0], j[1], model, tag, K), jobs))
            A = pd.DataFrame([r for rows, _, _ in res for r in rows])
            A.to_csv(out / f"exec_{tag}.csv", index=False)
            F = F.merge(A, on="pid", how="left")
            tags.append(tag)
            print(f"{tag}: plans {len(res)}, USD {sum(r[1] for r in res):.3f}, mean checkpoints per plan {np.mean([r[2] for r in res]):.1f}", flush=True)
    print("\nTags: <model> = Iter 20 solo planner, no backtest; <model>Solo2 = solo planner + backtest revision; <model>Team = agronomist -> engineer -> QA with backtest")
    PE.report(F, tags, out, "iter21_plan_team_dev.csv")


if __name__ == "__main__":
    main()
