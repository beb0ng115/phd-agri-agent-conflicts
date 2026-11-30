"""Batch 27 Nov, B2: sprint length — re-plan at midday (two sprints a day) vs one morning plan.

At 12:00 the planner sees the same record of past days as in the morning plus this morning's hourly sensor
readings (07-11 h; NO outcomes of today: the scale outcome is only used after the day ends, as everywhere
else) and writes checkpoints with acceptance criteria for 12-17 h. Same output format as Iter 20, so the
gate and backlog code can score it. Compared, on afternoon hours only, with the morning plan of the same
planner and seed (plan_samples/exec_<tag>s1.csv) and with the no-agent control.

Usage: python plan_midday.py <timeseries_dir> <out_dir> <model> <tag>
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

import plan_exec as PE  # noqa: E402
import plan_team as PT  # noqa: E402
import policy_ci as PC  # noqa: E402
import system as SY  # noqa: E402

SYS_PROMPT = PE.SYS_PROMPT.replace("It is early morning.", "It is midday (12:00); the morning of today has already happened.").replace(
    "For every hour from 7 to 17 give:", "For every hour from 12 to 17 give:").replace("one per hour 7..17", "one per hour 12..17").replace(
    '{"hour": 7,', '{"hour": 12,')


def one(C, comp, dy, model, tag, K):
    H, T, base = PT.context(C, comp, dy)
    morning = T[T.hour < 12]
    if morning.empty or T[T.hour >= 12].empty:
        return [], 0.0
    lines = ["hour\tidx\th\trad\tdrain\tirr\tdprobe"] + [
        f"{int(r.hour)}\t{r.idx:.2f}\t{r.h:.1f}\t{r.rad:.1f}\t{r.drain:.2f}\t{r.irr:.0f}\t{r.dprobe:+.2f}" for r in morning.itertuples()]
    user = base + "\n\nThis morning, hour by hour (readings only; today's outcomes are not known yet):\n" + "\n".join(lines) + \
        "\n\nWrite the plan for the rest of today (12-17 h) with acceptance criteria."
    r = K.get(f"{tag}|{comp}|{dy}|midplan", model, SYS_PROMPT, user)
    plan = PT.parse_plan(PC.parse_json(r["raw"]))
    plan = {h: v for h, v in plan.items() if h >= 12}
    return PT.rows_for(plan, T[T.hour >= 12], tag), r["cost"]


def main():
    ts, out, model, tag = ARGS[1], Path(ARGS[2]), ARGS[3], ARGS[4]
    out.mkdir(parents=True, exist_ok=True)
    PC.BUDGET_USD = 2.0
    C = SY.build(ts)
    K = PC.Cache(out / f"calls_{tag}.jsonl")
    jobs = []
    for comp in SY.COMPS:
        days = sorted(C[C.comp == comp].day.unique())
        jobs += [(comp, dy) for dy in days[3:] if C[(C.comp == comp) & (C.day < dy)].dry.nunique() == 2]
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(lambda j: one(C, j[0], j[1], f"{model}#1", tag, K), jobs))
    pd.DataFrame([r for rows, _ in res for r in rows]).to_csv(out / f"exec_{tag}.csv", index=False)
    print(f"{tag}: midday plans {sum(1 for r in res if r[0])}, USD {sum(r[1] for r in res):.3f}", flush=True)


if __name__ == "__main__":
    main()
