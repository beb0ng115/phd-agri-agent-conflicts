"""Batch 27 Nov, A10/A11: candidate sampling — the solo planner (Iter 20 prompt) writes several plans per day.

Each sample is one LLM call at temperature 1 with its own seed; samples are stored as separate planners
(exec_<tag>s<i>.csv) so that code-side selection (gate, backlog) can pool 1, 3 or 6 of them.
Online protocol as in Iter 20: the plan for day D uses days before D only.

Usage: python plan_sample.py <timeseries_dir> <out_dir> <model> <tag> <n_samples>
"""
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ARGS = list(sys.argv)
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import pandas as pd  # noqa: E402

import plan_exec as PE  # noqa: E402
import policy_ci as PC  # noqa: E402
import system as SY  # noqa: E402


def main():
    ts, out, model, tag, n = ARGS[1], Path(ARGS[2]), ARGS[3], ARGS[4], int(ARGS[5])
    out.mkdir(parents=True, exist_ok=True)
    PC.BUDGET_USD = 4.0
    C = SY.build(ts)
    K = PC.Cache(out / f"calls_{tag}.jsonl")
    jobs = []
    for comp in SY.COMPS:
        days = sorted(C[C.comp == comp].day.unique())
        jobs += [(comp, dy) for dy in days[3:] if C[(C.comp == comp) & (C.day < dy)].dry.nunique() == 2]
    for i in range(1, n + 1):
        t = f"{tag}s{i}"
        with ThreadPoolExecutor(16) as ex:
            res = list(ex.map(lambda j: PE.plan_day(C, j[0], j[1], f"{model}#{i}", t, K), jobs))
        pd.DataFrame([r for rows, _, _ in res for r in rows]).to_csv(out / f"exec_{t}.csv", index=False)
        print(f"{t}: plans {len(res)}, USD so far {PC.SPENT[0]:.3f}, checkpoints that did not compile {sum(r[2] for r in res)}", flush=True)


if __name__ == "__main__":
    main()
