"""Iter 22: DEFINITION OF DONE for the sprint plan — a code gate on every acceptance criterion.

No LLM calls. Takes the plans already written (Iter 20 solo; Iter 21 solo + backtest, team) and releases
a checkpoint for day D, hour h only if, on this compartment's past days at hour h, its criterion was met
at least N_MIN times and the planned decision was right on at least X of those hours. Unreleased or
failed checkpoints go to the execution agent (cached SYS), as in Iter 20.
Primary setting fixed in advance: X = 0.85, N_MIN = 3. Other X values are reported as a sensitivity check.
Dev subset only; day-block bootstrap for the whole-flow error against SYS on all hours and the model tool.

Usage: python dod_gate.py <timeseries_dir> <rt1_opt_dir>
"""
import sys
import warnings
from pathlib import Path

ARGS = list(sys.argv)
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import policy_ci as PC  # noqa: E402
import system as SY  # noqa: E402

FEATS, N_MIN = SY.FEATS, 3
PLANS = {"mistral solo": ("plan_exec", "mistral"), "mistral solo+backtest": ("plan_team", "mistralSolo2"), "mistral team": ("plan_team", "mistralTeam"),
         "qwen solo": ("plan_exec", "qwen3"), "qwen solo+backtest": ("plan_team", "qwen3Solo2"), "qwen team": ("plan_team", "qwen3Team")}


def main():
    ts, root = ARGS[1], Path(ARGS[2])
    C = SY.build(ts)
    F = pd.read_csv(root / "calibration_iter6.csv")
    F["sys_dec"] = (F.a_vote > 0.5).astype(float)
    F["gb_dec"] = (F.p_gb >= 0.5).astype(float)
    X = {c: g.sort_values("t") for c, g in C.groupby("comp")}
    rng = np.random.default_rng(0)
    out = []
    for name, (d, tag) in PLANS.items():
        A = pd.read_csv(root / d / f"exec_{tag}.csv").rename(columns=lambda c: c.replace(tag + "_", ""))
        A = A.merge(C[["pid", "comp", "day", "hour"]], on="pid")
        rate, n_met = [], []
        for r in A.itertuples():
            if not isinstance(r.ac, str) or not r.ac or not np.isfinite(r.plan_dec):
                rate.append(np.nan); n_met.append(0); continue
            g = X[r.comp]
            g = g[(g.day < r.day) & (g.hour == r.hour)]
            code = PC.compile_condition(r.ac)
            m = np.array([bool(eval(code, {"__builtins__": {}}, {**PC.ALLOWED_FUNCS, **dict(zip(FEATS, row))}))  # noqa: S307
                          for row in g[FEATS].astype(float).itertuples(index=False)], bool) if len(g) else np.array([], bool)
            n_met.append(int(m.sum()))
            rate.append(float((g.dry.values[m] == r.plan_dec).mean()) if m.any() else np.nan)
        A["bt_n"], A["bt_right"] = n_met, rate
        D = F.merge(A[["pid", "met", "plan_dec", "bt_n", "bt_right"]], on="pid")
        D = D[(D.day_no % 2 == 0)].dropna(subset=["p_gb"])
        cl = (D.comp + "|" + D.day.astype(str)).values
        u = np.unique(cl)
        idx = {k: np.where(cl == k)[0] for k in u}

        def ci(diff):
            bs = [np.concatenate([diff[idx[k]] for k in rng.choice(u, len(u))]).mean() for _ in range(2000)]
            return f"{diff.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"
        e_sys, e_gb = (D.sys_dec != D.dry).values.astype(float), (D.gb_dec != D.dry).values.astype(float)
        for x in (None, 0.7, 0.8, 0.85, 0.9, 0.95):
            rel = (D.met == 1) if x is None else ((D.met == 1) & (D.bt_n >= N_MIN) & (D.bt_right >= x))
            rel = rel.values
            flow_sys = np.where(rel, D.plan_dec != D.dry, D.sys_dec != D.dry).astype(float)
            flow_gb = np.where(rel, D.plan_dec != D.dry, D.gb_dec != D.dry).astype(float)
            S = D[rel]
            out.append({"planner": name, "gate X": "none" if x is None else x, "n": len(D), "settled by plan": round(rel.mean(), 2),
                        "plan error there": round((S.plan_dec != S.dry).mean(), 3) if len(S) else np.nan,
                        "SYS error there": round((S.sys_dec != S.dry).mean(), 3) if len(S) else np.nan,
                        "model error there": round((S.gb_dec != S.dry).mean(), 3) if len(S) else np.nan,
                        "flow (else SYS)": round(flow_sys.mean(), 3), "vs SYS all hours": ci(flow_sys - e_sys),
                        "flow (else model)": round(flow_gb.mean(), 3), "vs model all hours": ci(flow_gb - e_gb)})
    T = pd.DataFrame(out)
    T.to_csv(root / "dod_gate" / "iter22_dod_gate_dev.csv", index=False)
    pd.set_option("display.width", 260)
    print(f"SYS on all hours: {e_sys.mean():.3f}; model tool on all hours: {e_gb.mean():.3f} (n = {len(D)})")
    print(T.to_string(index=False))


if __name__ == "__main__":
    main()
