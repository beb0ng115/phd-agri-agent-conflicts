"""Iter 24: SPRINT REVIEW AS CODE — a backlog of acceptance criteria with a track record.

The checked version of the Iter 19 retrospective. Every evening each criterion ever written for an hour
is re-scored on the outcomes so far; nothing is stored as free text. Next morning, for each hour, every
criterion in the backlog (written on any earlier day or today) that passes the definition of done on past
days (met >= N_MIN times, planned decision right >= X) is 'released'. At decision time the released
criteria that hold now are applied in order of track record (share right, then number of hits); the first
one settles the hour. Hours with no released criterion that holds go to the execution agent (cached SYS).

Primary setting fixed in advance: X = 0.85, N_MIN = 5 (stricter than Iter 22 because the backlog offers
many criteria to choose from). No LLM calls. Dev subset only.

Usage: python ac_backlog.py <timeseries_dir> <rt1_opt_dir>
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

FEATS = SY.FEATS
POOLS = {"Mistral solo planner": [("plan_exec", "mistral")], "Qwen solo planner": [("plan_exec", "qwen3")],
         "all six planners pooled": [("plan_exec", "mistral"), ("plan_exec", "qwen3"), ("plan_team", "mistralSolo2"),
                                     ("plan_team", "mistralTeam"), ("plan_team", "qwen3Solo2"), ("plan_team", "qwen3Team")]}


def main():
    ts, root = ARGS[1], Path(ARGS[2])
    C = SY.build(ts).sort_values("t").reset_index(drop=True)
    F = pd.read_csv(root / "calibration_iter6.csv")
    F["sys_dec"], F["gb_dec"] = (F.a_vote > 0.5).astype(float), (F.p_gb >= 0.5).astype(float)
    rng = np.random.default_rng(0)
    out = []
    for pool, src in POOLS.items():
        L = []
        for d, tag in src:
            A = pd.read_csv(root / d / f"exec_{tag}.csv").rename(columns=lambda c: c.replace(tag + "_", ""))
            L.append(A.merge(C[["pid", "comp", "day", "hour"]], on="pid")[["comp", "day", "hour", "ac", "plan_dec"]])
        L = pd.concat(L).dropna(subset=["ac", "plan_dec"])
        L = L[L.ac != ""]
        res = {}
        for (comp, hour), G in C.groupby(["comp", "hour"]):
            G = G.sort_values("day")
            B = L[(L.comp == comp) & (L.hour == hour)].sort_values("day").drop_duplicates(["ac", "plan_dec"])   # first day each criterion appeared
            if B.empty:
                continue
            rows = [dict(zip(FEATS, r)) for r in G[FEATS].astype(float).itertuples(index=False)]
            M = np.zeros((len(B), len(G)), bool)
            for i, ac in enumerate(B.ac):
                code = PC.compile_condition(ac)
                for j, env in enumerate(rows):
                    try:
                        M[i, j] = bool(eval(code, {"__builtins__": {}}, {**PC.ALLOWED_FUNCS, **env}))  # noqa: S307
                    except ZeroDivisionError:
                        pass
            y, days, bdays, bdec = G.dry.values, G.day.values, B.day.values, B.plan_dec.values
            for j, pid in enumerate(G.pid.values):
                past, avail = days < days[j], bdays <= days[j]
                best = {}
                for (x, nmin) in ((0.85, 5), (0.85, 3), (0.85, 8), (0.8, 5), (0.9, 5)):
                    cand = []
                    for i in np.where(avail & M[:, j])[0]:
                        m = M[i] & past
                        n = int(m.sum())
                        if n >= nmin:
                            r = float((y[m] == bdec[i]).mean())
                            if r >= x:
                                cand.append((r, n, bdec[i]))
                    best[(x, nmin)] = max(cand)[2] if cand else np.nan
                    if (x, nmin) == (0.85, 5):
                        best["record"] = max(cand)[:2] if cand else (np.nan, 0)
                res[pid] = best
        # per-case output at the primary setting (all days; used by Iter 25 as calibrator inputs)
        pd.DataFrame([{"pid": p_, "bl_dec": v[(0.85, 5)], "bl_right": v["record"][0], "bl_hits": v["record"][1]} for p_, v in res.items()]).to_csv(
            root / "ac_backlog" / f"backlog_{pool.split()[0].lower()}.csv", index=False)
        D = F[(F.day_no % 2 == 0)].dropna(subset=["p_gb"]).copy()
        cl = (D.comp + "|" + D.day.astype(str)).values
        u = np.unique(cl)

        def ci(diff):
            bs = [np.concatenate([diff[cl == k] for k in rng.choice(u, len(u))]).mean() for _ in range(2000)]
            return f"{diff.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"
        e_sys, e_gb = (D.sys_dec != D.dry).values.astype(float), (D.gb_dec != D.dry).values.astype(float)
        for key in ((0.85, 5), (0.85, 3), (0.85, 8), (0.8, 5), (0.9, 5)):
            dec = np.array([res.get(p, {}).get(key, np.nan) for p in D.pid])
            rel = np.isfinite(dec)
            S = D[rel]
            f_sys = np.where(rel, dec != D.dry.values, e_sys).astype(float)
            f_gb = np.where(rel, dec != D.dry.values, e_gb).astype(float)
            out.append({"backlog": pool, "X": key[0], "N_MIN": key[1], "n": len(D), "settled by backlog": round(rel.mean(), 2),
                        "error there": round((dec[rel] != S.dry.values).mean(), 3) if rel.any() else np.nan,
                        "SYS error there": round(e_sys[rel].mean(), 3) if rel.any() else np.nan,
                        "model error there": round(e_gb[rel].mean(), 3) if rel.any() else np.nan,
                        "flow (else SYS)": round(f_sys.mean(), 3), "vs SYS all hours": ci(f_sys - e_sys),
                        "flow (else model)": round(f_gb.mean(), 3), "vs model all hours": ci(f_gb - e_gb)})
        print(pool, "criteria in backlog:", len(L.drop_duplicates(["comp", "hour", "ac", "plan_dec"])), flush=True)
    T = pd.DataFrame(out)
    T.to_csv(root / "ac_backlog" / "iter24_ac_backlog_dev.csv", index=False)
    pd.set_option("display.width", 260)
    print(f"SYS on all hours: {e_sys.mean():.3f}; model tool on all hours: {e_gb.mean():.3f} (n = {len(D)})")
    print(T.to_string(index=False))


if __name__ == "__main__":
    main()
