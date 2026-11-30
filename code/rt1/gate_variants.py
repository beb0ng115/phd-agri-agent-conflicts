"""Batch 27 Nov, A1-A3 (no LLM calls): controls and variants of the definition-of-done gate.

A1  no-agent control: the only 'criterion' for an hour is "always", with the decision = majority outcome of
    past days at that hour. Same gates. If the agent-written backlog does not beat this, the criteria add nothing.
A2  walk-forward track record: a criterion earns hits only on days AFTER the day it was written.
A3  rolling window: track record over the last 10 or 14 days only (criteria tied to the crop stage).
Gates: G0 = right >= 85% on >= 5 hits (Iter 24); G1 = G0 and precision >= base rate + 0.10 (Iter 26).
Dev subset; unsettled hours go to SYS; day-block bootstrap against SYS on all hours.

Usage: python gate_variants.py <timeseries_dir> <rt1_opt_dir> [pool_name=dir:tag,dir:tag ...]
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
from criteria_audit import hits  # noqa: E402

FEATS, X, NMIN = SY.FEATS, 0.85, 5


def main():
    ts, root = ARGS[1], Path(ARGS[2])
    pools = {"Mistral solo planner": [("plan_exec", "mistral")], "Qwen solo planner": [("plan_exec", "qwen3")]}
    for a in ARGS[3:]:
        name, spec = a.rsplit("=", 1)
        pools[name] = [tuple(x.split(":")) for x in spec.split(",")]
    C = SY.build(ts).sort_values("t").reset_index(drop=True)
    F = pd.read_csv(root / "calibration_iter6.csv")
    F["sys_dec"], F["gb_dec"] = (F.a_vote > 0.5).astype(float), (F.p_gb >= 0.5).astype(float)
    D = F[(F.day_no % 2 == 0)].dropna(subset=["p_gb"]).copy()
    import os
    if os.environ.get("HOUR_MIN"):  # score a part of the day only (B2: afternoon)
        D = D[D.hour >= int(os.environ["HOUR_MIN"])].copy()
    rng = np.random.default_rng(0)
    cl = (D.comp + "|" + D.day.astype(str)).values
    u = np.unique(cl)

    def ci(diff):
        bs = [np.concatenate([diff[cl == k] for k in rng.choice(u, len(u))]).mean() for _ in range(2000)]
        return f"{diff.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"
    e_sys, e_gb = (D.sys_dec != D.dry).values.astype(float), (D.gb_dec != D.dry).values.astype(float)
    out = []

    def add(name, variant, res):
        for g in ("G0", "G1"):
            dec = np.array([res.get(p, {}).get(g, np.nan) for p in D.pid], float)
            rel = np.isfinite(dec)
            f = np.where(rel, dec != D.dry.values, e_sys).astype(float)
            fg = np.where(rel, dec != D.dry.values, e_gb).astype(float)
            out.append({"source": name, "track record": variant, "gate": g, "settled": round(rel.mean(), 2),
                        "error there": round((dec[rel] != D.dry.values[rel]).mean(), 3) if rel.any() else np.nan,
                        "SYS there": round(e_sys[rel].mean(), 3) if rel.any() else np.nan,
                        "model there": round(e_gb[rel].mean(), 3) if rel.any() else np.nan,
                        "flow (else SYS)": round(f.mean(), 3), "vs SYS": ci(f - e_sys),
                        "flow (else model)": round(fg.mean(), 3), "vs model": ci(fg - e_gb)})

    # A1: no-agent control
    for win in (None, 14):
        res = {}
        for (comp, hour), G in C.groupby(["comp", "hour"]):
            G = G.sort_values("day")
            y, days = G.dry.values, G.day.values
            for j, pid in enumerate(G.pid.values):
                past = np.where(days < days[j])[0]
                if win:
                    past = past[-win:]
                if len(past) < NMIN:
                    continue
                maj = float(y[past].mean() >= 0.5)
                r = float((y[past] == maj).mean())
                # the criterion is 'always', so its precision IS the base rate: it can pass G0 but never G1
                res[pid] = {"G0": maj if r >= X else np.nan, "G1": np.nan}
        add("NO AGENT: hourly majority", "all past days" if not win else f"last {win} days", res)

    for pool, src in pools.items():
        L = []
        for d, tag in src:
            A = pd.read_csv(root / d / f"exec_{tag}.csv").rename(columns=lambda c: c.replace(tag + "_", ""))
            L.append(A.merge(C[["pid", "comp", "day", "hour"]], on="pid")[["comp", "day", "hour", "ac", "plan_dec"]])
        L = pd.concat(L).dropna(subset=["ac", "plan_dec"])
        L = L[L.ac != ""]
        R = {v: {} for v in ("all past days", "walk-forward (after written)", "last 10 days", "last 14 days")}
        for (comp, hour), G in C.groupby(["comp", "hour"]):
            G = G.sort_values("day")
            B = L[(L.comp == comp) & (L.hour == hour)].sort_values("day").drop_duplicates(["ac", "plan_dec"])
            if B.empty:
                continue
            rows = [dict(zip(FEATS, r)) for r in G[FEATS].astype(float).itertuples(index=False)]
            M = np.array([hits(ac, rows) for ac in B.ac])
            y, days, bdays, bdec = G.dry.values, G.day.values, B.day.values, B.plan_dec.values
            for j, pid in enumerate(G.pid.values):
                pastall = days < days[j]
                idxp = np.where(pastall)[0]
                masks = {"all past days": pastall}
                for w in (10, 14):
                    m = np.zeros(len(days), bool)
                    m[idxp[-w:]] = True
                    masks[f"last {w} days"] = m
                for v in R:
                    best = {"G0": None, "G1": None}
                    for i in np.where((bdays <= days[j]) & M[:, j])[0]:
                        pm = (pastall & (days > bdays[i])) if v.startswith("walk") else masks[v]
                        m = M[i] & pm
                        n = int(m.sum())
                        if n < NMIN:
                            continue
                        r = float((y[m] == bdec[i]).mean())
                        base = float((y[pm] == bdec[i]).mean())
                        if r >= X:
                            for g, ok in (("G0", True), ("G1", r >= base + 0.10)):
                                if ok and (best[g] is None or (r, n) > best[g][:2]):
                                    best[g] = (r, n, bdec[i])
                    R[v][pid] = {g: (b[2] if b else np.nan) for g, b in best.items()}
        for v in R:
            add(pool, v, R[v])
    T = pd.DataFrame(out)
    T.to_csv(root / "gate_variants" / "gate_variants_dev.csv", index=False)
    pd.set_option("display.width", 260)
    print(f"SYS on all hours {e_sys.mean():.3f}; model tool {e_gb.mean():.3f} (n = {len(D)})")
    print(T.to_string(index=False))


if __name__ == "__main__":
    main()
