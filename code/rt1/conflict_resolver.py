"""Pilot D18 (no LLM; follow-up of D12): can the conflict between the two evidence paths be resolved from history?

Conflict hour = the probe path and the water-balance path give different verdicts (visible at run time, no label
needed). Pilot D12: on these hours the SYS agent is at chance. Resolvers, all online (history = earlier days of
the same compartment):
  agent                 SYS forced decision (majority vote, seed 1)
  always probe / always water balance
  past conflicts        the path that was right more often in past conflict hours (probe path if none yet)
  past conflicts, hour  same, restricted to past conflict hours within +-1 h of this hour (falls back to the former)
  better path overall   the path with the lower error on all past hours
  learned model         gradient boosting on all past hours (p_gb)
  conflict model        gradient boosting trained on past CONFLICT hours only (>= 20 with both outcomes, else learned model)
  calibrated            calibrated agent + model
Software analogue: resolve a merge conflict from the record of which side was kept before.
Scores on development days, conflict hours only; day-block bootstrap.
Usage: python conflict_resolver.py <timeseries_dir> <rt1_opt_dir>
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
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402

import system as SY  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "conflict_resolver"
out.mkdir(exist_ok=True)
CAM = "CAL agent + model tool"
F = pd.read_csv(root / "calibration_iter6.csv").dropna(subset=["pvd", "wvd", "p_gb", CAM, "a_vote"]).sort_values(["comp", "t"]).reset_index(drop=True)
F["day"] = F["day"].astype(str)
F["conf"] = F.pvd != F.wvd
rng = np.random.default_rng(0)
rows, per = [], []
for comp, G in F.groupby("comp"):
    G = G.reset_index(drop=True)
    dec = {k: np.full(len(G), np.nan) for k in ("past conflicts", "past conflicts, hour", "better path overall", "conflict model")}
    for dy in G.day.unique():
        H, T = G[G.day < dy], G[(G.day == dy) & G.conf]
        if not len(T):
            continue
        HC = H[H.conf]
        side = "pvd" if (not len(HC) or (HC.pvd == HC.dry).mean() >= 0.5) else "wvd"
        dec["past conflicts"][T.index] = T[side].values
        for i, r in T.iterrows():
            h = HC[(HC.hour - r.hour).abs() <= 1]
            s = side if len(h) < 3 else ("pvd" if (h.pvd == h.dry).mean() >= 0.5 else "wvd")
            dec["past conflicts, hour"][i] = r[s]
        best = "pvd" if (not len(H) or (H.pvd != H.dry).mean() <= (H.wvd != H.dry).mean()) else "wvd"
        dec["better path overall"][T.index] = T[best].values
        if len(HC) >= 20 and HC.dry.nunique() == 2:
            m = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(HC[SY.FEATS].values, HC.dry.values)
            dec["conflict model"][T.index] = m.predict(T[SY.FEATS].values)
        else:
            dec["conflict model"][T.index] = (T.p_gb >= 0.5).astype(float).values
    D = G[G.conf & (G.day_no % 2 == 0)]
    y = D.dry.values.astype(float)
    arms = {"agent (SYS, seed 1)": (D.a_vote > 0.5).astype(float).values, "always probe path": D.pvd.values, "always water-balance path": D.wvd.values,
            **{k: v[D.index] for k, v in dec.items()}, "learned model": (D.p_gb >= 0.5).astype(float).values, "calibrated agent + model": (D[CAM] >= 0.5).astype(float).values}
    cl = D.day.values
    u = np.unique(cl)
    draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]
    e0 = (arms["agent (SYS, seed 1)"] != y).astype(float)
    alld = G[G.day_no % 2 == 0]
    print(f"{comp}: {len(D)} conflict hours on {len(u)} development days ({len(D) / len(alld):.3f} of scored hours); short of water on {y.mean():.3f} of them; "
          f"probe path right on {(D.pvd.values == y).mean():.3f}")
    for k, v in arms.items():
        e = (v != y).astype(float)
        b = [e[i].mean() for i in draws]
        bd = [(e - e0)[i].mean() for i in draws]
        rows.append({"comp": comp, "resolver": k, "n": len(D), "error on conflict hours": f"{e.mean():.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]",
                     "minus agent": f"{(e - e0).mean():+.3f} [{np.percentile(bd, 2.5):+.3f}, {np.percentile(bd, 97.5):+.3f}]"})
T = pd.DataFrame(rows)
T.to_csv(out / "d18_conflict_resolver_dev.csv", index=False)
pd.set_option("display.width", 220)
print(T.to_string(index=False))
