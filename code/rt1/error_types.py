"""Accuracy and the two kinds of error per decider, per compartment (forced decision, no asking).

missed dry  = the pot was short of water and the decider said "no water now" (share of all hours)
false water = the pot was adequately supplied and the decider said "water now" (share of all hours)
Also: share of the short hours that are caught (recall) and share of the adequate hours left alone (specificity).
Deciders: hour-of-day null (majority outcome of past days at that hour), the two hand rules, the learned model,
the SYS agent (majority vote, seed 1), the calibrated agent + model at 0.5. Development days and odd days
(the odd days were the validation days; per-compartment reading is post hoc).
Usage: python error_types.py <rt1_opt_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
out = root / "error_types"
out.mkdir(exist_ok=True)
CAM = "CAL agent + model tool"
F = pd.read_csv(root / "calibration_iter6.csv").sort_values(["comp", "t"]).reset_index(drop=True)
F["null_hour"] = np.nan
for comp, G in F.groupby("comp"):
    for dy in G.day.unique():
        H, T = G[G.day < dy], G[G.day == dy]
        if len(H):
            m = H.groupby("hour").dry.mean()
            F.loc[T.index, "null_hour"] = (T.hour.map(m).fillna(H.dry.mean()) >= 0.5).astype(float).values
D = F.dropna(subset=["p_gb", CAM, "pvd", "wvd", "a_vote", "null_hour"])
DEC = {"null: hour of day": D.null_hour, "rule: probes": D.pvd, "rule: water balance": D.wvd, "learned model": (D.p_gb >= 0.5).astype(float),
       "SYS agent": (D.a_vote > 0.5).astype(float), "calibrated agent + model": (D[CAM] >= 0.5).astype(float)}
rows = []
for comp in ("trigger", "agrifusion"):
    for part, mask in (("development days", D.day_no % 2 == 0), ("odd days", D.day_no % 2 == 1)):
        m = (D.comp == comp) & mask
        y = D.dry[m].values
        for name, dec in DEC.items():
            d = dec[m].values
            rows.append({"compartment": comp, "days": part, "decider": name, "n": int(m.sum()), "share short": round(y.mean(), 3),
                         "accuracy": round(float((d == y).mean()), 3), "missed dry": round(float(((y == 1) & (d == 0)).mean()), 3),
                         "false water": round(float(((y == 0) & (d == 1)).mean()), 3),
                         "short hours caught": round(float(d[y == 1].mean()), 3), "adequate hours left alone": round(float(1 - d[y == 0].mean()), 3),
                         "says water": round(float(d.mean()), 3)})
T = pd.DataFrame(rows)
T.to_csv(out / "error_types.csv", index=False)
pd.set_option("display.width", 220)
print(T.to_string(index=False))
