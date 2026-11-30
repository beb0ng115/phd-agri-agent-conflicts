"""Batch 27 Nov, A8 (no LLM): audit of the ask-a-person decision of the Iter 13 system, and a noisy person.

System: calibrated agent + model tool (probabilities from Iter 6), ask band tuned online per compartment.
(1) Ask precision = share of asked cases where the system's own forced decision would have been wrong;
    ask recall = share of the system's forced-decision errors that fall among the asked cases.
(2) The person is right with probability q (so asking costs d + (1 - q) in expectation); the band is tuned
    online with that cost. q = 1 is the assumption used so far.
Dev subset; cost = errors + asks * d, per decision.

Usage: python ask_audit.py <rt1_opt_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
F = pd.read_csv(root / "calibration_iter6.csv")
C = "CAL agent + model tool"
F = F[F[C].notna()].copy()
H = np.round(np.arange(0, 0.5, 0.05), 2)
rows, audit = [], []
for d in (0.2, 0.35):
    for q in (1.0, 0.95, 0.9, 0.8, 0.7):
        ask_cost = d + (1 - q)
        loss = pd.Series(np.nan, index=F.index)
        asked = pd.Series(False, index=F.index)
        for comp in F.comp.unique():
            for dy in sorted(F[F.comp == comp].day.unique()):
                tr, te = F[(F.comp == comp) & (F.day < dy)], F[(F.comp == comp) & (F.day == dy)]
                if tr.day.nunique() < 3:
                    continue
                L = lambda g, h: np.where(np.abs(g[C].values - 0.5) < h, ask_cost, ((g[C].values >= 0.5).astype(int) != g.dry.values).astype(float))  # noqa: E731
                h = min(H, key=lambda h: L(tr, h).mean())
                loss.loc[te.index] = L(te, h)
                asked.loc[te.index] = np.abs(te[C].values - 0.5) < h
        dev = F[(F.day_no % 2 == 0) & loss.notna()]
        a = asked.loc[dev.index].values
        wrong = ((dev[C].values >= 0.5).astype(int) != dev.dry.values)
        rows.append({"d": d, "person right q": q, "n": len(dev), "asks": round(a.mean(), 2), "cost": round(loss.loc[dev.index].mean(), 3),
                     "never-ask cost": round(wrong.mean(), 3),
                     "ask precision": round(wrong[a].mean(), 2) if a.any() else np.nan,
                     "ask recall": round(a[wrong].mean(), 2) if wrong.any() else np.nan,
                     "error on decided": round(wrong[~a].mean(), 3) if (~a).any() else np.nan})
T = pd.DataFrame(rows)
T.to_csv(root / "ask_audit" / "a8_ask_audit_dev.csv", index=False)
pd.set_option("display.width", 200)
print(T.to_string(index=False))
