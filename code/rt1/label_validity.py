"""Pilot D14 (no LLM): construct validity of the ground truth — does the scale threshold mean "short of water"?

Source practice: benchmark rigour and construct validity (Zhu et al., NeurIPS 2025 Datasets & Benchmarks,
arXiv 2507.02825; Bean et al., NeurIPS 2025 D&B, arXiv 2511.04703): check the oracle with null models and
sensitivity before trusting scores. Ranks from memory.
Our label: deficit = (maximum pot weight of the last 24 h) - (weight now); "short" if deficit >= tau
(Trigger: 25 g; Agrifusion: its 64th percentile). Questions:
  1 How much of the label can a NULL advisor get: always the majority, or hour of day only?
  2 How fragile is the label: share of hours whose label flips when tau moves by -20% / +20%?
  3 Does the ranking "learned model > hour-only > majority" survive other thresholds?
Development days; learned model = gradient boosting on the seven features, trained online on the re-defined label.
Usage: python label_validity.py <timeseries_dir> <rt1_opt_dir>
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
C = SY.build(ts).sort_values("t").reset_index(drop=True)
rows, flip = [], []
for comp in SY.COMPS:
    G = C[C.comp == comp].copy()
    tau0 = float(G.tau.iloc[0])
    lo, hi = (G.deficit >= 0.8 * tau0), (G.deficit >= 1.2 * tau0)
    base = G.deficit >= tau0
    dv = (G.scored & (G.day_no % 2 == 0)).values
    flip.append({"compartment": comp, "tau": round(tau0, 3), "share short": round(base[dv].mean(), 3),
                 "label flips if tau -20%": round((lo != base)[dv].mean(), 3), "label flips if tau +20%": round((hi != base)[dv].mean(), 3),
                 "within 20% of tau": round(((G.deficit - tau0).abs() < 0.2 * tau0)[dv].mean(), 3),
                 "deficit quartiles": " / ".join(f"{v:.3g}" for v in G.deficit[dv].quantile([0.25, 0.5, 0.75]))})
    for f in (0.6, 0.8, 1.0, 1.2, 1.4):
        tau = f * tau0
        G["y"] = (G.deficit >= tau).astype(int)
        days = sorted(G.day.unique())
        pm, ph, pk = (pd.Series(np.nan, index=G.index) for _ in range(3))
        for dy in days[3:]:
            tr, te = G[G.day < dy], G[G.day == dy]
            if tr.y.nunique() < 2:
                continue
            pm.loc[te.index] = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(tr[SY.FEATS].values, tr.y.values).predict(te[SY.FEATS].values)
            hr = tr.groupby("hour").y.mean()
            ph.loc[te.index] = [float(hr.get(h, tr.y.mean()) >= 0.5) for h in te.hour]
            pk.loc[te.index] = float(tr.y.mean() >= 0.5)
        D = G[dv & pm.notna().values]
        e = lambda s: float((s.loc[D.index] != D.y).mean())  # noqa: E731
        em, eh, ek = e(pm), e(ph), e(pk)
        rows.append({"compartment": comp, "tau factor": f, "tau": round(tau, 3), "share short": round(D.y.mean(), 3), "n": len(D),
                     "always majority": round(ek, 3), "hour of day only": round(eh, 3), "learned model": round(em, 3),
                     "model skill over majority": round(1 - em / ek, 3) if ek > 0 else np.nan,
                     "model skill over hour-only": round(1 - em / eh, 3) if eh > 0 else np.nan})
T, Fp = pd.DataFrame(rows), pd.DataFrame(flip)
T.to_csv(root / "label_validity" / "d14_threshold_sensitivity_dev.csv", index=False)
Fp.to_csv(root / "label_validity" / "d14_label_fragility_dev.csv", index=False)
pd.set_option("display.width", 220)
print(Fp.to_string(index=False))
print()
print(T.to_string(index=False))
