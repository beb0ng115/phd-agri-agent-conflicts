"""Pilot D13 (no LLM): physical invariants as constraints on the learned model.

Pilot D1 found that the learned model breaks the physical direction (wetter probes -> not more 'short') in
32-42% of cases. Question: does forcing the model to respect the physics improve it?
Models, trained online on the compartment's past days (seven features), development days:
  GB            gradient boosting as used so far (reference)
  HGB           histogram gradient boosting, no constraint (control for the change of model class)
  HGB mono-3    constraints: probe wetness index down -> short up; hours since last shot up -> short up;
                probe change over 3 h up -> short down
  HGB mono-5    also: irrigation minutes today up -> short down; drain today up -> short down
Reported: error at p >= 0.5, AUROC, Brier, per compartment; paired day-block bootstrap against GB and against HGB.
Usage: python monotone_model.py <timeseries_dir> <rt1_opt_dir>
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
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import system as SY  # noqa: E402

FE = SY.FEATS            # hour, idx, h, rad, drain, irr, dprobe
ts, root = ARGS[1], Path(ARGS[2])
C = SY.build(ts).sort_values("t").reset_index(drop=True)
M3 = [0, -1, 1, 0, 0, 0, -1]
M5 = [0, -1, 1, 0, -1, -1, -1]
ARMS = {"GB (reference)": None, "HGB, no constraint": "hgb", "HGB mono-3 (index, hours, probe trend)": M3, "HGB mono-5 (+ irrigation, drain)": M5}
P = {a: pd.Series(np.nan, index=C.index) for a in ARMS}
for comp in SY.COMPS:
    for dy in sorted(C[C.comp == comp].day.unique())[3:]:
        tr, te = C[(C.comp == comp) & (C.day < dy)], C[(C.comp == comp) & (C.day == dy)]
        if tr.dry.nunique() < 2:
            continue
        for a, cst in ARMS.items():
            if cst is None:
                m = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0)
            else:
                m = HistGradientBoostingClassifier(max_iter=100, max_depth=2, learning_rate=0.1, random_state=0, min_samples_leaf=5,
                                                   monotonic_cst=None if cst == "hgb" else cst)
            P[a].loc[te.index] = m.fit(tr[FE].values, tr.dry.values).predict_proba(te[FE].values)[:, 1]
D = C[C.scored & (C.day_no % 2 == 0)].copy()
for a in ARMS:
    D[a] = P[a].loc[D.index]
D = D.dropna(subset=list(ARMS))
rng = np.random.default_rng(0)
cl = (D.comp + "|" + D.day.astype(str)).values
u = np.unique(cl)


def ci(diff):
    bs = [np.concatenate([diff[cl == k] for k in rng.choice(u, len(u))]).mean() for _ in range(3000)]
    return f"{diff.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"


err = {a: ((D[a] >= 0.5).astype(int) != D.dry).values.astype(float) for a in ARMS}
rows = []
for a in ARMS:
    r = {"model": a, "n": len(D), "error": round(err[a].mean(), 3), "AUROC": round(roc_auc_score(D.dry, D[a]), 3), "Brier": round(float(np.mean((D[a] - D.dry) ** 2)), 4),
         "vs GB": ci(err[a] - err["GB (reference)"]), "vs HGB unconstrained": ci(err[a] - err["HGB, no constraint"])}
    for comp in SY.COMPS:
        r[comp] = round(err[a][(D.comp == comp).values].mean(), 3)
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(root / "monotone" / "d13_monotone_dev.csv", index=False)
D[["pid"] + list(ARMS)].to_csv(root / "monotone" / "d13_probs.csv", index=False)
pd.set_option("display.width", 240)
print(T.to_string(index=False))
