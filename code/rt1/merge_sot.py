"""Experiments C1-lite and C2 (no LLM): merging two teams' records as one source of truth, and crop-stage models.

Learned model = gradient boosting on the seven features (the 'model tool'), trained online on past days.
C2  release / milestone idea: is a model that follows the crop stage better?
      own, last 14 / 21 days only;  own + crop age (day number) as a feature
C1  merge of sources of truth: does adding the OTHER team's past days (dated before the case) help?
      pooled raw            other team's cases added as they are
      pooled standardised   each team's features z-scored on its own past days (code-side translation)
      pooled + team flag    raw features plus a team indicator
Dev days; raw error at p >= 0.5, AUROC; paired day-block bootstrap against 'own, all past days'.
Usage: python merge_sot.py <timeseries_dir> <rt1_opt_dir>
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
from sklearn.metrics import roc_auc_score  # noqa: E402

import system as SY  # noqa: E402

FE = SY.FEATS
ts, root = ARGS[1], Path(ARGS[2])
C = SY.build(ts).sort_values("t").reset_index(drop=True)
C["team"] = (C.comp == "trigger").astype(float)
V = ["own, all past days", "own, last 14 days", "own, last 21 days", "own + crop age", "pooled raw", "pooled standardised", "pooled + team flag"]
P = {v: pd.Series(np.nan, index=C.index) for v in V}


def gb(Xtr, ytr, Xte):
    return GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(Xtr, ytr).predict_proba(Xte)[:, 1]


for comp in SY.COMPS:
    days = sorted(C[C.comp == comp].day.unique())
    for dy in days[3:]:
        own = C[(C.comp == comp) & (C.day < dy)]
        oth = C[(C.comp != comp) & (C.day < dy)]
        te = C[(C.comp == comp) & (C.day == dy)]
        if own.dry.nunique() < 2:
            continue
        P[V[0]].loc[te.index] = gb(own[FE].values, own.dry.values, te[FE].values)
        for w, name in ((14, V[1]), (21, V[2])):
            sub = own[own.day >= sorted(own.day.unique())[-w:][0]]
            if sub.dry.nunique() == 2:
                P[name].loc[te.index] = gb(sub[FE].values, sub.dry.values, te[FE].values)
        P[V[3]].loc[te.index] = gb(own[FE + ["day_no"]].values, own.dry.values, te[FE + ["day_no"]].values)
        if len(oth) >= 30 and oth.dry.nunique() == 2:
            both = pd.concat([own, oth])
            P[V[4]].loc[te.index] = gb(both[FE].values, both.dry.values, te[FE].values)
            mo, so = own[FE].mean(), own[FE].std().replace(0, 1)
            mt, st = oth[FE].mean(), oth[FE].std().replace(0, 1)
            Z = np.vstack([((own[FE] - mo) / so).values, ((oth[FE] - mt) / st).values])
            P[V[5]].loc[te.index] = gb(Z, both.dry.values, ((te[FE] - mo) / so).values)
            P[V[6]].loc[te.index] = gb(both[FE + ["team"]].values, both.dry.values, te[FE + ["team"]].values)
D = C[C.scored & (C.day_no % 2 == 0)].copy()
for v in V:
    D[v] = P[v].loc[D.index]
D = D.dropna(subset=V)
rng = np.random.default_rng(0)
cl = (D.comp + "|" + D.day.astype(str)).values
u = np.unique(cl)
e0 = ((D[V[0]] >= 0.5).astype(int) != D.dry).values.astype(float)
rows = []
for v in V:
    e = ((D[v] >= 0.5).astype(int) != D.dry).values.astype(float)
    bs = [np.concatenate([(e - e0)[cl == k] for k in rng.choice(u, len(u))]).mean() for _ in range(2000)]
    r = {"model": v, "n": len(D), "error": round(e.mean(), 3), "AUROC": round(roc_auc_score(D.dry, D[v]), 3),
         "vs own, all past days": f"{(e - e0).mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"}
    for comp in SY.COMPS:
        m = (D.comp == comp).values
        r[comp] = round(e[m].mean(), 3)
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(root / "merge_sot" / "c1_c2_models_dev.csv", index=False)
D[["pid"] + V].to_csv(root / "merge_sot" / "model_probs_all_variants.csv", index=False)
pd.set_option("display.width", 220)
print(T.to_string(index=False))
