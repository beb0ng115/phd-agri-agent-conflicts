"""Pilot D6 (no LLM): postmortem -> regression test. A large miss of the advisor is kept as a named regression
case (not as a text lesson). Does a release rule built on those cases improve the learned model?

Learned model: gradient boosting retrained every morning on the compartment's past days (= one release per day).
Large miss: an hour on which the model released that day was wrong with |p - 0.5| >= 0.25 (known the evening
after, from the scale). The suite of day D holds all large misses of days < D.
Arms (online, per compartment):
  REF        retrain and release every day (reference)
  WEIGHT-w   suite cases weigh w (3 or 10) in training: "the next release must get these right"
  PLACEBO-w  the same number of random past hours weigh w (control: any re-weighting)
  GATE       the retrained model is released only if it fails no more suite cases than the model in service;
             otherwise the old release stays
Scores on development days: error, Brier; difference to REF with day-block bootstrap.
Usage: python regression_suite.py <timeseries_dir> <rt1_opt_dir>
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

FE = SY.FEATS
ts, root = ARGS[1], Path(ARGS[2])
out = root / "regression_suite"
out.mkdir(exist_ok=True)
MISS = 0.25
rng = np.random.default_rng(0)
C = SY.build(ts).sort_values("t").reset_index(drop=True)
ARMS = ["REF", "WEIGHT-3", "WEIGHT-10", "PLACEBO-3", "PLACEBO-10", "GATE"]
P = {a: pd.Series(np.nan, index=C.index) for a in ARMS}
info = []


def fit(tr, w=None):
    return GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(tr[FE].values, tr.dry.values, sample_weight=w)


for comp in SY.COMPS:
    G = C[C.comp == comp]
    suite, service, kept, releases = [], None, 0, 0
    for dy in sorted(G.day.unique())[3:]:
        tr, te = G[G.day < dy], G[G.day == dy]
        if tr.dry.nunique() < 2:
            continue
        m = fit(tr)
        p = m.predict_proba(te[FE].values)[:, 1]
        P["REF"].loc[te.index] = p
        ins = tr.index.isin(suite)
        for w in (3, 10):
            sw = np.where(ins, float(w), 1.0)
            P[f"WEIGHT-{w}"].loc[te.index] = fit(tr, sw).predict_proba(te[FE].values)[:, 1]
            pl = np.ones(len(tr))
            pl[rng.choice(len(tr), int(ins.sum()), replace=False)] = w
            P[f"PLACEBO-{w}"].loc[te.index] = fit(tr, pl).predict_proba(te[FE].values)[:, 1]
        if service is not None and suite:
            S_ = G.loc[suite]
            fail_new = ((m.predict_proba(S_[FE].values)[:, 1] >= 0.5).astype(int) != S_.dry.values).sum()
            fail_old = ((service.predict_proba(S_[FE].values)[:, 1] >= 0.5).astype(int) != S_.dry.values).sum()
            if fail_new <= fail_old:
                service, releases = m, releases + 1
            else:
                kept += 1
        else:
            service, releases = m, releases + 1
        P["GATE"].loc[te.index] = service.predict_proba(te[FE].values)[:, 1]
        big = te.index[((p >= 0.5).astype(int) != te.dry.values) & (np.abs(p - 0.5) >= MISS)]
        suite += list(big)
    info.append(f"{comp}: suite at the end {len(suite)} cases; GATE released {releases} times, kept the old release {kept} times")
D = C[C.scored & (C.day_no % 2 == 0)].copy()
for a in ARMS:
    D[a] = P[a].loc[D.index]
D = D.dropna(subset=ARMS)
rows = []
for comp in list(SY.COMPS) + ["both"]:
    G = D if comp == "both" else D[D.comp == comp]
    y = G.dry.values
    cl = (G.comp + "|" + G.day.astype(str)).values
    u = np.unique(cl)
    draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]
    e0 = ((G.REF >= 0.5).astype(int).values != y).astype(float)
    for a in ARMS:
        e = ((G[a] >= 0.5).astype(int).values != y).astype(float)
        b = [(e - e0)[i].mean() for i in draws]
        rows.append({"comp": comp, "arm": a, "n": len(G), "error": round(e.mean(), 3), "Brier": round(float(np.mean((G[a].values - y) ** 2)), 4),
                     "minus REF": f"{(e - e0).mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"})
T = pd.DataFrame(rows)
T.to_csv(out / "d6_regression_suite_dev.csv", index=False)
pd.set_option("display.width", 200)
print("\n".join(info))
print(T.to_string(index=False))
