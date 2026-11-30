"""Pilot D29 (no LLM): how many scale outcomes does the advisor need? The labelled history is thinned to a budget
of m weighed hours per day (random hours of each past day; m = 0.5 means one hour every second day), and the two
deciders that carry the system (Pilots D27-D28) are re-run on it:
  k-NN vote on the labelled past hours of the compartment (k = 4 and 8; standardised distance on the 7 features)
  learned model (gradient boosting) trained on the labelled past hours
Sensor readings of every hour stay available; only the outcomes are thinned. 30 random draws per budget.
Trigger development hours, past-only probe index. Reference: all labels; hour-of-day null from all labels;
the agent without anything from the scale (0.300, Pilot D27) as the level reached with no labels at all.
Usage: python label_budget.py <timeseries_dir> <rt1_opt_dir>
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

import refs_lib as RL  # noqa: E402
import system as SY  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "label_budget"
out.mkdir(exist_ok=True)
FE, DRAWS = SY.FEATS, 30
C = RL.build_past(ts)
G = C[C.comp == "trigger"].sort_values("t").reset_index(drop=True)
days = sorted(G.day.unique())
X, yall = G[FE].values.astype(float), G.dry.values.astype(float)
test = G.index[G.scored & (G.day_no % 2 == 0) & (G.day_no >= 5)].values
rng = np.random.default_rng(0)


def run(mask):
    """mask: which hours have a weighed outcome. Returns errors (k4, k8, model) per test hour."""
    e = {k: np.full(len(G), np.nan) for k in ("k4", "k8", "gb")}
    for dy in sorted(G.day[test].unique()):
        past = np.where((G.day.values < dy) & mask)[0]
        te = np.where(G.day.values == dy)[0]
        te = te[np.isin(te, test)]
        if len(past) == 0:
            for k in e:
                e[k][te] = (1.0 != yall[te]).astype(float)
            continue
        allpast = np.where(G.day.values < dy)[0]                      # readings of all past hours give the scale
        mu, sd = X[allpast].mean(axis=0), X[allpast].std(axis=0)
        sd[sd == 0] = 1
        Zp, Zt = (X[past] - mu) / sd, (X[te] - mu) / sd
        dist = ((Zt[:, None, :] - Zp[None, :, :]) ** 2).sum(axis=2)
        order = np.argsort(dist, axis=1)
        for k, name in ((4, "k4"), (8, "k8")):
            vote = yall[past][order[:, :k]].mean(axis=1) >= 0.5
            e[name][te] = (vote.astype(float) != yall[te]).astype(float)
        yp = yall[past]
        if len(np.unique(yp)) == 2 and len(past) >= 10:
            pr = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(X[past], yp).predict(X[te])
        else:
            pr = np.full(len(te), float(yp.mean() >= 0.5))
        e["gb"][te] = (pr != yall[te]).astype(float)
    return {k: v[test] for k, v in e.items()}


full = run(np.ones(len(G), bool))
cl = G.day.astype(str).values[test]
u = np.unique(cl)
draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]
null = np.full(len(G), np.nan)
for dy in days[3:]:
    tr, te = G[G.day < dy], G[G.day == dy]
    null[te.index] = (te.hour.map(tr.groupby("hour").dry.mean()).fillna(tr.dry.mean()) >= 0.5).astype(float).values
e_null = (null[test] != yall[test]).astype(float)
rows = []
for m in (0.25, 0.5, 1, 2, 3, 5, "all"):
    if m == "all":
        runs = [full]
    else:
        runs = []
        for _ in range(DRAWS):
            mask = np.zeros(len(G), bool)
            for dy in days:
                ix = np.where(G.day.values == dy)[0]
                n = int(m) if m >= 1 else int(rng.random() < m)
                if n:
                    mask[rng.choice(ix, min(n, len(ix)), replace=False)] = True
            runs.append(run(mask))
    r = {"weighed hours per day": m, "labels after 3 weeks": "about 230" if m == "all" else int(round(21 * m))}
    for name, lab in (("k4", "k-NN k=4"), ("k8", "k-NN k=8"), ("gb", "learned model")):
        per = np.mean([x[name] for x in runs], axis=0)
        errs = [x[name].mean() for x in runs]
        b = [(per - full[name])[i].mean() for i in draws]
        bn = [(per - e_null)[i].mean() for i in draws]
        r[f"{lab}: error"] = round(float(np.mean(errs)), 3)
        r[f"{lab}: range over draws"] = f"{min(errs):.3f}-{max(errs):.3f}" if len(errs) > 1 else ""
        r[f"{lab}: minus all labels"] = f"{(per - full[name]).mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
        r[f"{lab}: minus hour null"] = f"{(per - e_null).mean():+.3f} [{np.percentile(bn, 2.5):+.3f}, {np.percentile(bn, 97.5):+.3f}]"
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(out / "d29_label_budget_dev.csv", index=False)
pd.set_option("display.width", 250)
print(f"Trigger development hours: {len(test)} on {len(u)} days; hour-of-day null (all labels) {e_null.mean():.3f}; agent with nothing from the scale 0.300 (Pilot D27)")
print(T.T.to_string(header=False))
