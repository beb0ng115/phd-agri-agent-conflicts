"""Pilot D43 (no LLM): the warm-up curve of Pilot D37, day by day from 1 to 21 days of history.

Same design as D37 reading B: Trigger, past-only index, the 174 development hours on 16 days that each have at least
21 past days; every hour is decided with only the last n days of weighed outcomes (n = 1 ... 21, and all history).
Deciders: k-NN vote (k = 4) and gradient boosting (GB), refitted for each n; GB + Chow's rule at d = 0.2 (ask when
min(p, 1 - p) > d) as the asking version. Control: the label-free rule (index < 0.5), which needs no history.
Read-outs per n: error, accuracy, relative reduction against the rule, difference with a day-block 95% interval;
for the asking version: cost and share asked.
Usage: python learning_curve_daily.py <timeseries_dir> <rt1_opt_dir>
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
out = root / "learning_curve"
out.mkdir(exist_ok=True)
D_ASK = 0.2
C = RL.build_past(ts)
G = C[C.comp == "trigger"].sort_values("t").reset_index(drop=True)
X, y = G[SY.FEATS].values.astype(float), G.dry.values.astype(float)
days = sorted(G.day.unique())
dn = {d: i for i, d in enumerate(days)}
test_days = [d for d in days if dn[d] >= 21 and dn[d] % 2 == 0 and G.scored[G.day == d].all()]
WIN = list(range(1, 22)) + [0]
E = {w: {"knn": [], "gb": [], "ask_cost": [], "asked": []} for w in WIN}
rule, tday = [], []
for d in test_days:
    te = np.where(G.day.values == d)[0]
    tday += [str(d)] * len(te)
    rule += list(((G.idx.values[te] < 0.5).astype(float) != y[te]).astype(float))
    for w in WIN:
        lo = days[dn[d] - w] if w else days[0]
        past = np.where((G.day.values < d) & (G.day.values >= lo))[0]
        mu, sd = X[past].mean(axis=0), X[past].std(axis=0)
        sd[sd == 0] = 1
        dist = ((((X[te] - mu) / sd)[:, None, :] - ((X[past] - mu) / sd)[None, :, :]) ** 2).sum(axis=2)
        vote = (y[past][np.argsort(dist, axis=1)[:, :min(4, len(past))]].mean(axis=1) >= 0.5).astype(float)
        E[w]["knn"] += list((vote != y[te]).astype(float))
        if len(np.unique(y[past])) == 2:
            p = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(X[past], y[past]).predict_proba(X[te])[:, 1]
        else:
            p = np.full(len(te), float(y[past].mean()))
        wrong = ((p >= 0.5).astype(float) != y[te]).astype(float)
        a = np.minimum(p, 1 - p) > D_ASK
        E[w]["gb"] += list(wrong)
        E[w]["ask_cost"] += list(np.where(a, D_ASK, wrong))
        E[w]["asked"] += list(a.astype(float))
rule, tday = np.array(rule), np.array(tday)
rng = np.random.default_rng(0)
u = np.unique(tday)
draws = [np.concatenate([np.where(tday == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]
rows = []
for w in WIN:
    r = {"days of history": "all" if w == 0 else w}
    for nm, lab in (("knn", "k-NN"), ("gb", "model")):
        e = np.array(E[w][nm])
        b = [(e - rule)[i].mean() for i in draws]
        r[f"{lab} error"] = round(e.mean(), 3)
        r[f"{lab} accuracy %"] = round(100 * (1 - e.mean()), 1)
        r[f"{lab} error reduction vs rule %"] = round(100 * (rule.mean() - e.mean()) / rule.mean(), 1)
        r[f"{lab} minus rule"] = f"{(e - rule).mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
        r[f"{lab} clearly better"] = "yes" if np.percentile(b, 97.5) < 0 else "no"
    c = np.array(E[w]["ask_cost"])
    r["model + asking: cost d=0.2"] = round(c.mean(), 3)
    r["model + asking: share asked %"] = round(100 * np.mean(E[w]["asked"]), 1)
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(out / "d43_learning_curve_daily.csv", index=False)
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 30)
print(f"{len(rule)} test hours on {len(u)} days; label-free rule error {rule.mean():.3f} (accuracy {100 * (1 - rule.mean()):.1f}%)")
print(T.to_string(index=False))
