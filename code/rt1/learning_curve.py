"""How long until the framework is better than its day-one rule? (no LLM)
Two readings on Trigger, past-only probe index:
  A  by days of history at decision time (explorer/data.json, development hours): error of each decider and
     cost of the calibrated ask policy, in bins of days since the start. Confounded by the season (the share
     of "short" hours changes over the crop cycle), so read together with B.
  B  history length held fixed: every development hour with at least 21 past days is decided with only the
     last n days of weighed outcomes (n = 1, 2, 3, 5, 7, 10, 14, 21, all). Same test hours for every n, so the
     only thing that changes is how much history the decider has. Compared with the label-free rule
     (index < 0.5), which needs no history.
Usage: python learning_curve.py <timeseries_dir> <rt1_opt_dir>
"""
import json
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
pd.set_option("display.width", 220)

# ---- A: by days of history
H = json.load(open(Path(__file__).parent / "explorer" / "data.json"))["hours"]
rows = []
for h in H:
    r = {"past_days": h["past_days"], "short": h["short"]}
    for k, v in h["deciders"].items():
        r[k] = float(v["water"] != h["short"])
    a = h.get("ask")
    if a:
        ask = abs(a["p_cal"] - 0.5) < a["band"]["0.2"]
        r["cal_cost"] = 0.2 if ask else float((a["p_cal"] >= 0.5) != h["short"])
        r["cal_ask"] = float(ask)
    rows.append(r)
A = pd.DataFrame(rows)
A["bin"] = pd.cut(A.past_days, [0, 10, 20, 30, 40, 100], labels=["5–10", "11–20", "21–30", "31–40", "41+"])
g = A.groupby("bin", observed=True)
TA = pd.DataFrame({"hours": g.size(), "share short": g.short.mean().round(2), "null: hour of day": g.null_hour.mean().round(3), "rule: index < 0.5": g.rule_half.mean().round(3),
                   "agent, no scale": g.agent_no_scale.mean().round(3), "k-NN vote": g.knn4.mean().round(3), "learned model": g.model.mean().round(3), "SYS agent": g.agent_sys.mean().round(3),
                   "calibrated + ask: cost": g.cal_cost.mean().round(3), "share asked": g.cal_ask.mean().round(2)})
TA.to_csv(out / "learning_curve_by_history.csv")
print("A  error by days of history at decision time (Trigger development hours)")
print(TA.to_string())

# ---- B: fixed test hours, history window varied
C = RL.build_past(ts)
G = C[C.comp == "trigger"].sort_values("t").reset_index(drop=True)
X, y = G[SY.FEATS].values.astype(float), G.dry.values.astype(float)
days = sorted(G.day.unique())
dn = {d: i for i, d in enumerate(days)}
test_days = [d for d in days if dn[d] >= 21 and dn[d] % 2 == 0 and G.scored[G.day == d].all()]
WIN = [1, 2, 3, 5, 7, 10, 14, 21, 0]
E = {w: {"knn": [], "gb": []} for w in WIN}
rule, lab, tday = [], [], []
for d in test_days:
    te = np.where(G.day.values == d)[0]
    lab += list(y[te]); tday += [str(d)] * len(te)
    rule += list(((G.idx.values[te] < 0.5).astype(float) != y[te]).astype(float))
    for w in WIN:
        lo = days[dn[d] - w] if w else days[0]
        past = np.where((G.day.values < d) & (G.day.values >= lo))[0]
        mu, sd = X[past].mean(axis=0), X[past].std(axis=0)
        sd[sd == 0] = 1
        dist = ((((X[te] - mu) / sd)[:, None, :] - ((X[past] - mu) / sd)[None, :, :]) ** 2).sum(axis=2)
        k = min(4, len(past))
        vote = (y[past][np.argsort(dist, axis=1)[:, :k]].mean(axis=1) >= 0.5).astype(float)
        E[w]["knn"] += list((vote != y[te]).astype(float))
        if len(np.unique(y[past])) == 2:
            pr = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(X[past], y[past]).predict(X[te])
        else:
            pr = np.full(len(te), y[past].mean() >= 0.5, float)
        E[w]["gb"] += list((pr != y[te]).astype(float))
rule, tday = np.array(rule), np.array(tday)
rng = np.random.default_rng(0)
u = np.unique(tday)
draws = [np.concatenate([np.where(tday == k_)[0] for k_ in rng.choice(u, len(u))]) for _ in range(3000)]
rowsB = []
for w in WIN:
    r = {"days of history used": "all" if w == 0 else w, "weighed hours (about)": "all" if w == 0 else w * 11}
    for nm, lab_ in (("knn", "k-NN vote"), ("gb", "learned model")):
        e = np.array(E[w][nm])
        b = [(e - rule)[i].mean() for i in draws]
        r[lab_] = round(e.mean(), 3)
        r[lab_ + " minus label-free rule"] = f"{(e - rule).mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
    rowsB.append(r)
TB = pd.DataFrame(rowsB)
TB.to_csv(out / "learning_curve_by_window.csv", index=False)
print(f"\nB  same {len(rule)} test hours on {len(u)} days (each with at least 21 past days); label-free rule on these hours: {rule.mean():.3f}")
print(TB.to_string(index=False))
