"""Detail of Pilot D37, reading B: for each history window, the number of weighed hours actually used, the two
kinds of error of the nearest-neighbour vote, the per-day spread, and a worked example for one test hour.
Usage: python learning_curve_detail.py <timeseries_dir> <rt1_opt_dir>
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

import refs_lib as RL  # noqa: E402
import system as SY  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "learning_curve"
C = RL.build_past(ts)
G = C[C.comp == "trigger"].sort_values("t").reset_index(drop=True)
X, y = G[SY.FEATS].values.astype(float), G.dry.values.astype(float)
days = sorted(G.day.unique())
dn = {d: i for i, d in enumerate(days)}
test_days = [d for d in days if dn[d] >= 21 and dn[d] % 2 == 0 and G.scored[G.day == d].all()]
print(f"crop cycle in the file: {days[0]} to {days[-1]} ({len(days)} days with decision hours); test days: {len(test_days)}, from {test_days[0]} to {test_days[-1]}")
print("test days:", ", ".join(str(d)[5:] for d in test_days))
WIN = [1, 2, 3, 5, 7, 10, 14, 21, 0]
rows, perday = [], {}
for w in WIN:
    err, miss, fw, npast, dayerr = [], [], [], [], []
    for d in test_days:
        te = np.where(G.day.values == d)[0]
        lo = days[dn[d] - w] if w else days[0]
        past = np.where((G.day.values < d) & (G.day.values >= lo))[0]
        mu, sd = X[past].mean(axis=0), X[past].std(axis=0)
        sd[sd == 0] = 1
        dist = ((((X[te] - mu) / sd)[:, None, :] - ((X[past] - mu) / sd)[None, :, :]) ** 2).sum(axis=2)
        vote = (y[past][np.argsort(dist, axis=1)[:, :min(4, len(past))]].mean(axis=1) >= 0.5).astype(float)
        e = (vote != y[te]).astype(float)
        err += list(e); miss += list(((y[te] == 1) & (vote == 0)).astype(float)); fw += list(((y[te] == 0) & (vote == 1)).astype(float))
        npast.append(len(past)); dayerr.append(e.mean())
    perday[w] = dayerr
    rows.append({"days of history": "all" if w == 0 else w, "weighed hours used (mean)": round(float(np.mean(npast)), 0), "error": round(float(np.mean(err)), 3),
                 "missed dry": round(float(np.mean(miss)), 3), "false water": round(float(np.mean(fw)), 3),
                 "test days with error <= 0.2": int(np.sum(np.array(dayerr) <= 0.2)), "worst test day": round(float(np.max(dayerr)), 2)})
T = pd.DataFrame(rows)
T.to_csv(out / "learning_curve_by_window_detail.csv", index=False)
pd.set_option("display.width", 220)
te_all = np.concatenate([np.where(G.day.values == d)[0] for d in test_days])
rule = (G.idx.values[te_all] < 0.5).astype(float)
print(f"\ntest hours {len(te_all)}; short on {y[te_all].mean():.3f}; label-free rule: error {(rule != y[te_all]).mean():.3f}, missed dry {((y[te_all] == 1) & (rule == 0)).mean():.3f}, false water {((y[te_all] == 0) & (rule == 1)).mean():.3f}")
print(T.to_string(index=False))
P = pd.DataFrame({("all" if w == 0 else w): np.round(perday[w], 2) for w in (1, 3, 7, 0)}, index=[str(d)[5:] for d in test_days])
P["label-free rule"] = [round(float(((G.idx.values[G.day.values == d] < 0.5).astype(float) != y[G.day.values == d]).mean()), 2) for d in test_days]
P["share short"] = [round(float(y[G.day.values == d].mean()), 2) for d in test_days]
P.to_csv(out / "learning_curve_per_test_day.csv")
print("\nerror per test day (columns: days of history used):")
print(P.T.to_string())
# worked example: one test hour, neighbours found with 1 day and with 3 days of history
d = test_days[5]
i = np.where((G.day.values == d) & (G.hour.values == 9))[0][0]
print(f"\nworked example: {G.t.iloc[i]:%d/%m %H:00}; index {G.idx.iloc[i]:.2f}; hours since last shot {G.h.iloc[i]:.1f}; scale says {'SHORT' if y[i] else 'adequate'}; label-free rule says {'short' if G.idx.iloc[i] < 0.5 else 'adequate'}")
for w in (1, 3):
    past = np.where((G.day.values < d) & (G.day.values >= days[dn[d] - w]))[0]
    mu, sd = X[past].mean(axis=0), X[past].std(axis=0)
    sd[sd == 0] = 1
    o = np.argsort((((X[past] - mu) / sd - (X[i] - mu) / sd) ** 2).sum(axis=1))[:4]
    print(f"  with {w} day(s) of history ({len(past)} weighed hours): neighbours " + "; ".join(f"{G.t.iloc[past[j]]:%d/%m %Hh} idx {G.idx.iloc[past[j]]:.2f} -> {'short' if y[past[j]] else 'adequate'}" for j in o)
          + f" => vote says {'short' if y[past][o].mean() >= 0.5 else 'adequate'}")
