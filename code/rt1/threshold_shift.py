"""Pilot D31 (no LLM): is the 0.211 of Pilot D30 a threshold effect? There a prior of two votes for "short" (agent
or placebo) in the 4-neighbour vote gave 0.211-0.215 against 0.231 for the plain vote. Here the decision threshold
of the plain deciders is moved, with all labels:
  k-NN vote, k = 4 and k = 8: "short" when the share of short neighbours >= t
  learned model: "short" when p >= t
Fixed thresholds (hindsight reading) and a threshold chosen ONLINE: for each day, the t that minimised the error
of the same decider on the past days. Trigger development hours, past-only probe index.
Usage: python threshold_shift.py <timeseries_dir> <rt1_opt_dir>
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
out = root / "threshold_shift"
out.mkdir(exist_ok=True)
FE = SY.FEATS
C = RL.build_past(ts)
G = C[C.comp == "trigger"].sort_values("t").reset_index(drop=True)
X, y = G[FE].values.astype(float), G.dry.values.astype(float)
S = {"k-NN k=4": np.full(len(G), np.nan), "k-NN k=8": np.full(len(G), np.nan), "learned model": np.full(len(G), np.nan)}
for dy in sorted(G.day.unique())[3:]:
    past, te = np.where(G.day.values < dy)[0], np.where(G.day.values == dy)[0]
    if len(np.unique(y[past])) < 2:
        continue
    mu, sd = X[past].mean(axis=0), X[past].std(axis=0)
    sd[sd == 0] = 1
    order = np.argsort(((((X[te] - mu) / sd)[:, None, :] - ((X[past] - mu) / sd)[None, :, :]) ** 2).sum(axis=2), axis=1)
    S["k-NN k=4"][te] = y[past][order[:, :4]].mean(axis=1)
    S["k-NN k=8"][te] = y[past][order[:, :8]].mean(axis=1)
    S["learned model"][te] = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(X[past], y[past]).predict_proba(X[te])[:, 1]
GRID = {"k-NN k=4": [0.25, 0.5, 0.75], "k-NN k=8": [0.25, 0.375, 0.5, 0.625, 0.75], "learned model": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]}
test = np.where(G.scored.values & (G.day_no.values % 2 == 0) & np.isfinite(S["learned model"]))[0]
rng = np.random.default_rng(0)
cl = G.day.astype(str).values[test]
u = np.unique(cl)
draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]
rows = []
for name, s in S.items():
    ref = ((s[test] >= 0.5).astype(float) != y[test]).astype(float)
    # online threshold: best on past days (all scored past hours with a score), default 0.5
    dec = np.full(len(G), np.nan)
    chosen = []
    for dy in sorted(G.day[test].unique()):
        past = np.where((G.day.values < dy) & np.isfinite(s))[0]
        te = np.where(G.day.values == dy)[0]
        t_ = 0.5
        if len(past) >= 30:
            errs = [((s[past] >= t).astype(float) != y[past]).mean() for t in GRID[name]]
            t_ = GRID[name][int(np.argmin(errs))] if min(errs) < ((s[past] >= 0.5).astype(float) != y[past]).mean() else 0.5
        chosen.append(t_)
        dec[te] = (s[te] >= t_).astype(float)
    arms = {f"t = {t}": (s[test] >= t).astype(float) for t in GRID[name]}
    arms["t chosen online"] = dec[test]
    for a, d in arms.items():
        e = (d != y[test]).astype(float)
        b = [(e - ref)[i].mean() for i in draws]
        rows.append({"decider": name, "threshold": a, "error": round(e.mean(), 3), "missed dry": round(float(((y[test] == 1) & (d == 0)).mean()), 3),
                     "false water": round(float(((y[test] == 0) & (d == 1)).mean()), 3), "says short": round(float(d.mean()), 3),
                     "minus t = 0.5": f"{(e - ref).mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]",
                     "thresholds used": ", ".join(f"{t}: {chosen.count(t)} days" for t in sorted(set(chosen))) if a == "t chosen online" else ""})
T = pd.DataFrame(rows)
T.to_csv(out / "d31_threshold_shift_dev.csv", index=False)
pd.set_option("display.width", 230)
print(f"Trigger development hours: {len(test)} on {len(u)} days; share short {y[test].mean():.3f}")
print(T.to_string(index=False))
