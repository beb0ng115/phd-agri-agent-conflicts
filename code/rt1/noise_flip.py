"""Pilot D2 (no LLM): flaky-test idea on the learned model. Re-run the model on the same hour with sensor noise;
are the decisions that flip the wrong ones, and is the flip rate a better ask signal than the model's own margin?

Learned model: gradient boosting trained online per compartment (as everywhere in this log). For each scored
development hour, R = 50 noisy copies of the six sensor features (hour untouched); noise is Gaussian with sd =
LEVEL x the feature's sd in the compartment's past days. Flip rate = share of copies whose decision differs from
the clean decision. Ask arms at the same number of asks (16.4% of hours, as in Pilot D4): highest flip rate,
smallest margin |p - 0.5|, random, hindsight. Unasked hours take the clean decision. Ties share the ask equally.
Usage: python noise_flip.py <timeseries_dir> <rt1_opt_dir>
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
out = root / "noise_flip"
out.mkdir(exist_ok=True)
LEVELS, R, SHARE = (0.05, 0.1, 0.2, 0.4), 50, 0.164
rng = np.random.default_rng(0)
C = SY.build(ts).sort_values("t").reset_index(drop=True)
C["p"] = np.nan
for lv in LEVELS:
    C[f"flip{lv}"] = np.nan
noisy = [i for i, f in enumerate(FE) if f != "hour"]
for comp in SY.COMPS:
    for dy in sorted(C[C.comp == comp].day.unique())[3:]:
        tr, te = C[(C.comp == comp) & (C.day < dy)], C[(C.comp == comp) & (C.day == dy)]
        if tr.dry.nunique() < 2:
            continue
        m = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(tr[FE].values, tr.dry.values)
        X = te[FE].values.astype(float)
        p = m.predict_proba(X)[:, 1]
        C.loc[te.index, "p"] = p
        sd = tr[FE].values.astype(float).std(axis=0)
        for lv in LEVELS:
            fl = np.zeros(len(X))
            for _ in range(R):
                Z = X.copy()
                Z[:, noisy] += rng.normal(0, 1, (len(X), len(noisy))) * sd[noisy] * lv
                fl += (m.predict_proba(Z)[:, 1] >= 0.5) != (p >= 0.5)
            C.loc[te.index, f"flip{lv}"] = fl / R
D = C[C.scored & (C.day_no % 2 == 0)].dropna(subset=["p"]).copy()
D[["pid", "comp", "day", "p"] + [f"flip{lv}" for lv in LEVELS]].to_csv(out / "d2_flip_rates.csv", index=False)


def weights(score, N):
    s = np.round(np.asarray(score, float), 9)
    cut = np.sort(s)[N - 1]
    w = (s < cut).astype(float)
    tie = s == cut
    w[tie] = (N - w.sum()) / tie.sum()
    return w


rows = []
for comp in list(SY.COMPS):
    G = D[D.comp == comp]
    y, p = G.dry.values, G.p.values
    err = ((p >= 0.5).astype(int) != y).astype(float)
    n = len(G)
    N = int(round(SHARE * n))
    cl = G.day.astype(str).values
    u = np.unique(cl)
    draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]
    arms = {"margin |p - 0.5|": weights(np.abs(p - 0.5), N), "random": np.full(n, N / n), "hindsight": weights(1 - err + 1e-6 * np.arange(n), N)}
    for lv in LEVELS:
        arms[f"flip rate, noise {lv} sd"] = weights(-G[f"flip{lv}"].values, N)
        arms[f"flip rate, noise {lv} sd, ties by margin"] = weights(-G[f"flip{lv}"].values + 1e-3 * np.abs(p - 0.5), N)
    ref = arms["margin |p - 0.5|"]
    for name, w in arms.items():
        c = w * 0.2 + (1 - w) * err
        diff = c - (ref * 0.2 + (1 - ref) * err)
        b = [diff[i].mean() for i in draws]
        r = {"comp": comp, "n": n, "error never asking": round(err.mean(), 3), "ask signal": name, "share of errors asked": round(float((w * err).sum() / err.sum()), 3),
             "cost d=0.2": round(c.mean(), 3), "minus margin": f"{diff.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"}
        if name.startswith("flip") and "ties" not in name:
            f = G[name.replace("flip rate, noise ", "flip").replace(" sd", "")].values
            r["hours that ever flip"] = round(float((f > 0).mean()), 3)
            r["error if flips / never flips"] = f"{err[f > 0].mean():.3f} / {err[f == 0].mean():.3f}" if (f > 0).any() and (f == 0).any() else ""
            r["corr with margin"] = round(float(np.corrcoef(f, np.abs(p - 0.5))[0, 1]), 2)
        rows.append(r)
T = pd.DataFrame(rows).fillna("")
T.to_csv(out / "d2_noise_flip_dev.csv", index=False)
pd.set_option("display.width", 260)
print(T.to_string(index=False))
