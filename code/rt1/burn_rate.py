"""Pilot D3 (no LLM): SRE error budget with burn-rate alerts, applied to the ask band.

System: calibrated agent + model tool (column of calibration_iter6.csv, calibrated online). Every evening the
scale gives yesterday's outcomes, so the error of the last W days is known next morning.
Policies for the ask band h of day D (ask when |p - 0.5| < h), per compartment, online:
  FIXED     band that minimised cost on all past days (Iters 13+; the reference)
  RECENT-k  band that minimised cost on the last k days only (control: plain recency, no alert)
  BURN      FIXED band, widened by STEP while the forced error of the last W days exceeds RATIO x the forced error
            of all earlier days (the "budget"); back to FIXED when it no longer does
A grid of BURN settings is reported in full (exploratory, nothing selected).
Also: is there anything to catch? Lag-1 correlation of the daily forced error, per compartment.
History uses all past days, scores are on development days (even day numbers), as in the rest of the log.
Usage: python burn_rate.py <rt1_opt_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
out = root / "burn_rate"
out.mkdir(exist_ok=True)
COL = "CAL agent + model tool"
F = pd.read_csv(root / "calibration_iter6.csv").dropna(subset=[COL]).sort_values(["comp", "t"])
F["day"] = F["day"].astype(str)
Hs = np.round(np.arange(0, 0.5, 0.05), 2)
rng = np.random.default_rng(0)


def loss(p, y, h, d):
    return np.where(np.abs(p - 0.5) < h, d, ((p >= 0.5).astype(int) != y).astype(float))


def best_band(tr, d):
    return float(min(Hs, key=lambda h: loss(tr[COL].values, tr.dry.values, h, d).mean()))


def run(policy, d, W=2, RATIO=1.5, STEP=0.1, k=5):
    L = pd.Series(np.nan, index=F.index)
    alarms = 0
    for comp in F.comp.unique():
        G = F[F.comp == comp]
        days = sorted(G.day.unique())
        for i, dy in enumerate(days):
            tr, te = G[G.day < dy], G[G.day == dy]
            if tr.day.nunique() < 3:
                continue
            if policy == "RECENT":
                h = best_band(tr[tr.day.isin(days[max(0, i - k):i])], d)
            else:
                h = best_band(tr, d)
                if policy == "BURN" and i > W + 2:
                    e = ((tr[COL] >= 0.5).astype(int) != tr.dry).astype(float)
                    rec, old = e[tr.day.isin(days[i - W:i])].mean(), e[~tr.day.isin(days[i - W:i])].mean()
                    if rec > RATIO * old:
                        h = min(h + STEP, 0.45)
                        alarms += int(te.day_no.iloc[0] % 2 == 0)
            L.loc[te.index] = loss(te[COL].values, te.dry.values, h, d)
    return L, alarms


dev = None
rows = []
for d in (0.2, 0.35):
    ref, _ = run("FIXED", d)
    D = F[(F.day_no % 2 == 0) & ref.notna()]
    cl = (D.comp + "|" + D.day).values
    u = np.unique(cl)
    idx = {k: np.where(cl == k)[0] for k in u}
    draws = [np.concatenate([idx[k] for k in rng.choice(u, len(u))]) for _ in range(3000)]
    r0 = ref.loc[D.index].values
    arms = [("FIXED (reference)", "FIXED", {})] + [(f"RECENT-{k}", "RECENT", {"k": k}) for k in (3, 5, 8)] + \
           [(f"BURN W={W} ratio={R} step={s}", "BURN", {"W": W, "RATIO": R, "STEP": s}) for W in (1, 2, 3) for R in (1.25, 1.5, 2.0) for s in (0.05, 0.1)]
    for name, pol, kw in arms:
        L, al = run(pol, d, **kw)
        a = L.loc[D.index].values
        diff = a - r0
        b = [diff[i].mean() for i in draws]
        r = {"d": d, "policy": name, "n": len(D), "cost": round(a.mean(), 4), "asks": round((a == d).mean(), 3),
             "minus FIXED": f"{diff.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]", "alarm days (dev)": al if pol == "BURN" else ""}
        for comp in ("trigger", "agrifusion"):
            r[comp] = round(a[(D.comp == comp).values].mean(), 3)
        rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(out / "d3_burn_rate_dev.csv", index=False)
pd.set_option("display.width", 240)
print(T.to_string(index=False))
print("\nIs there anything to catch? Daily forced error of the calibrated system, all days with a calibrated probability:")
for comp, G in F.groupby("comp"):
    e = ((G[COL] >= 0.5).astype(int) != G.dry).groupby(G.day).mean().values
    r1 = np.corrcoef(e[:-1], e[1:])[0, 1]
    perm = [np.corrcoef((s := rng.permutation(e))[:-1], s[1:])[0, 1] for _ in range(5000)]
    print(f"  {comp}: {len(e)} days, mean {e.mean():.3f}, sd between days {e.std(ddof=1):.3f}, lag-1 correlation {r1:+.2f} (permutation p = {(np.abs(perm) >= abs(r1)).mean():.3f})")
B = T[T.policy.str.startswith("BURN")]
for d in (0.2, 0.35):
    v = B[B.d == d].cost.values - T[(T.d == d) & (T.policy == "FIXED (reference)")].cost.values[0]
    print(f"BURN grid at d={d}: {int((v < 0).sum())} of {len(v)} settings below FIXED; range of differences {v.min():+.4f} to {v.max():+.4f}")
