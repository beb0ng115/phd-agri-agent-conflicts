"""Pilot D11: change-point detection on daily sensor summaries, without labels (as in CI performance-regression
detection: split the series where a permutation test says the level changed).

Streams per compartment, development days only (even day numbers), one value per day over the decision hours:
mean probe index, mean hours since last shot, drain at the last hour, irrigation minutes at the last hour, and the
advice rate of the learned model (share of hours with p_gb >= 0.5).
Detectors, all online (day t uses days <= t):
  CP     best split of the current segment by standardised mean difference, permutation p < ALPHA, both sides >= 3
         days; after an alarm the segment restarts at the split
  FIXED  value outside mean +- 3 sd of the first 7 days (one alarm per run of exceedances)
  ROLL   value outside mean +- 3 sd of the previous 7 days
Tests: (1) alarms on the streams as recorded (per 7 days); (2) a step of 1, 2 or 3 day-to-day sd injected at every
possible start day: detected within 5 days, delay; (3) with the scale labels, for the record only: error of the
learned model in the 4 days after a CP alarm on the recorded streams vs the 4 days before.
Usage: python change_point.py <rt1_opt_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
out = root / "change_point"
out.mkdir(exist_ok=True)
ALPHA, NPERM, MINSEG, BASE, WIN = 0.01, 400, 3, 7, 5
rng = np.random.default_rng(0)
F = pd.read_csv(root / "calibration_iter6.csv")
F = F[F.day_no % 2 == 0].sort_values(["comp", "t"])


def daily(G):
    g = G.groupby("day")
    return pd.DataFrame({"probe index": g.idx.mean(), "hours since shot": g.h.mean(), "drain": g.drain.last(), "irrigation": g.irr.last(),
                         "advice rate": g.apply(lambda d: (d.p_gb >= 0.5).mean() if d.p_gb.notna().any() else np.nan),
                         "model error": g.apply(lambda d: ((d.p_gb >= 0.5) != (d.dry == 1)).mean() if d.p_gb.notna().any() else np.nan)})


def best_split(x):
    n = len(x)
    c = np.cumsum(x)
    k = np.arange(MINSEG, n - MINSEG + 1)
    stat = np.abs(c[k - 1] / k - (c[-1] - c[k - 1]) / (n - k)) * np.sqrt(k * (n - k) / n)
    j = int(np.argmax(stat))
    return float(stat[j]), int(k[j])


def cp_alarms(x):
    """Online: returns list of (alarm day index, estimated first day of the new level)."""
    al, start = [], 0
    for t in range(len(x)):
        seg = x[start:t + 1]
        if len(seg) < 2 * MINSEG or np.std(seg) == 0:
            continue
        s, k = best_split(seg)
        null = [best_split(rng.permutation(seg))[0] for _ in range(NPERM)]
        if (np.sum(np.array(null) >= s) + 1) / (NPERM + 1) < ALPHA:
            al.append((t, start + k))
            start = start + k
    return al


def band_alarms(x, rolling):
    al, inside = [], True
    for t in range(BASE, len(x)):
        b = x[t - BASE:t] if rolling else x[:BASE]
        sd = np.std(b, ddof=1)
        outside = sd > 0 and abs(x[t] - np.mean(b)) > 3 * sd
        if outside and inside:
            al.append((t, t))
        inside = not outside
    return al


DET = {"CP": cp_alarms, "FIXED": lambda x: band_alarms(x, False), "ROLL": lambda x: band_alarms(x, True)}
STREAMS = ["probe index", "hours since shot", "drain", "irrigation", "advice rate"]
clean, inj, after = [], [], []
for comp, G in F.groupby("comp"):
    Dy = daily(G)
    for sname in STREAMS:
        x = Dy[sname].dropna().values.astype(float)
        days = Dy[sname].dropna().index
        sd = np.std(np.diff(x), ddof=1) / np.sqrt(2)          # day-to-day noise, robust to slow trends
        base = {d: f(x) for d, f in DET.items()}
        for d, al in base.items():
            clean.append({"comp": comp, "stream": sname, "detector": d, "days": len(x), "alarms": len(al)})
        me = Dy["model error"].reindex(days).values
        for t, k in base["CP"]:
            a, b = me[k:k + 4], me[max(0, k - 4):k]
            if np.isfinite(a).sum() >= 2 and np.isfinite(b).sum() >= 2:
                after.append({"comp": comp, "stream": sname, "day": days[k], "error before": np.nanmean(b), "error after": np.nanmean(a)})
        for size in (1, 2, 3):
            for s in range(BASE + 2, len(x) - WIN + 1):
                z = x.copy()
                z[s:] += size * sd * rng.choice([-1, 1])
                for d, f in DET.items():
                    al = f(z[:s + WIN])
                    hit = [t for t, k in al if t >= s and (d != "CP" or abs(k - s) <= 2)]
                    inj.append({"comp": comp, "stream": sname, "detector": d, "size": size, "detected": bool(hit),
                                "delay": (min(hit) - s) if hit else np.nan, "alarm before step": sum(t < s for t, _ in al)})
C, I, A = pd.DataFrame(clean), pd.DataFrame(inj), pd.DataFrame(after)
C.to_csv(out / "d11_alarms_recorded.csv", index=False)
I.to_csv(out / "d11_injected_steps.csv", index=False)
A.to_csv(out / "d11_error_around_alarms.csv", index=False)
pd.set_option("display.width", 220)
print("Streams:", C.groupby(["comp", "stream"]).days.first().to_dict())
print("\n(1) Alarms on the streams as recorded, per 7 days (all streams of both compartments):")
g = C.groupby("detector")
print((g.alarms.sum() / g.days.sum() * 7).round(2).to_string())
print(C.pivot_table(index=["comp", "stream"], columns="detector", values="alarms").astype(int).to_string())
print("\n(2) Injected step: share detected within 5 days | mean delay in days (n per cell =", int(I.groupby(["detector", "size"]).size().iloc[0]), ")")
print(I.groupby(["size", "detector"]).agg(detected=("detected", "mean"), delay=("delay", "mean")).round(2).unstack().to_string())
print("\n    by stream, size 2 sd:")
print(I[I["size"] == 2].pivot_table(index="stream", columns="detector", values="detected").round(2).to_string())
print("\n(3) Learned-model error around CP alarms on the recorded streams (labels used for the record only):")
if len(A):
    print(A.round(3).to_string(index=False))
    d = (A["error after"] - A["error before"]).values
    print(f"mean change after - before: {d.mean():+.3f} over {len(A)} alarms (range {d.min():+.3f} to {d.max():+.3f})")
else:
    print("no alarm with enough days on both sides")
