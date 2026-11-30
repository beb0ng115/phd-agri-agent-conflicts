"""Audit of the scale label on Trigger after reading the AGC paper (Maree et al., Sensors 2025, 25, 4321).
The paper says: the scale is a team-installed sensor; team Trigger based its irrigation on that scale; the number
of pots on the scale was meant to change with spacing; at one point the algorithm stopped irrigating completely.
Checks, on the 5-minute series and on the reference table of the explorer (code/rt1/explorer/data.json):
  A  pots on the scale: weight gained per shot (one dripper gives about 20 mL per pot) and jumps in the series
  B  the stop of irrigation: days with very few shots, and how many scored hours and "short" labels fall on them
  C  the loop between label and irrigation: is a shot more likely in the hour after a "short" hour?
  D  sensitivity: the reference table without the days of B
Usage: python label_audit.py <timeseries_dir> <rt1_opt_dir>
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

from agc_cases import load  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "label_audit"
out.mkdir(exist_ok=True)
d = load(f"{ts}/trigger.csv", f"{ts}/weather.csv").loc["2024-09-26":"2024-11-20"]
H = json.load(open(Path(__file__).parent / "explorer" / "data.json"))["hours"]
T = pd.DataFrame([{"pid": h["pid"], "day": pd.to_datetime(h["day"], format="%d/%m/%Y").date(), "hour": h["hour"], "short": h["short"], "deficit": h["deficit_g"],
                   **{k: v["water"] for k, v in h["deciders"].items()}} for h in H])
start = d.index[(d.dflow > 0) & (d.dflow.shift(1).fillna(0) == 0)]

# A: pots on the scale
gain = pd.Series(d.mass.reindex(start + pd.Timedelta("10min")).values - d.mass.reindex(start - pd.Timedelta("5min")).values, index=start).dropna()
first = gain.groupby(gain.index.date).head(1)                       # first shot of the day: pot not yet saturated
dm = d.mass.diff().abs()
night = d.mass[(d.index.hour >= 0) & (d.index.hour < 5)].groupby(d[(d.index.hour >= 0) & (d.index.hour < 5)].index.date).median()
print("A  pots on the scale")
print(f"   weight on the scale: {d.mass.min():.0f}-{d.mass.max():.0f} g over the season; night level changes by at most {night.diff().abs().max():.0f} g from one day to the next (median {night.diff().abs().median():.0f} g)")
print(f"   largest change within 5 minutes: {dm.max():.0f} g; changes above 40 g: {int((dm > 40).sum())}")
print(f"   gain in the 10 min after the FIRST shot of a day: median {first.median():.1f} g (quartiles {first.quantile(.25):.1f}-{first.quantile(.75):.1f}); one dripper gives about 20 mL")

# B: days with almost no irrigation
shots = pd.Series(1, index=start).groupby(start.date).sum().reindex(sorted(set(d.index.date)), fill_value=0)
T["shots_day"] = T.day.map(shots)
low = T.shots_day <= 2
print("\nB  days with at most 2 shots")
print(f"   in the season: {int((shots <= 2).sum())} of {len(shots)} days; among the {T.day.nunique()} scored development days: {T[low].day.nunique()} days, {int(low.sum())} of {len(T)} hours")
print(f"   share short on those hours {T[low].short.mean():.3f} vs {T[~low].short.mean():.3f} on the other days; they hold {T[low].short.sum() / T.short.sum():.3f} of all 'short' labels")
dd = T.groupby("day").agg(short=("short", "mean"), shots=("shots_day", "first"))
print(f"   across development days: correlation of shots per day with share of hours short {np.corrcoef(dd.shots, dd.short)[0, 1]:+.2f}")

# C: loop between label and irrigation
nxt = []
for r in T.itertuples():
    t0 = pd.Timestamp(r.day).tz_localize(d.index.tz) + pd.Timedelta(hours=r.hour)
    nxt.append(bool(((start > t0) & (start <= t0 + pd.Timedelta("60min"))).any()))
T["shot_next_hour"] = nxt
a, b = T[T.short].shot_next_hour.mean(), T[~T.short].shot_next_hour.mean()
print("\nC  is a shot more likely in the hour after a 'short' hour?")
print(f"   shot within 60 min: after a short hour {a:.3f} (n={int(T.short.sum())}), after an adequate hour {b:.3f} (n={int((~T.short).sum())})")
for lab, g in (("morning 07-10h", T[T.hour <= 10]), ("midday 11-14h", T[(T.hour >= 11) & (T.hour <= 14)]), ("afternoon 15-17h", T[T.hour >= 15])):
    print(f"   {lab}: short {g.short.mean():.2f}; shot next hour after short {g[g.short].shot_next_hour.mean():.2f} / after adequate {g[~g.short].shot_next_hour.mean():.2f}")

# D: reference table with and without the low-irrigation days
NAMES = {"null_hour": "null: hour of day", "rule_half": "rule: index < 0.5", "agent_no_scale": "agent, nothing from the scale", "model": "learned model",
         "knn4": "k-NN vote (k=4)", "agent_sys": "SYS agent"}
rows = []
for k, nm in NAMES.items():
    e = (T[k] != T.short).astype(float)
    rows.append({"decider": nm, "all hours": round(e.mean(), 3), "without days of <= 2 shots": round(e[~low].mean(), 3), "only those days": round(e[low].mean(), 3) if low.any() else np.nan})
R = pd.DataFrame(rows)
R.to_csv(out / "label_audit_reference.csv", index=False)
T.to_csv(out / "label_audit_hours.csv", index=False)
print(f"\nD  error on development hours (n = {len(T)}; without low-irrigation days n = {int((~low).sum())}; only those days n = {int(low.sum())})")
print(R.to_string(index=False))

# paired day-block bootstrap of the differences to the hour-of-day null, with and without the low-irrigation days
rng = np.random.default_rng(0)
print("\n   difference to the hour-of-day null [95% day-block bootstrap]: all hours | without days of <= 2 shots")
for k in ("rule_half", "agent_no_scale", "model", "knn4", "agent_sys"):
    parts = []
    for G in (T, T[~low]):
        diff = ((G[k] != G.short).astype(float) - (G.null_hour != G.short).astype(float)).values
        cl = G.day.astype(str).values
        u = np.unique(cl)
        b = [np.concatenate([diff[cl == x] for x in rng.choice(u, len(u))]).mean() for _ in range(3000)]
        parts.append(f"{diff.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]")
    print(f"   {NAMES[k]:32s} {parts[0]} | {parts[1]}")
print("   low-irrigation development days:", ", ".join(str(x) for x in sorted(T[low].day.unique())))
