"""Check of the irrigation channel against the AGC paper (Maree et al., Sensors 2025, Table 2).
The paper gives the daily total irrigation per pot (mL) for each team; one shot is 1 minute = 20 mL per pot.
The dataset channel 'compartment/water_supply/water_flow_duration' is the cumulative minutes of irrigation per day.
If one minute of the channel were one shot on every pot, mean daily minutes x 20 mL should equal the paper's value.
Also: the shot interval set by the teams, if the channel exists.
Usage: python irrigation_channel_check.py <timeseries_dir> <rt1_opt_dir>
"""
import sys
from pathlib import Path

import pandas as pd

ts, root = sys.argv[1], Path(sys.argv[2])
out = root / "label_audit"
out.mkdir(exist_ok=True)
PAPER = {"agrifusion": 36.5, "ideas": 65.8, "mugrow": 50.2, "reference": 55.2, "tomatonuts": 73.6, "trigger": 92.7}
COL = "compartment/water_supply/water_flow_duration"
rows = []
for comp, ml in PAPER.items():
    d = pd.read_csv(f"{ts}/{comp}.csv")
    d["time"] = pd.to_datetime(d.time, utc=True).dt.tz_convert("Europe/Amsterdam")
    d = d.set_index("time")
    day = d[COL].groupby(d.index.date).max().dropna()
    steps = d[COL].diff()
    pos = steps[steps > 0]
    r = {"compartment": comp, "days": len(day), "first day": str(day.index[0]), "last day": str(day.index[-1]), "mean daily minutes": round(day.mean(), 2),
         "x 20 mL": round(day.mean() * 20, 1), "paper mL per pot per day": ml, "ratio channel / paper": round(day.mean() * 20 / ml, 2),
         "median step of the counter (min)": round(float(pos.median()), 2), "rows with a step per day": round(len(pos) / len(day), 1)}
    extra = [c for c in d.columns if "interval" in c.lower() and "water" in c.lower()]
    for c in extra:
        v = d[c].dropna()
        r[c.split("/")[-1] + " (median, min-max)"] = f"{v.median():.0f}, {v.min():.0f}-{v.max():.0f}" if len(v) else ""
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(out / "irrigation_channel_check.csv", index=False)
pd.set_option("display.width", 250)
print(T.T.to_string(header=False))

# Trigger: when does the daily counter reset, and does every counted shot reach the weighed pots?
import numpy as np  # noqa: E402

d = pd.read_csv(f"{ts}/trigger.csv")
d["time"] = pd.to_datetime(d.time, utc=True).dt.tz_convert("Europe/Amsterdam")
d = d.set_index("time").loc["2024-09-26":"2024-11-20"]
c, m = d[COL], d["compartment/mass.plant"]
drops = c.diff()[c.diff() < 0]
print("\nTrigger: hour of day at which the counter falls back (reset):", drops.index.hour.value_counts().sort_index().to_dict())
st = c.index[(c.diff() > 0)]
gain = pd.Series(m.reindex(st + pd.Timedelta("10min")).values - m.reindex(st - pd.Timedelta("5min")).values, index=st).dropna()
bins = [-200, -5, 2, 8, 14, 30, 200]
print("gain of the scale in the 10 min after each counted shot (g), share of shots per bin:")
print((pd.cut(gain, bins).value_counts(normalize=True).sort_index().round(3)).to_string())
print(f"shots counted: {len(gain)}; median gain {gain.median():.1f} g; share with a gain of at least 8 g: {(gain >= 8).mean():.3f}")
hr = gain.groupby(gain.index.hour).agg(["count", "median"]).round(1)
print("by hour of day (count, median gain):", {int(k): (int(v["count"]), float(v["median"])) for k, v in hr.iterrows()})
