"""Pilot D25 (no LLM): the acceptance checks of Pilot D24 that need no scale, on all five compartments with probes
(Trigger, Agrifusion, Ideas, Mugrow, Tomatonuts; the reference compartment has no probes).

Per probe, first 5 days with irrigation (season taken from 26 Sep 2024):
  span            median reading 30 min after a shot (from noon) minus median 5 min before the first shot of the day
  response rate   share of shot starts followed by a rise of more than 0.1 points within 30 min
  later windows   number of later 5-day windows in which the span is still >= 0.3
Stand-ins for the scale check of D24 (which no farm without a scale can run), first 5 days, hourly changes:
  with irrigation   rank correlation of the probe's hourly change with the irrigation minutes of that hour
  with the others   mean rank correlation of the probe's hourly change with that of the two other probes
For Trigger and Agrifusion the answer is known (D24: Trigger's probes follow the weighed pot, Agrifusion's do
not), so the stand-ins can be judged there.
Usage: python sensor_acceptance_all.py <timeseries_dir> <rt1_opt_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ts, root = sys.argv[1], Path(sys.argv[2])
out = root / "sensor_acceptance"
out.mkdir(exist_ok=True)
P, FLOOR = ["p1", "p2", "p3"], 0.3
COLS = {"compartment/water_supply/water_flow_duration": "irr", "compartment/substrate/relative_permittivity": "p1",
        "compartment/substrate/relative_permittivity.1": "p2", "compartment/substrate/relative_permittivity.2": "p3"}


def span_of(o):
    sh = o[o.dflow > 0]
    first = sh.groupby(sh.index.date).head(1).index
    dry = o.loc[o.index.isin([t - pd.Timedelta("5min") for t in first]), P].median()
    wet = o.loc[o.index.isin(sh.index + pd.Timedelta("30min")) & (o.index.hour >= 12), P].median()
    return wet - dry


rows = []
for comp in ("trigger", "agrifusion", "ideas", "mugrow", "tomatonuts"):
    d = pd.read_csv(f"{ts}/{comp}.csv", usecols=["time"] + list(COLS)).rename(columns=COLS)
    d["time"] = pd.to_datetime(d.time, utc=True).dt.tz_convert("Europe/Amsterdam")
    d = d.set_index("time").loc["2024-09-26":]
    d["dflow"] = d.irr.diff().clip(lower=0)
    days = [x for x in sorted(set(d.index.date)) if (d.loc[str(x)].dflow > 0).any() and d.loc[str(x), P].notna().any().all()]
    o = d.loc[str(days[0]):str(days[4])]
    sp = span_of(o)
    start = o.index[(o.dflow > 0) & (o.dflow.shift(1).fillna(0) == 0)]
    later = [span_of(d.loc[str(days[i - 5]):str(days[i - 1])]) for i in range(10, len(days), 5)]
    hr = pd.concat([o[P].resample("1h").mean().diff(), o.dflow.resample("1h").sum().rename("irr")], axis=1).dropna()
    cc = hr[P].corr(method="spearman")
    for p in P:
        a = o[p].reindex(start + pd.Timedelta("30min")).values - o[p].reindex(start - pd.Timedelta("5min")).values
        a = a[np.isfinite(a)]
        rows.append({"compartment": comp, "probe": p, "first day": str(days[0]), "shots": len(start), "span": round(float(sp[p]), 2),
                     "response rate": round(float((a > 0.1).mean()), 2) if len(a) else np.nan, "accepted (span >= 0.3)": bool(sp[p] >= FLOOR),
                     "later windows with span >= 0.3": f"{sum(float(x[p]) >= FLOOR for x in later)} of {len(later)}",
                     "hourly change vs irrigation minutes": round(float(hr[p].corr(hr.irr, method="spearman")), 2),
                     "hourly change vs the two other probes": round(float(cc.loc[p, [q for q in P if q != p]].mean()), 2)})
T = pd.DataFrame(rows)
T.to_csv(out / "d25_sensor_acceptance_all.csv", index=False)
pd.set_option("display.width", 240)
print(T.to_string(index=False))
print(f"\nprobes accepted by the span check: {int(T['accepted (span >= 0.3)'].sum())} of {len(T)}; "
      f"compartments with all three accepted: {int((T.groupby('compartment')['accepted (span >= 0.3)'].sum() == 3).sum())} of {T.compartment.nunique()}")
