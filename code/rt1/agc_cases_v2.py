"""Pilot v2 cases for AGC 2024 (fixes after pilot v1).

Changes from v1 (agc_cases.py):
- Neutral question with two symmetric options and an explicit, shared definition of
  'short of water' (no 'wait' default).
- Reference values for each probe taken from OTHER days (leave-one-day-out), so the
  agent has the same kind of information the logistic rules learn from data:
  median reading just after watering ('wet reference') and just before the first
  shot of the day ('dry reference').
- Two phrasings (A, B) with options in opposite order, to test prompt robustness.
- Single-probe fault on the probe that already reads highest (probe 3), pushing it
  further away from the others instead of masking an existing offset.
- Context ablation: 'none' (no context, no references) kept for single Haiku.

Usage: python agc_cases_v2.py <trigger.csv> <weather.csv> <pilot_pids.csv> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from agc_cases import K_HEAT, OFFSET, load, table  # noqa: E402

FAULTS = ["clean", "single_offset", "shared_offset", "shared_heat"]
DEF = ("Definition used here: the pot is SHORT OF WATER when it has lost clearly more water than usual "
       "since it was last fully wetted (roughly the driest third of situations in this greenhouse); "
       "otherwise it is ADEQUATELY SUPPLIED.")
CONTEXT = (
    "Research greenhouse compartment in the Netherlands, autumn. Dwarf tomato in pots of soilless "
    "substrate, actively growing. Irrigation is given in short drip shots during the day; "
    "'irrigation_min_today' is cumulative drip time since midnight, 'drain_l_per_m2_today' cumulative "
    "drainage. Substrate probes report relative permittivity (%): higher means wetter. Probes are "
    "in different pots and can be biased, drift, or react to temperature.")
SYSTEM_A = (
    "You assess the water status of greenhouse pots from sensor data. Use only the data given. "
    "Reply with one JSON object and nothing else: {\"decision\": \"water_now\" or \"no_water_now\", "
    "\"p_dry\": probability (0-1) that the pot is short of water, \"suspect_sensors\": list of channel "
    "names you distrust (may be empty), \"evidence\": up to 3 short phrases naming the data you relied on}")
SYSTEM_B = (
    "You are checking, from sensor readings only, whether a greenhouse pot is adequately supplied with "
    "water or short of water. Return only a JSON object: {\"decision\": \"no_water_now\" or \"water_now\", "
    "\"p_dry\": your probability from 0 to 1 that the pot is short of water, \"suspect_sensors\": channels you do "
    "not trust (list, can be empty), \"evidence\": at most 3 short phrases on the data you used}")
Q_A = "Is the pot short of water (water_now) or adequately supplied (no_water_now)? JSON only."
Q_B = "Is the pot adequately supplied (no_water_now) or short of water (water_now)? JSON only."


def inject_v2(win, fault):
    w = win.copy()
    if fault == "single_offset":
        w["p3"] = w.p3 + OFFSET
    elif fault == "shared_offset":
        for p in ["p1", "p2", "p3"]:
            w[p] = w[p] + OFFSET
    elif fault == "shared_heat":
        for p, t in [("p1", "t1"), ("p2", "t2"), ("p3", "t3")]:
            w[p] = w[p] + K_HEAT * (w[t] - 20).clip(lower=0)
    return w


def references(d, day):
    """Per-probe wet/dry reference from all other days in the window."""
    o = d[d.index.date != day]
    first = o[o.dflow > 0].groupby(o[o.dflow > 0].index.date).head(1).index
    dry = o.loc[o.index.isin([t - pd.Timedelta("5min") for t in first]), ["p1", "p2", "p3"]].median()
    wet_t = o.index[(o.dflow > 0)] + pd.Timedelta("30min")
    wet = o.loc[o.index.isin(wet_t) & (o.index.hour >= 12), ["p1", "p2", "p3"]].median()
    return wet.round(2), dry.round(2)


def prompt(win, row, view, phr, refs):
    t = row.name
    parts = [] if phr == "none" else ["Context: " + CONTEXT, DEF]
    if view in ("all", "probes") and phr != "none":
        wet, dry = refs
        parts.append("Reference values from other days (median): " + "; ".join(
            f"probe{i} ~{wet[f'p{i}']} soon after a midday watering, ~{dry[f'p{i}']} just before the first shot of the morning"
            for i in (1, 2, 3)) + ".")
    parts.append(f"Time: {t:%Y-%m-%d %H:%M} local.")
    if view in ("all", "probes"):
        parts.append("Substrate probes, last 3 hours (30-min means):\n" + table(
            win, ["p1", "p2", "p3", "t1", "t2", "t3"],
            ["probe1_perm_%", "probe2_perm_%", "probe3_perm_%", "probe1_temp_C", "probe2_temp_C", "probe3_temp_C"]))
    if view in ("all", "wb"):
        parts.append("Irrigation and climate, last 3 hours (30-min means):\n" + table(
            win, ["irr_min_today", "drain_l_m2_today", "t_air", "rad_out"],
            ["irrigation_min_today", "drain_l_per_m2_today", "air_temp_C", "outside_radiation_W_m2"]))
        parts.append(f"Hours since last irrigation shot: {row.h_since_irr:.1f}. "
                     f"Outside radiation so far today: {row.rad_sum_today:.2f} MJ/m2.")
    parts.append(Q_B if phr == "B" else Q_A)
    return "\n\n".join(parts)


def main(trigger_csv, weather_csv, pids_csv, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    d = load(trigger_csv, weather_csv).loc["2024-09-30":"2024-10-26"]
    pids = set(pd.read_csv(pids_csv, dtype=str).iloc[:, 0])
    pts = d[(d.index.minute == 0) & d.index.hour.isin(range(7, 18))]
    pts = pts[pts.index.strftime("%Y%m%d%H").isin(pids)]
    rows, cases = [], []
    for t, row in pts.iterrows():
        pid = t.strftime("%Y%m%d%H")
        refs = references(d, t.date())
        win0 = d.loc[t - pd.Timedelta("3h"): t - pd.Timedelta("5min")]
        for fault in FAULTS:
            win = inject_v2(win0, fault)
            last = win.iloc[-1]
            rows.append({"pid": pid, "t": t, "fault": fault, "deficit_g": row.deficit_g,
                         "dry": int(row.deficit_g >= 25.0), "h_since_irr": row.h_since_irr,
                         "irr_min_today": row.irr_min_today, "rad_sum_today": row.rad_sum_today,
                         "p1": last.p1, "p2": last.p2, "p3": last.p3,
                         "p_mean": np.mean([last.p1, last.p2, last.p3]),
                         "p_spread": np.ptp([last.p1, last.p2, last.p3])})
            for phr, system in [("A", SYSTEM_A), ("B", SYSTEM_B)]:
                for view in ["all", "probes", "wb"]:
                    cases.append({"pid": pid, "fault": fault, "view": view, "ctx": phr,
                                  "system": system, "user": prompt(win, row, view, phr, refs)})
            cases.append({"pid": pid, "fault": fault, "view": "all", "ctx": "none",
                          "system": SYSTEM_A, "user": prompt(win, row, "all", "none", refs)})
    pd.DataFrame(rows).to_csv(out / "points.csv", index=False)
    with open(out / "cases.jsonl", "w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    print(len(rows), "point x fault;", len(cases), "prompts")


if __name__ == "__main__":
    main(*sys.argv[1:5])
