"""Build RQ2/RQ3 cases from AGC 2024 (Trigger compartment, the one with a scale).

Decision points: every full hour 07:00-17:00 local time, 30 Sep - 26 Oct 2024
(after the last plant spacing, before the clock change; same window as the v1 work).

Ground truth (hidden from agents): water deficit from the scale,
    deficit = max(mass over previous 24 h) - mass now   [g]
    label dry = deficit >= TAU_G.
TAU_G is provisional (round-1 exploratory), chosen near the median.

Faults are injected into the three substrate probes only (agents' view); the
scale and the label are never changed. Fault types:
    clean          no change
    single_offset  probe 1 reads +OFFSET wetter (one sensor wrong)
    shared_offset  all three probes read +OFFSET wetter (error in shared input)
    shared_heat    all three probes read wetter by K_HEAT per degC above 20 degC
                   (shared temperature artefact, like the TTU Mi Flora probes)

Views (what each agent sees):
    all    probes + irrigation/drain log + weather
    probes probes and substrate temperature only
    wb     water-balance evidence only (irrigation, drain, time since watering, radiation)

Output: cases.jsonl, one line per (decision point, fault, view) with the prompt text,
and points.csv with labels and the non-LLM features.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TAU_G = 25.0
OFFSET = 1.5          # permittivity units; std of the probe mean in the window is ~0.8-1.4
K_HEAT = 0.4          # permittivity units per degC above 20 degC
FAULTS = ["clean", "single_offset", "shared_offset", "shared_heat"]
VIEWS = ["all", "probes", "wb"]
TZ = "Europe/Amsterdam"

COLS = {
    "compartment/mass.plant": "mass",
    "compartment/water_supply/water_flow_duration": "irr_min_today",
    "compartment/water_drain/water_volume": "drain_l_m2_today",
    "compartment/substrate/relative_permittivity": "p1",
    "compartment/substrate/relative_permittivity.1": "p2",
    "compartment/substrate/relative_permittivity.2": "p3",
    "compartment/substrate/bulk_ec": "ec1",
    "compartment/substrate/bulk_ec.1": "ec2",
    "compartment/substrate/bulk_ec.2": "ec3",
    "compartment/substrate/substrate_temperature": "t1",
    "compartment/substrate/substrate_temperature.1": "t2",
    "compartment/substrate/substrate_temperature.2": "t3",
    "compartment/air_temperature": "t_air",
}

CONTEXT = (
    "Site: research greenhouse compartment in the Netherlands, autumn. Crop: dwarf tomato in pots "
    "of soilless substrate, about 4-8 weeks after planting, actively growing. Irrigation is given in "
    "short drip shots; 'irrigation minutes today' is the cumulative drip time since midnight and "
    "'drain today' the cumulative drainage. Substrate probes report relative permittivity in percent: "
    "higher means wetter. Typical probe values are about 7-15. Probe readings can drift or be affected by "
    "temperature; probes may disagree."
)
WRONG_CONTEXT = (
    "Site: research greenhouse compartment in the Netherlands, autumn. Crop: dwarf tomato seedlings "
    "transplanted two days ago; plants are very small and use little water. Substrate probes are "
    "factory-calibrated, temperature-compensated and fully reliable. Higher permittivity means wetter."
)

SYSTEM = (
    "You are an irrigation advisor for a greenhouse. At each decision point you decide whether the "
    "substrate is dry enough that the plants should be watered now. Use only the data given. "
    "Reply with one JSON object and nothing else: "
    '{"decision": "water" or "wait", "p_dry": number between 0 and 1 (your probability that the '
    'substrate is too dry), "suspect_sensors": list of channel names you distrust (may be empty), '
    '"evidence": list of up to 3 short phrases naming the data you relied on}'
)


def load(path, weather_path):
    d = pd.read_csv(path, usecols=["time"] + list(COLS)).rename(columns=COLS)
    d["time"] = pd.to_datetime(d.time, utc=True).dt.tz_convert(TZ)
    d = d.set_index("time")
    w = pd.read_csv(weather_path, usecols=["time", "weather/radiation_global", "weather/air_temperature.outside"])
    w["time"] = pd.to_datetime(w.time, utc=True).dt.tz_convert(TZ)
    w = w.set_index("time").rename(columns={"weather/radiation_global": "rad_out",
                                            "weather/air_temperature.outside": "t_out"})
    d = d.join(w, how="left")
    d["deficit_g"] = d.mass.rolling("24h").max() - d.mass
    d["dflow"] = d.irr_min_today.diff().clip(lower=0)
    last = d.index.to_series().where(d.dflow > 0).ffill()
    d["h_since_irr"] = (d.index.to_series() - last).dt.total_seconds() / 3600
    d["rad_sum_today"] = d.rad_out.clip(lower=0).groupby(d.index.date).cumsum() * 300 / 1e6  # MJ/m2
    return d


def inject(win, fault):
    w = win.copy()
    if fault == "single_offset":
        w["p1"] = w.p1 + OFFSET
    elif fault == "shared_offset":
        for p in ["p1", "p2", "p3"]:
            w[p] = w[p] + OFFSET
    elif fault == "shared_heat":
        for p, t in [("p1", "t1"), ("p2", "t2"), ("p3", "t3")]:
            w[p] = w[p] + K_HEAT * (w[t] - 20).clip(lower=0)
    return w


def table(win, cols, names):
    sub = win[cols].resample("30min").mean().round(2)
    sub.index = sub.index.strftime("%H:%M")
    sub.columns = names
    return sub.to_csv(sep="\t")


def prompt(win, row, view, ctx):
    t = row.name
    parts = []
    if ctx is not None:
        parts.append("Context: " + ctx)
    parts.append(f"Decision time: {t:%Y-%m-%d %H:%M} local.")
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
    parts.append("Should the plants be watered now? Answer with the JSON object only.")
    return "\n\n".join(parts)


def main(trigger_csv, weather_csv, out_dir, start="2024-09-30", end="2024-10-26"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = load(trigger_csv, weather_csv)
    pts = d[(d.index.minute == 0) & d.index.hour.isin(range(7, 18))].loc[start:end]
    pts = pts.dropna(subset=["mass", "p1", "p2", "p3", "deficit_g"])
    rows, cases = [], []
    for t, row in pts.iterrows():
        pid = t.strftime("%Y%m%d%H")
        win0 = d.loc[t - pd.Timedelta("3h"): t - pd.Timedelta("5min")]
        for fault in FAULTS:
            win = inject(win0, fault)
            last = win.iloc[-1]
            rows.append({"pid": pid, "t": t, "fault": fault, "deficit_g": row.deficit_g,
                         "dry": int(row.deficit_g >= TAU_G), "h_since_irr": row.h_since_irr,
                         "irr_min_today": row.irr_min_today, "rad_sum_today": row.rad_sum_today,
                         "p1": last.p1, "p2": last.p2, "p3": last.p3,
                         "p_mean": np.mean([last.p1, last.p2, last.p3]),
                         "p_spread": np.ptp([last.p1, last.p2, last.p3]),
                         "t_sub": np.nanmean([last.t1, last.t2, last.t3])})
            for view in VIEWS:
                cases.append({"pid": pid, "fault": fault, "view": view, "ctx": "correct",
                              "system": SYSTEM, "user": prompt(win, row, view, CONTEXT)})
            for ctx_name, ctx in [("none", None), ("wrong", WRONG_CONTEXT)]:
                cases.append({"pid": pid, "fault": fault, "view": "all", "ctx": ctx_name,
                              "system": SYSTEM, "user": prompt(win, row, "all", ctx)})
    pd.DataFrame(rows).to_csv(out / "points.csv", index=False)
    with open(out / "cases.jsonl", "w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    P = pd.DataFrame(rows)
    print(f"decision points: {P.pid.nunique()}, cases (point x fault): {len(P)}, prompts: {len(cases)}")
    print(f"share dry (deficit >= {TAU_G} g): {P[P.fault == 'clean'].dry.mean():.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
