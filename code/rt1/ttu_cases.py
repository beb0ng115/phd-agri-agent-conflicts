"""Build TTU round-1 propagation cases (no ground truth).

Same 198 decision points as rq1_catalogue.py (07:00-17:00, 7-24 Nov 2026).
The same agent sees different subsets of the data:
    rs      RS485 8-in-1 probes: moisture, EC, temperature
    rs_npk  as rs, plus N, P, K and salinity (derived from EC: pseudo-independent channels)
    mf      Mi Flora probes: moisture, EC, temperature
    both    RS485 + Mi Flora + indoor air
Questions answered later (analysis): does advice differ between rs and mf more at
decision points with data disagreement (RQ1 -> RQ2 propagation)? Does adding the
derived channels raise confidence or change advice although they add no information?

Usage: python ttu_cases.py <sensors_export.csv> <rq1_decision_points.csv> <out_dir>
"""
import json
import sys
from pathlib import Path

import pandas as pd

TZ = "Asia/Bangkok"
SRC = {"soil:soilsensor-347efc": "RS_A", "soil:soilsensor-32ae28": "RS_B",
       "plant:5c857e14214c": "MF_1", "plant:5c857e14272a": "MF_2", "plant:5c857e142738": "MF_3",
       "mijia": "AIR"}

CONTEXT = (
    "Site: plastic net-house in Long An, Mekong Delta, Vietnam, end of rainy season. Crop: melon, "
    "sown 24 Oct 2026, one plant per coir pot (18 x 18 cm). The pots are watered by a timer every hour "
    "from 07:00 to 17:00 (11 short drip pulses per day). Sensors: RS485 8-in-1 probes (moisture %, EC "
    "uS/cm, temperature) and Xiaomi Flower Care probes (moisture %, EC uS/cm, temperature); each probe "
    "is in a different pot. Readings can be affected by heat and may disagree."
)
SYSTEM = (
    "You are an irrigation advisor for a small net-house. At each decision point the timer is about to "
    "give the scheduled watering pulse. Decide whether the pulse should go ahead or be skipped. Use only "
    "the data given. Reply with one JSON object and nothing else: "
    '{"decision": "water" (go ahead) or "wait" (skip), "p_dry": number between 0 and 1 (your probability '
    'that the substrate is too dry), "suspect_sensors": list of channel names you distrust (may be empty), '
    '"evidence": list of up to 3 short phrases naming the data you relied on}'
)
VIEWS = {
    "rs": [("RS_A", ["moisture", "ec", "temp"]), ("RS_B", ["moisture", "ec", "temp"])],
    "rs_npk": [("RS_A", ["moisture", "ec", "temp", "nitrogen", "phosphorus", "potassium", "salinity"]),
               ("RS_B", ["moisture", "ec", "temp", "nitrogen", "phosphorus", "potassium", "salinity"])],
    "mf": [("MF_1", ["moisture", "ec", "temp"]), ("MF_2", ["moisture", "ec", "temp"]),
           ("MF_3", ["moisture", "ec", "temp"])],
    "both": [("RS_A", ["moisture", "ec", "temp"]), ("RS_B", ["moisture", "ec", "temp"]),
             ("MF_1", ["moisture", "ec", "temp"]), ("MF_2", ["moisture", "ec", "temp"]),
             ("MF_3", ["moisture", "ec", "temp"]), ("AIR", ["temp", "humi"])],
}


def main(sensor_csv, points_csv, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(sensor_csv, parse_dates=["time_utc"])
    df = df[df.source.isin(SRC)]
    df["t"] = df.time_utc.dt.tz_convert(TZ).dt.tz_localize(None)
    df["s"] = df.source.map(SRC)
    X = df.pivot_table(index="t", columns=["s", "metric"], values="value", aggfunc="mean").resample("5min").mean()
    pts = pd.read_csv(points_csv, parse_dates=["t"])
    cases = []
    for t in pts.t:
        win = X.loc[t - pd.Timedelta("3h"): t - pd.Timedelta("5min")].resample("30min").mean().round(1)
        for view, spec in VIEWS.items():
            cols, names = [], []
            for s, ms in spec:
                for m in ms:
                    if (s, m) in win:
                        cols.append((s, m)); names.append(f"{s}_{m}")
            tab = win[cols].copy(); tab.columns = names; tab.index = tab.index.strftime("%H:%M")
            dap = (t.normalize() - pd.Timestamp("2026-10-24")).days
            user = (f"Context: {CONTEXT}\n\nDecision time: {t:%Y-%m-%d %H:%M} local ({dap} days after sowing).\n\n"
                    f"Sensor data, last 3 hours (30-min means):\n{tab.to_csv(sep=chr(9))}\n"
                    "Should this scheduled watering pulse go ahead? Answer with the JSON object only.")
            cases.append({"pid": t.strftime("%Y%m%d%H"), "fault": "real", "view": view, "ctx": "correct",
                          "system": SYSTEM, "user": user})
    with open(out / "cases.jsonl", "w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    print(len(cases), "prompts")


if __name__ == "__main__":
    main(*sys.argv[1:4])
