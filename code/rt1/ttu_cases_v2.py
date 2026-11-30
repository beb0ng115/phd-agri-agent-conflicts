"""Pilot v2 cases for TTU round 1 (no ground truth).

Changes from v1 (ttu_cases.py):
- Neutral three-way question about water status and action (add extra / keep schedule /
  skip), instead of 'the timer is about to water, go ahead?'.
- Adds time since the last scheduled pulse and outside weather at the site
  (Open-Meteo archive at 10.79 N, 106.44 E): air temperature, radiation, rain.
- Two phrasings (A, B) with options in a different order.

Usage: python ttu_cases_v2.py <sensors_export.csv> <site_archive.json> <pilot_cases_v1.jsonl> <out_dir>
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from ttu_cases import SRC, TZ, VIEWS  # noqa: E402

CONTEXT = (
    "Plastic net-house in Long An, Mekong Delta, Vietnam, end of rainy season. Melon sown 24 Oct 2026, "
    "one plant per coir pot (18 x 18 cm). A timer gives a short drip pulse every hour from 07:00 to 17:00. "
    "Sensors: RS485 8-in-1 probes (moisture %, EC uS/cm, temperature C) and Xiaomi Flower Care probes "
    "(moisture %, EC uS/cm, temperature C); each probe is in a different pot; the two brands use different "
    "moisture scales. Readings can be biased or affected by heat.")
SYSTEM_A = (
    "You assess the water status of potted plants from sensor data and advise on the next scheduled "
    "watering pulse. Use only the data given. Reply with one JSON object and nothing else: "
    "{\"status\": \"short\" | \"adequate\" | \"too_wet\", \"decision\": \"add\" (give extra water) | \"keep\" "
    "(keep the schedule) | \"skip\" (skip the next pulse), \"p_dry\": probability (0-1) that the pots are "
    "short of water, \"suspect_sensors\": channel names you distrust (may be empty), \"evidence\": up to 3 "
    "short phrases naming the data you relied on}")
SYSTEM_B = (
    "From sensor readings only, judge whether potted plants are too wet, adequately watered or short of "
    "water, and what to do with the next scheduled pulse. Return only a JSON object: {\"status\": "
    "\"too_wet\" | \"adequate\" | \"short\", \"decision\": \"skip\" | \"keep\" | \"add\", \"p_dry\": probability "
    "from 0 to 1 that the pots are short of water, \"suspect_sensors\": list (can be empty), \"evidence\": at "
    "most 3 short phrases}")
Q = {"A": "What is the water status, and should the next pulse be given extra water, kept, or skipped? JSON only.",
     "B": "Should the next pulse be skipped, kept, or given extra water, and what is the water status? JSON only."}


def main(sensor_csv, archive_json, pilot_v1, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(sensor_csv, parse_dates=["time_utc"])
    df = df[df.source.isin(SRC)]
    df["t"] = df.time_utc.dt.tz_convert(TZ).dt.tz_localize(None)
    df["s"] = df.source.map(SRC)
    X = df.pivot_table(index="t", columns=["s", "metric"], values="value", aggfunc="mean").resample("5min").mean()
    W = pd.DataFrame(json.load(open(archive_json))["hourly"]); W["time"] = pd.to_datetime(W.time); W = W.set_index("time")
    pids = sorted({json.loads(l)["pid"] for l in open(pilot_v1)})
    cases = []
    for pid in pids:
        t = pd.Timestamp(f"{pid[:4]}-{pid[4:6]}-{pid[6:8]} {pid[8:]}:00")
        win = X.loc[t - pd.Timedelta("3h"): t - pd.Timedelta("5min")].resample("30min").mean().round(1)
        wx = W.loc[t - pd.Timedelta("3h"): t - pd.Timedelta("1h"), ["temperature_2m", "shortwave_radiation", "precipitation"]]
        wx.index = wx.index.strftime("%H:%M"); wx.columns = ["outside_air_C", "outside_radiation_W_m2", "rain_mm"]
        last_pulse = "1.0 h ago (07:00-17:00 hourly)" if t.hour > 7 else "about 14 h ago (last pulse 17:00 yesterday)"
        dap = (t.normalize() - pd.Timestamp("2026-10-24")).days
        for view, spec in VIEWS.items():
            cols, names = [], []
            for s, ms in spec:
                for m in ms:
                    if (s, m) in win:
                        cols.append((s, m)); names.append(f"{s}_{m}")
            tab = win[cols].copy(); tab.columns = names; tab.index = tab.index.strftime("%H:%M")
            for phr, system in [("A", SYSTEM_A), ("B", SYSTEM_B)]:
                user = (f"Context: {CONTEXT}\n\nTime: {t:%Y-%m-%d %H:%M} local ({dap} days after sowing). "
                        f"Last pulse: {last_pulse}.\n\nPot sensors, last 3 hours (30-min means):\n{tab.to_csv(sep=chr(9))}\n"
                        f"Outside weather at the site (model, hourly):\n{wx.round(1).to_csv(sep=chr(9))}\n{Q[phr]}")
                cases.append({"pid": pid, "fault": "real", "view": view, "ctx": phr, "system": system, "user": user})
    with open(out / "cases.jsonl", "w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    print(len(cases), "prompts")


if __name__ == "__main__":
    main(*sys.argv[1:5])
