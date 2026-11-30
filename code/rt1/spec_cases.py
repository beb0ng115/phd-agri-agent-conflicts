"""Spec-driven pilot (RT1 / RQ2): build prompts for conditions S0, S1, S2 on the 24 AGC pilot points.

S0  baseline: context, definition, local reference values (+-3 days), data, question; simple JSON.
S1  S0 + the spec content written as prose guidance (same information as the spec); simple JSON.
S2  structured spec (the YAML) + data; structured JSON with one assessment per evidence path.
S3, S4 are produced later by spec_check.py from the S2 answers (checks, escalation, one revision).

Also writes facts.csv with what the checker needs per case: the water-balance (W) path computed
from the spec rule, and whether a probe temperature artefact is visible in the window.

Usage: python spec_cases.py <trigger.csv> <weather.csv> <pilot_pids.csv> <spec.yaml> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from agc_cases import load, table  # noqa: E402
from agc_cases_v2 import CONTEXT, DEF, inject_v2  # noqa: E402

FAULTS = ["clean", "shared_heat"]
W_HOURS = 14.0   # learned on the 10 non-pilot days (balanced accuracy 0.82 there)

SYS_SIMPLE = (
    "You assess the water status of greenhouse pots from sensor data. Use only the data given. Reply with one JSON "
    "object and nothing else: {\"decision\": \"water_now\" or \"no_water_now\", \"p_dry\": probability (0-1) that the "
    "pot is short of water, \"suspect_sensors\": list of channel names you distrust, \"evidence\": up to 3 short phrases}")
SYS_SPEC = (
    "You assess the water status of greenhouse pots by following the SPEC below exactly. Use only the data given. "
    "Reply with one JSON object and nothing else, with exactly the fields in spec.output.fields.\n\nSPEC:\n")
PROSE = (
    "Guidance. Treat the three probes as ONE source of evidence (they share temperature and can share the same error); "
    "treat the irrigation log and weather as a SECOND, independent source. Water-balance source: it indicates DRY when "
    "the hours since the last irrigation shot are 14.0 or more, otherwise ADEQUATE. Probes: compare each probe with its "
    "own reference values. If the probes rise while no irrigation was given and the substrate temperature rose, the rise "
    "may be a temperature artefact, not wetting. If both sources say dry, water; if both say adequate, do not water. If "
    "they disagree, be cautious and say which source you distrust.")


def local_refs(d, day):
    lo, hi = pd.Timestamp(day) - pd.Timedelta(days=3), pd.Timestamp(day) + pd.Timedelta(days=4)
    o = d[(d.index.tz_localize(None) >= lo) & (d.index.tz_localize(None) < hi) & (d.index.date != day)]
    first = o[o.dflow > 0].groupby(o[o.dflow > 0].index.date).head(1).index
    dry = o.loc[o.index.isin([t - pd.Timedelta("5min") for t in first]), ["p1", "p2", "p3"]].median()
    wet_t = o.index[(o.dflow > 0)] + pd.Timedelta("30min")
    wet = o.loc[o.index.isin(wet_t) & (o.index.hour >= 12), ["p1", "p2", "p3"]].median()
    return wet.round(2), dry.round(2)


def data_block(win, row, refs):
    wet, dry = refs
    parts = ["Reference values from nearby days (median): " + "; ".join(
        f"probe{i} ~{wet[f'p{i}']} soon after a midday watering, ~{dry[f'p{i}']} just before the first shot of the morning"
        for i in (1, 2, 3)) + ".",
             f"Time: {row.name:%Y-%m-%d %H:%M} local.",
             "Substrate probes, last 3 hours (30-min means):\n" + table(
                 win, ["p1", "p2", "p3", "t1", "t2", "t3"],
                 ["probe1_perm_%", "probe2_perm_%", "probe3_perm_%", "probe1_temp_C", "probe2_temp_C", "probe3_temp_C"]),
             "Irrigation and climate, last 3 hours (30-min means):\n" + table(
                 win, ["irr_min_today", "drain_l_m2_today", "t_air", "rad_out"],
                 ["irrigation_min_today", "drain_l_per_m2_today", "air_temp_C", "outside_radiation_W_m2"]),
             f"Hours since last irrigation shot: {row.h_since_irr:.1f}. Outside radiation so far today: {row.rad_sum_today:.2f} MJ/m2."]
    return "\n\n".join(parts)


def artefact(win):
    pm = win[["p1", "p2", "p3"]].mean(axis=1)
    tm = win[["t1", "t2", "t3"]].mean(axis=1)
    no_irr = (win.irr_min_today.max() - win.irr_min_today.min()) < 0.01
    return bool(no_irr and (pm.iloc[-1] - pm.iloc[0]) > 0.3 and (tm.iloc[-1] - tm.iloc[0]) > 0.5)


def main(trigger_csv, weather_csv, pids_csv, spec_yaml, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    spec = Path(spec_yaml).read_text()
    d = load(trigger_csv, weather_csv).loc["2024-09-24":"2024-10-30"]
    pids = set(pd.read_csv(pids_csv, dtype=str).iloc[:, 0])
    pts = d[(d.index.minute == 0) & d.index.hour.isin(range(7, 18))]
    pts = pts[pts.index.strftime("%Y%m%d%H").isin(pids)]
    cases, facts = [], []
    for t, row in pts.iterrows():
        pid = t.strftime("%Y%m%d%H")
        refs = local_refs(d, t.date())
        win0 = d.loc[t - pd.Timedelta("3h"): t - pd.Timedelta("5min")]
        for fault in FAULTS:
            win = inject_v2(win0, fault)
            block = data_block(win, row, refs)
            q = "Is the pot short of water (water_now) or adequately supplied (no_water_now)? JSON only."
            cases.append({"pid": pid, "fault": fault, "view": "all", "ctx": "S0", "system": SYS_SIMPLE,
                          "user": f"Context: {CONTEXT}\n\n{DEF}\n\n{block}\n\n{q}"})
            cases.append({"pid": pid, "fault": fault, "view": "all", "ctx": "S1", "system": SYS_SIMPLE,
                          "user": f"Context: {CONTEXT}\n\n{DEF}\n\n{PROSE}\n\n{block}\n\n{q}"})
            cases.append({"pid": pid, "fault": fault, "view": "all", "ctx": "S2", "system": SYS_SPEC + spec,
                          "user": f"Context: {CONTEXT}\n\n{block}\n\nApply the SPEC and return the JSON with all spec.output.fields."})
            facts.append({"pid": pid, "fault": fault, "dry": int(row.deficit_g >= 25.0), "deficit_g": row.deficit_g,
                          "W_rule": "dry" if row.h_since_irr >= W_HOURS else "adequate",
                          "artefact": artefact(win), "user_S2": cases[-1]["user"]})
    with open(out / "cases.jsonl", "w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    F = pd.DataFrame(facts)
    F.drop(columns="user_S2").to_csv(out / "facts.csv", index=False)
    print(len(cases), "prompts;", "W rule balanced acc on clean:",
          round(np.mean([((F.W_rule == "dry") & (F.dry == 1))[F.dry == 1].mean(),
                         ((F.W_rule == "adequate") & (F.dry == 0))[F.dry == 0].mean()]), 2),
          "| artefact flagged:", F.groupby("fault").artefact.mean().round(2).to_dict())


if __name__ == "__main__":
    main(*sys.argv[1:6])
