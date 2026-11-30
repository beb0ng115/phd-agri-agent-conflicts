"""Pilot D16 scoring: Gemini 2.5 Flash as the agent on Trigger development days (the compartment with a valid label).

Rows: hour-of-day null, learned model, SYS (Mistral primary), Gemini primary agent seeds 1-3, SYS[gemini].
Forced decision error (no asking), the system's own asks, cost d = 0.2; paired day-block bootstrap against the
learned model and against SYS (Mistral). Usage: python trigger_gemini_score.py <timeseries_dir> <rt1_opt_dir>
"""
import json
import re
import sys
import warnings
from pathlib import Path

ARGS = list(sys.argv)
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import system as SY  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "trigger_gemini"
C = SY.build(ts).sort_values("t").reset_index(drop=True)
F = pd.read_csv(root / "calibration_iter6.csv")
D = F[(F.day_no % 2 == 0) & (F.comp == "trigger")].dropna(subset=["p_gb"]).copy()
Cc = C[C.comp == "trigger"]
hr = {}
for dy in sorted(Cc.day.unique()):
    tr, te = Cc[Cc.day < dy], Cc[Cc.day == dy]
    if len(tr) < 20:
        continue
    hm = tr.groupby("hour").dry.mean()
    for r in te.itertuples():
        hr[r.pid] = float(hm.get(r.hour, tr.dry.mean()) >= 0.5)
D["null_hour"] = D.pid.map(hr)
K = {}
for line in open(out / "calls.jsonl"):
    r = json.loads(line)
    K[r["key"]] = r.get("raw") or ""


def dec_of(pid, cfg, part):
    raw = K.get(f"{pid}|{cfg}|{part}") or ""
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        d = str(json.loads(m.group(0)).get("decision", "")).lower()
        return 1.0 if d == "water_now" else 0.0 if d == "no_water_now" else np.nan
    except Exception:  # noqa: BLE001
        return np.nan


R = pd.read_csv(out / "outcomes.csv")
y = D.dry.values
cl = D.day.astype(str).values
u = np.unique(cl)
rng = np.random.default_rng(0)


def ci(diff):
    bs = [np.concatenate([diff[cl == k] for k in rng.choice(u, len(u))]).mean() for _ in range(3000)]
    return f"{diff.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"


e_model = ((D.p_gb >= 0.5).astype(float).values != y).astype(float)
e_sys = ((D.a_vote > 0.5).astype(float).values != y).astype(float)
rows = [{"decider": "null: hour of day", "forced error": round(float((D.null_hour.values != y).mean()), 3)},
        {"decider": "learned model", "forced error": round(e_model.mean(), 3)},
        {"decider": "SYS, Mistral primary (majority decision)", "forced error": round(e_sys.mean(), 3), "vs learned model": ci(e_sys - e_model)}]
forced = {}
for cfg in ("PRIM gemini seed1", "PRIM gemini seed2", "PRIM gemini seed3", "SYS[gemini]"):
    g = R[R.config == cfg].set_index("pid").reindex(D.pid)
    if g.outcome.isna().all():
        continue
    a = (g.outcome.astype(str) == "deferred").values
    o = pd.to_numeric(g.outcome, errors="coerce").values
    if cfg == "SYS[gemini]":
        votes = np.array([[dec_of(p, cfg, part) for part in ("primary", "ladder0", "ladder1")] for p in D.pid])
        rev = np.array([dec_of(p, cfg, "revise") for p in D.pid])
        votes[:, 0] = np.where(np.isfinite(rev), rev, votes[:, 0])
        fd = (np.nanmean(votes, axis=1) > 0.5).astype(float)
    else:
        prim = np.array([dec_of(p, cfg, "primary") for p in D.pid])
        rev = np.array([dec_of(p, cfg, "revise") for p in D.pid])
        fd = np.where(np.isfinite(rev), rev, prim)
    e = (np.nan_to_num(fd, nan=-1) != y).astype(float)
    forced[cfg] = e
    rows.append({"decider": cfg, "forced error": round(e.mean(), 3), "asks (own rule)": round(a.mean(), 3),
                 "cost d=0.2 (own rule)": round(np.where(a, 0.2, (o != y).astype(float)).mean(), 3),
                 "vs learned model": ci(e - e_model), "vs SYS Mistral": ci(e - e_sys), "USD": round(float(g.cost.sum()), 2), "calls per hour": round(float(g.calls.mean()), 2)})
if all(f"PRIM gemini seed{i}" in forced for i in (1, 2, 3)):
    m3 = np.mean([forced[f"PRIM gemini seed{i}"] for i in (1, 2, 3)], axis=0)
    rows.append({"decider": "Gemini primary, mean of seeds 1-3", "forced error": round(m3.mean(), 3), "vs learned model": ci(m3 - e_model), "vs SYS Mistral": ci(m3 - e_sys)})
T = pd.DataFrame(rows)
T.to_csv(out / "d16_trigger_gemini_dev.csv", index=False)
pd.set_option("display.width", 240)
print(f"Trigger development days: {len(D)} hours on {len(u)} days")
print(T.to_string(index=False))
