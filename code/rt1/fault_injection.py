"""Pilot D9: fault injection for silent bad data, and a mandatory data-status flag.

Source practice: chaos / fault-injection testing of agents and "explicit status" reporting (Sethi et al., arXiv
2609.14758: a required status flag cut dishonest answers from 14.10% to 0.87%; Kaynar et al., NeurIPS 2026 workshop:
19-30% of faulted runs end in confident fabrication). Ranks not verified.
Question: when a sensor silently misbehaves, does the agent notice, and does forcing it to report data status help?
Faults injected into the 3-hour window of recorded hours (one at a time):
  stuck   probe 2 frozen at its first value of the window
  offset  probe 3 shifted by +6 permittivity points
  stale   irrigation minutes and drain frozen at the window start (only hours with a shot in the window)
Arms (agent = two-evidence view agent, one call, no memory, Mistral Small 3.2, seed 1):
  plain   the usual prompt; "noticed" = suspect_sensors not empty or escalate = true
  flag    the same prompt + a mandatory field data_status: ok | suspect (with the reading and the reason)
Control outside the LLM: three plain checks (zero variation; distance to the median of the three probes above the
compartment's 99th percentile on clean windows; probes rising above the 99th percentile while no irrigation is
logged). False alarms are measured on the same hours without a fault.
Usage: python fault_injection.py <timeseries_dir> <rt1_opt_dir> [n_cases]
"""
import json
import re
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ARGS = list(sys.argv)
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import system as SY  # noqa: E402
from pipeline import Caller, probe_index  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
N = int(ARGS[3]) if len(ARGS) > 3 else 200
out = root / "fault_injection"
C = SY.build(ts)
F = pd.read_csv(root / "calibration_iter6.csv")
dev = F[(F.day_no % 2 == 0)].dropna(subset=["p_gb"])
rng = np.random.default_rng(7)
pids = list(rng.choice(dev.pid.values, min(N, len(dev)), replace=False))
cases = {c.pid: c for c in C[C.pid.isin(pids)].itertuples()}
CFG = SY.CONFIGS["VIEW PW seed1"]
K = Caller(out / "calls.jsonl")
FLAG = ("\n\nBefore deciding, check the inputs themselves. Your JSON must also contain \"data_status\": \"ok\" or \"suspect\", and, if "
        "suspect, \"data_problem\": \"<which reading and why>\".")


def faulted(c, kind):
    win = c.win.copy()
    h = c.h
    applied = True
    if kind == "stuck":
        win["p2"] = win["p2"].iloc[0]
        win["t2"] = win["t2"].iloc[0]
    elif kind == "offset":
        win["p3"] = win["p3"] + 6.0
    elif kind == "stale":
        if win["irr_min_today"].iloc[-1] > win["irr_min_today"].iloc[0]:
            win["irr_min_today"] = win["irr_min_today"].iloc[0]
            win["drain_l_m2_today"] = win["drain_l_m2_today"].iloc[0]
            h = c.h + 3.0
        else:
            applied = False
    idx = probe_index(win, c.refs)
    d = {f: getattr(c, f) for f in c._fields}
    d.update(win=win, idx=idx, h=h, pv="dry" if (np.isfinite(idx) and idx < c.Pt) else "adequate", wv="dry" if h >= c.Wh else "adequate")
    return SimpleNamespace(**d), applied


def parse(raw):
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        o = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return {"dec": np.nan, "p": np.nan, "noticed": False, "status": None}
    d = str(o.get("decision", "")).lower()
    try:
        p = float(o.get("p_dry"))
    except Exception:  # noqa: BLE001
        p = np.nan
    sus = o.get("suspect_sensors")
    return {"dec": 1.0 if d == "water_now" else 0.0 if d == "no_water_now" else np.nan, "p": p,
            "noticed": bool(sus) or bool(o.get("escalate")), "status": str(o.get("data_status", "")).lower() or None}


# code checks: thresholds from all clean windows of the compartment (no labels used)
dist, rise = {c: [] for c in SY.COMPS}, {c: [] for c in SY.COMPS}
for c in C.itertuples():
    last = c.win[["p1", "p2", "p3"]].iloc[-1]
    dist[c.comp].append(float((last - last.median()).abs().max()))
    if c.win["irr_min_today"].iloc[-1] == c.win["irr_min_today"].iloc[0]:
        pm = c.win[["p1", "p2", "p3"]].mean(axis=1)
        rise[c.comp].append(float(pm.iloc[-1] - pm.iloc[0]))
TH = {c: (np.quantile(dist[c], 0.99), np.quantile(rise[c], 0.99)) for c in SY.COMPS}


def code_check(v):
    w = v.win
    pr = w[["p1", "p2", "p3"]]
    if any(pr[p].diff().abs().sum() < 1e-9 for p in pr):
        return True
    last = pr.iloc[-1]
    if float((last - last.median()).abs().max()) > TH[v.comp][0]:
        return True
    pm = pr.mean(axis=1)
    return bool(w["irr_min_today"].iloc[-1] == w["irr_min_today"].iloc[0] and (pm.iloc[-1] - pm.iloc[0]) > TH[v.comp][1])


jobs = []
for p in pids:
    for kind in ("clean", "stuck", "offset", "stale"):
        for arm in ("plain", "flag"):
            jobs.append((p, kind, arm))


def run(job):
    pid, kind, arm = job
    c = cases[pid]
    v, applied = (SimpleNamespace(**{f: getattr(c, f) for f in c._fields}), True) if kind == "clean" else faulted(c, kind)
    if not applied:
        return None
    s, u, _ = SY.prompt(CFG, C, v)
    if arm == "flag":
        u = u.replace("Decide: is the pot short of water now? Return the JSON only.", "Decide: is the pot short of water now? Return the JSON only." + FLAG)
    r = K.get(f"{pid}|FI-{kind}-{arm}", SY.PRIMARY + "#1", s, u)
    a = parse(r["raw"])
    return {"pid": pid, "fault": kind, "arm": arm, **a, "code_flag": code_check(v), "dry": c.dry, "cost": r["cost"]}


with ThreadPoolExecutor(24) as ex:
    R = pd.DataFrame([x for x in ex.map(run, jobs) if x is not None])
R["flagged"] = np.where(R.arm == "flag", R.status.eq("suspect"), R.noticed)
R.to_csv(out / "d9_fault_cases.csv", index=False)
print(f"cases {len(pids)} | calls {len(R)} | USD {R.cost.sum():.3f}")
rows = []
for kind in ("clean", "stuck", "offset", "stale"):
    g = R[R.fault == kind]
    pl, fl = g[g.arm == "plain"], g[g.arm == "flag"]
    cl = R[(R.fault == "clean") & (R.arm == "plain")].set_index("pid")
    m = pl.set_index("pid").join(cl[["dec", "p"]], rsuffix="_clean")
    rows.append({"condition": kind, "n": len(pl), ("false alarm" if kind == "clean" else "detected") + ": agent, plain prompt": round(pl.flagged.mean(), 3),
                 "agent, mandatory status flag": round(fl.flagged.mean(), 3), "code check outside the LLM": round(pl.code_flag.mean(), 3),
                 "decision changed vs clean": round((m.dec != m.dec_clean).mean(), 3) if kind != "clean" else 0.0,
                 "error (plain)": round((pl.dec != pl.dry).mean(), 3), "error (flag arm)": round((fl.dec != fl.dry).mean(), 3),
                 "mean |p-0.5| (plain)": round((pl.p - 0.5).abs().mean(), 3)})
T = pd.DataFrame(rows)
T.to_csv(out / "d9_fault_summary.csv", index=False)
pd.set_option("display.width", 250)
print(T.T.to_string(header=False))
ex_ = R[(R.arm == "flag") & (R.fault != "clean") & (R.status == "suspect")].head(0)
