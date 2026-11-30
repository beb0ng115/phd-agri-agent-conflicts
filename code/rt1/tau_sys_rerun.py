"""Pilot D42: the SYS agent re-run with its evidence labelled at another threshold (follow-up of Pilot D41).

In Pilot D41 the SYS agent was only re-scored at thresholds other than 25 g, but its tool verdicts, base rates and
memory of past cases were labelled at 25 g. Here, for tau = 15, 20, 22, 24, 26, 28, 30, 35 g, the Trigger case table
is rebuilt with that label (past-only probe index) and SYS ("SYS past refs", seed 1) is run again on the same 247
development hours: everything the agent sees from the scale now follows the new label. Configuration names
"SYS past refs tau<t>" keep the calls apart from the 25 g run. Stops before a threshold if spend passes the cap.
Output: <rt1_opt>/tau_sys_rerun/d42_sys_by_tau.csv (pid, tau, forced decision, stated p, cost, calls).
Usage: python tau_sys_rerun.py <timeseries_dir> <rt1_opt_dir> [cap_usd=6]
"""
import json
import re
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ARGS = list(sys.argv)
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import refs_lib as RL  # noqa: E402
import system as SY  # noqa: E402
from pipeline import Caller  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
CAP = float(ARGS[3]) if len(ARGS) > 3 else 6.0
out = root / "tau_sys_rerun"
out.mkdir(exist_ok=True)
TAUS = [15, 20, 22, 24, 26, 28, 30, 35]
PIDS = {h["pid"] for h in json.load(open(Path(__file__).parent / "explorer" / "data.json"))["hours"]}
K = Caller(out / "calls.jsonl")


def d_of(raw):
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        o = json.loads(m.group(0))
        x = str(o.get("decision", "")).lower()
        p = o.get("p_dry")
        return (1.0 if x == "water_now" else 0.0 if x == "no_water_now" else np.nan), (float(p) if isinstance(p, (int, float)) else np.nan)
    except Exception:  # noqa: BLE001
        return np.nan, np.nan


def forced(pid, cfg):
    v = {part: d_of((K.cache.get(f"{pid}|{cfg}|{part}") or {}).get("raw")) for part in ("primary", "ladder0", "ladder1", "revise")}
    dec = [v["primary"][0], v["ladder0"][0], v["ladder1"][0]]
    if np.isfinite(v["revise"][0]):
        dec[0] = v["revise"][0]
    f = float(np.nanmean(dec) > 0.5) if np.isfinite(dec).any() else np.nan
    return f, v["primary"][1]


rows, spent = [], sum(float(r.get("cost") or 0) for r in K.cache.values())
for tau in TAUS:
    if spent > CAP:
        print(f"cap {CAP} USD reached ({spent:.2f}); stopping before tau {tau}")
        break
    SY.COMPS["trigger"]["tau"] = float(tau)
    C = RL.build_past(ts)
    cases = [c for c in C[(C.comp == "trigger") & C.scored & (C.day_no % 2 == 0)].itertuples() if c.pid in PIDS]
    cfg = f"SYS past refs tau{tau}"
    with ThreadPoolExecutor(24) as ex:
        res = list(ex.map(lambda c: SY.decide(cfg, SY.CONFIGS[cfg], C, c, K), cases))
    cost = sum(r[1] for r in res)
    spent += cost
    for c, r in zip(cases, res):
        f, p = forced(c.pid, cfg)
        rows.append({"tau": tau, "pid": c.pid, "label": int(c.dry), "outcome": str(r[0]), "forced": f, "p_primary": p, "cost": r[1], "calls": r[2]})
    print(f"tau {tau}: {len(cases)} hours, USD {cost:.3f}, total {spent:.2f}, forced error {np.nanmean([x['forced'] != x['label'] for x in rows if x['tau'] == tau]):.3f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "d42_sys_by_tau.csv", index=False)
SY.COMPS["trigger"]["tau"] = 25.0
print("done; total USD", round(spent, 3))
