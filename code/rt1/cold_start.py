"""Pilot D27: does SYS need the site's own outcomes? Pilot D26 read "SYS = learned model" as a cold-start result,
but SYS uses the site's labels in two places: the tool verdicts (thresholds learned online from the scale) and the
memory (the site's past cases with their outcomes). Here they are removed.

Trigger development hours, past-only probe index, seed 1:
  SYS past refs                     tool verdicts + memory of both compartments (reference; Pilots D22, D26)
  SYS past refs tools only          tool verdicts, no memory
  SYS past refs own memory only     no tool verdicts, memory of the own compartment
  SYS past refs no site labels      no tool verdicts, no memory: nothing from the scale reaches the agent
Reference: learned model (needs the site's outcomes), hour-of-day null. Also by thirds of the season, because a
cold start matters most early.
Usage: python cold_start.py <timeseries_dir> <rt1_opt_dir>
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
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402

import refs_lib as RL  # noqa: E402
import system as SY  # noqa: E402
from pipeline import Caller  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "cold_start"
out.mkdir(exist_ok=True)
C = RL.build_past(ts)
G = C[C.comp == "trigger"].sort_values("t").reset_index(drop=True)
G["p_gb"], G["null"] = np.nan, np.nan
for dy in sorted(G.day.unique())[3:]:
    tr, te = G[G.day < dy], G[G.day == dy]
    if tr.dry.nunique() == 2:
        G.loc[te.index, "p_gb"] = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(tr[SY.FEATS].values, tr.dry.values).predict_proba(te[SY.FEATS].values)[:, 1]
        G.loc[te.index, "null"] = (te.hour.map(tr.groupby("hour").dry.mean()).fillna(tr.dry.mean()) >= 0.5).astype(float).values
D = G[G.scored & (G.day_no % 2 == 0)].dropna(subset=["p_gb"]).reset_index(drop=True)
keep = set(D.pid)
cases = [c for c in C[(C.comp == "trigger") & C.scored & (C.day_no % 2 == 0)].itertuples() if c.pid in keep]
K = Caller(out / "calls.jsonl")
NEW = ["SYS past refs tools only", "SYS past refs own memory only", "SYS past refs no site labels"]
jobs = [(cfg, c) for cfg in NEW for c in cases]
with ThreadPoolExecutor(24) as ex:
    res = list(ex.map(lambda j: SY.decide(j[0], SY.CONFIGS[j[0]], C, j[1], K), jobs))
R = pd.DataFrame([{"config": cfg, "pid": c.pid, "outcome": str(r[0]), "cost": r[1], "calls": r[2]} for (cfg, c), r in zip(jobs, res)])
R.to_csv(out / "d27_outcomes.csv", index=False)
RAW = {k: v.get("raw") for k, v in K.cache.items()}
for line in open(root / "past_refs" / "calls.jsonl"):
    r = json.loads(line)
    RAW[r["key"]] = r.get("raw") or ""


def forced(cfg):
    def one(pid):
        def d_of(part):
            m = re.search(r"\{.*\}", RAW.get(f"{pid}|{cfg}|{part}") or "", re.S)
            try:
                x = str(json.loads(m.group(0)).get("decision", "")).lower()
                return 1.0 if x == "water_now" else 0.0 if x == "no_water_now" else np.nan
            except Exception:  # noqa: BLE001
                return np.nan
        v = [d_of("primary"), d_of("ladder0"), d_of("ladder1")]
        rev = d_of("revise")
        if np.isfinite(rev):
            v[0] = rev
        return float(np.nanmean(v) > 0.5) if np.isfinite(v).any() else np.nan
    return np.array([one(p) for p in D.pid])


y = D.dry.values.astype(float)
rng = np.random.default_rng(0)
cl = D.day.astype(str).values
u = np.unique(cl)
draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]
third = pd.qcut(D.day_no, 3, labels=["first third", "middle third", "last third"]).astype(str).values


def ci(x):
    b = [x[i].mean() for i in draws]
    return f"{x.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"


E = {c: (forced(c) != y).astype(float) for c in ["SYS past refs"] + NEW}
E["learned model"] = ((D.p_gb >= 0.5).astype(float).values != y).astype(float)
E["null: hour of day"] = (D.null.values != y).astype(float)
rows = []
for k, e in E.items():
    d_ = forced(k) if k.startswith("SYS") else None
    r = {"decider": k, "error": round(e.mean(), 3), "missed dry": round(float(((y == 1) & (e == 1)).mean()), 3), "false water": round(float(((y == 0) & (e == 1)).mean()), 3),
         "minus SYS (reference)": ci(e - E["SYS past refs"]), "minus learned model": ci(e - E["learned model"]), "minus hour null": ci(e - E["null: hour of day"])}
    for t3 in ("first third", "middle third", "last third"):
        r[t3] = round(e[third == t3].mean(), 3)
    if k in NEW:
        r["USD"] = round(R[R.config == k].cost.sum(), 3)
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(out / "d27_cold_start_dev.csv", index=False)
pd.set_option("display.width", 250)
print(f"Trigger development hours: {len(D)} on {len(u)} days; new spend USD {R.cost.sum():.3f}")
print(T.fillna("").to_string(index=False))
