"""Pilot D32: what is the label-free agent worth? Its 0.300 (Pilot D27) is one seed, and it was only compared with
deciders that use the scale. Here: seeds 2 and 3, and code rules that use no label either.

Label-free code rules (Trigger development hours, past-only probe index):
  index < 0.5          the pot is nearer its "before the first shot" reference than its "after a shot" reference
  index < 0.3 / 0.7    the same idea with another cut (sensitivity; no label is used to choose it)
  long gap             hours since the last shot above the median gap seen at this hour on past days
  index < 0.5 or long gap ; index < 0.5 and long gap
  always short
Reference with labels: hour-of-day null, learned model.
Usage: python label_free.py <timeseries_dir> <rt1_opt_dir>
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
C = RL.build_past(ts)
G = C[C.comp == "trigger"].sort_values("t").reset_index(drop=True)
G["p_gb"], G["null"], G["gap"] = np.nan, np.nan, np.nan
for dy in sorted(G.day.unique())[3:]:
    tr, te = G[G.day < dy], G[G.day == dy]
    G.loc[te.index, "gap"] = (te.h.values > te.hour.map(tr.groupby("hour").h.median()).fillna(tr.h.median()).values).astype(float)
    if tr.dry.nunique() == 2:
        G.loc[te.index, "p_gb"] = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(tr[SY.FEATS].values, tr.dry.values).predict_proba(te[SY.FEATS].values)[:, 1]
        G.loc[te.index, "null"] = (te.hour.map(tr.groupby("hour").dry.mean()).fillna(tr.dry.mean()) >= 0.5).astype(float).values
D = G[G.scored & (G.day_no % 2 == 0)].dropna(subset=["p_gb"]).reset_index(drop=True)
keep = set(D.pid)
cases = [c for c in C[(C.comp == "trigger") & C.scored & (C.day_no % 2 == 0)].itertuples() if c.pid in keep]
K = Caller(out / "calls.jsonl")
CF = ["SYS past refs no site labels", "SYS past refs no site labels seed2", "SYS past refs no site labels seed3"]
jobs = [(cfg, c) for cfg in CF[1:] for c in cases]
with ThreadPoolExecutor(24) as ex:
    res = list(ex.map(lambda j: SY.decide(j[0], SY.CONFIGS[j[0]], C, j[1], K), jobs))
spend = sum(r[1] for r in res)
RAW = {k: v.get("raw") for k, v in K.cache.items()}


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
        return float(np.nanmean(v) > 0.5)
    return np.array([one(p) for p in D.pid])


y = D.dry.values.astype(float)
AG = {c: forced(c) for c in CF}
i5, gap = (D.idx < 0.5).astype(float).values, D.gap.values
DEC = {"index < 0.5": i5, "index < 0.3": (D.idx < 0.3).astype(float).values, "index < 0.7": (D.idx < 0.7).astype(float).values, "long gap": gap,
       "index < 0.5 or long gap": np.maximum(i5, gap), "index < 0.5 and long gap": i5 * gap, "always short": np.ones(len(D)),
       "with labels: hour-of-day null": D.null.values, "with labels: learned model": (D.p_gb >= 0.5).astype(float).values}
rng = np.random.default_rng(0)
cl = D.day.astype(str).values
u = np.unique(cl)
draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]
ea = np.mean([(v != y).astype(float) for v in AG.values()], axis=0)


def ci(x):
    b = [x[i].mean() for i in draws]
    return f"{x.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"


rows = [{"decider": "label-free agent, " + ("seed 1" if c == CF[0] else c[-5:]), "error": round(float((v != y).mean()), 3), "missed dry": round(float(((y == 1) & (v == 0)).mean()), 3),
         "false water": round(float(((y == 0) & (v == 1)).mean()), 3), "says short": round(float(v.mean()), 3)} for c, v in AG.items()]
rows.append({"decider": "label-free agent, mean of 3 seeds", "error": round(ea.mean(), 3)})
for k, d in DEC.items():
    e = (d != y).astype(float)
    rows.append({"decider": k, "error": round(e.mean(), 3), "missed dry": round(float(((y == 1) & (d == 0)).mean()), 3), "false water": round(float(((y == 0) & (d == 1)).mean()), 3),
                 "says short": round(float(d.mean()), 3), "agent (3 seeds) minus this": ci(ea - e)})
T = pd.DataFrame(rows)
T.to_csv(out / "d32_label_free_dev.csv", index=False)
pd.set_option("display.width", 220)
v = list(AG.values())
print(f"Trigger development hours: {len(D)} on {len(u)} days; share short {y.mean():.3f}; new spend USD {spend:.3f}")
print(T.fillna("").to_string(index=False))
print(f"\nseed range {max((x != y).mean() for x in v) - min((x != y).mean() for x in v):.3f}; all three seeds agree on {np.mean((v[0] == v[1]) & (v[1] == v[2])):.3f} of hours; "
      f"agent seed 1 = 'index < 0.5' on {(v[0] == i5).mean():.3f} of hours")
