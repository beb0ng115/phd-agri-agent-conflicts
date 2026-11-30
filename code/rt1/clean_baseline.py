"""Pilot D26: clean baseline for the ablation. SYS on Trigger development hours with the probe index built from
PAST days only (Pilot D22; on Trigger the span floor of Pilot D23 never drops a probe, so this is the repaired
index), seeds 1-3 (seed 1 = run of Pilot D22, configs 'SYS past refs', 'SYS past refs seed2/3').
Reference on the same table: learned model, hour-of-day null, probe rule. Compared with the three seeds on the
original index (Pilot D17).
Usage: python clean_baseline.py <timeseries_dir> <rt1_opt_dir>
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

import system as SY  # noqa: E402
from pipeline import Caller  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "past_refs"


def past_refs(d, day):
    lo, hi = pd.Timestamp(day) - pd.Timedelta(days=6), pd.Timestamp(day)
    o = d[(d.index.tz_localize(None) >= lo) & (d.index.tz_localize(None) < hi)]
    first = o[o.dflow > 0].groupby(o[o.dflow > 0].index.date).head(1).index
    dry = o.loc[o.index.isin([t - pd.Timedelta("5min") for t in first]), ["p1", "p2", "p3"]].median()
    wet = o.loc[o.index.isin(o.index[(o.dflow > 0)] + pd.Timedelta("30min")) & (o.index.hour >= 12), ["p1", "p2", "p3"]].median()
    return wet.round(2), dry.round(2)


orig = SY.local_refs
SY.local_refs = past_refs
C = SY.build(ts)
SY.local_refs = orig
C["pv"] = np.where(C.idx < C.Pt, "dry", "adequate")
G = C[C.comp == "trigger"].sort_values("t").reset_index(drop=True)
G["p_gb"], G["null"] = np.nan, np.nan
for dy in sorted(G.day.unique())[3:]:
    tr, te = G[G.day < dy], G[G.day == dy]
    if tr.dry.nunique() == 2:
        G.loc[te.index, "p_gb"] = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(tr[SY.FEATS].values, tr.dry.values).predict_proba(te[SY.FEATS].values)[:, 1]
        G.loc[te.index, "null"] = (te.hour.map(tr.groupby("hour").dry.mean()).fillna(tr.dry.mean()) >= 0.5).astype(float).values
D = G[G.scored & (G.day_no % 2 == 0)].dropna(subset=["p_gb"]).reset_index(drop=True)
cases = [c for c in C[(C.comp == "trigger") & C.scored & (C.day_no % 2 == 0)].itertuples() if c.pid in set(D.pid)]
K = Caller(out / "calls.jsonl")
CF = ["SYS past refs", "SYS past refs seed2", "SYS past refs seed3"]
jobs = [(cfg, c) for cfg in CF for c in cases]
with ThreadPoolExecutor(24) as ex:
    res = list(ex.map(lambda j: SY.decide(j[0], SY.CONFIGS[j[0]], C, j[1], K), jobs))
R = pd.DataFrame([{"config": cfg, "pid": c.pid, "outcome": str(r[0]), "cost": r[1], "calls": r[2]} for (cfg, c), r in zip(jobs, res)])
R.to_csv(out / "d26_outcomes.csv", index=False)
KO = {}
for f in (root / "trigger_agg" / "calls.jsonl", root.parent / "rt1_system" / "calls.jsonl"):
    for line in open(f):
        r = json.loads(line)
        KO[r["key"]] = r.get("raw") or ""


def forced(get, cfg):
    def one(pid):
        def d_of(part):
            m = re.search(r"\{.*\}", get(f"{pid}|{cfg}|{part}") or "", re.S)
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
new = {c: forced(lambda k: K.cache.get(k, {}).get("raw"), c) for c in CF}
old = {c: forced(lambda k: KO.get(k), c) for c in ("SYS", "SYS seed2", "SYS seed3")}
rng = np.random.default_rng(0)
cl = D.day.astype(str).values
u = np.unique(cl)
draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]


def ci(x):
    b = [x[i].mean() for i in draws]
    return f"{x.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"


en = np.mean([(v != y).astype(float) for v in new.values()], axis=0)
eo = np.mean([(v != y).astype(float) for v in old.values()], axis=0)
em, e0, er = ((D.p_gb >= 0.5).astype(float).values != y).astype(float), (D.null.values != y).astype(float), ((D.pv == "dry").astype(float).values != y).astype(float)
rows = [{"decider": c, "error": round(float((v != y).mean()), 3), "asks": round(float((R[R.config == c].outcome == "deferred").mean()), 3)} for c, v in new.items()]
rows += [{"decider": "SYS, past-only index, mean of 3 seeds", "error": round(en.mean(), 3)}, {"decider": "SYS, original index, mean of 3 seeds", "error": round(eo.mean(), 3)},
         {"decider": "learned model (same table)", "error": round(em.mean(), 3)}, {"decider": "rule: probes", "error": round(er.mean(), 3)}, {"decider": "null: hour of day", "error": round(e0.mean(), 3)}]
T = pd.DataFrame(rows)
T.to_csv(out / "d26_clean_baseline_dev.csv", index=False)
pd.set_option("display.width", 200)
print(f"Trigger development hours: {len(D)} on {len(u)} days; USD {R.cost.sum():.3f} (seed 1 cached); calls per case {R.calls.mean():.2f}")
print(T.fillna("").to_string(index=False))
v = list(new.values())
print(f"\nseed range {max((x != y).mean() for x in v) - min((x != y).mean() for x in v):.3f}; all three seeds give the same decision on {np.mean((v[0] == v[1]) & (v[1] == v[2])):.3f} of hours")
print(f"SYS (3 seeds) minus learned model: {ci(en - em)}")
print(f"SYS (3 seeds) minus hour-of-day null: {ci(en - e0)}")
print(f"learned model minus hour-of-day null: {ci(em - e0)}")
print(f"SYS past-only index minus SYS original index (3 seeds each): {ci(en - eo)}")
