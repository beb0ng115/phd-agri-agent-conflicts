"""Pilot D22: audit of a look-ahead in the probe index. spec_cases.local_refs takes the wet / dry reference values
of each probe from the 3 days BEFORE and the 3 days AFTER the decision day. The days after are not available at
run time. Sensor readings only, no labels - but every result in the log uses this index.

Here the case table is rebuilt with reference values from the 6 days before the decision day only, and compared:
  no LLM   probe index, probe rule (threshold learned online), learned model: error on development days, both
           compartments, original vs past-only references
  agent    SYS (config 'SYS past refs', seed 1, memory and ladder as SYS) on Trigger development hours, against
           the recorded SYS run on the same hours
Usage: python past_refs.py <timeseries_dir> <rt1_opt_dir>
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
out.mkdir(exist_ok=True)


def past_refs(d, day):
    lo, hi = pd.Timestamp(day) - pd.Timedelta(days=6), pd.Timestamp(day)
    o = d[(d.index.tz_localize(None) >= lo) & (d.index.tz_localize(None) < hi)]
    first = o[o.dflow > 0].groupby(o[o.dflow > 0].index.date).head(1).index
    dry = o.loc[o.index.isin([t - pd.Timedelta("5min") for t in first]), ["p1", "p2", "p3"]].median()
    wet_t = o.index[(o.dflow > 0)] + pd.Timedelta("30min")
    wet = o.loc[o.index.isin(wet_t) & (o.index.hour >= 12), ["p1", "p2", "p3"]].median()
    return wet.round(2), dry.round(2)


def finish(C):
    C = C.copy()
    C["p_gb"] = np.nan
    for c in SY.COMPS:
        for dy in sorted(C[C.comp == c].day.unique())[3:]:
            tr, te = C[(C.comp == c) & (C.day < dy)], (C.comp == c) & (C.day == dy)
            if tr.dry.nunique() == 2:
                C.loc[te, "p_gb"] = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(tr[SY.FEATS].values, tr.dry.values).predict_proba(C.loc[te, SY.FEATS].values)[:, 1]
    C["pv"] = np.where(C.idx < C.Pt, "dry", "adequate")
    return C


C0 = SY.build(ts)
orig = SY.local_refs
SY.local_refs = past_refs
C1 = SY.build(ts)
SY.local_refs = orig
if "p_gb" not in C1 or True:
    C1 = finish(C1)
C0f = finish(C0)
rng = np.random.default_rng(0)
rows = []
for comp in SY.COMPS:
    A = C0f[(C0f.comp == comp) & C0f.scored & (C0f.day_no % 2 == 0)].dropna(subset=["p_gb", "Pt"]).set_index("pid")
    B = C1[(C1.comp == comp)].set_index("pid").reindex(A.index)
    ok = B.p_gb.notna() & B.Pt.notna()
    A, B = A[ok], B[ok]
    y = A.dry.values
    cl = A.day.astype(str).values
    u = np.unique(cl)
    draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]

    def ci(x):
        b = [x[i].mean() for i in draws]
        return f"{x.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
    for name, f in (("rule: probes", lambda X: (X.pv == "dry").astype(int).values), ("learned model", lambda X: (X.p_gb >= 0.5).astype(int).values)):
        e0, e1 = (f(A) != y).astype(float), (f(B) != y).astype(float)
        rows.append({"compartment": comp, "decider": name, "n": len(A), "error, references from days before and after": round(e0.mean(), 3),
                     "error, references from past days only": round(e1.mean(), 3), "past-only minus original": ci(e1 - e0),
                     "decisions that differ": round(float((f(A) != f(B)).mean()), 3)})
    print(f"{comp}: n = {len(A)}; correlation of the two probe indices {np.corrcoef(A.idx, B.idx)[0, 1]:.3f}; mean abs difference {np.abs(A.idx - B.idx).mean():.3f} "
          f"(sd of the index {A.idx.std():.3f}); probe verdict differs on {(A.pv != B.pv).mean():.3f} of hours", flush=True)
T = pd.DataFrame(rows)
# agent on Trigger development hours, past-only references
S1 = C1[(C1.comp == "trigger") & C1.scored & (C1.day_no % 2 == 0)]
cases = list(S1.itertuples())
K = Caller(out / "calls.jsonl")
CFG = "SYS past refs"
with ThreadPoolExecutor(24) as ex:
    res = list(ex.map(lambda c: SY.decide(CFG, SY.CONFIGS[CFG], C1, c, K), cases))
KC = {}
for line in open(root.parent / "rt1_system" / "calls.jsonl"):
    r = json.loads(line)
    KC[r["key"]] = r.get("raw") or ""


def forced(get, pid, cfg):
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


R = pd.DataFrame([{"pid": c.pid, "day": str(c.day), "dry": c.dry, "agent original": forced(lambda k: KC.get(k), c.pid, "SYS"),
                   "agent past refs": forced(lambda k: K.cache.get(k, {}).get("raw"), c.pid, CFG), "outcome": str(r[0]), "cost": r[1], "calls": r[2]} for c, r in zip(cases, res)])
R.to_csv(out / "d22_agent_cases.csv", index=False)
y = R.dry.values
cl = R.day.values
u = np.unique(cl)
draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]
e0, e1 = (R["agent original"].values != y).astype(float), (R["agent past refs"].values != y).astype(float)
b = [(e1 - e0)[i].mean() for i in draws]
rows.append({"compartment": "trigger", "decider": "SYS agent (seed 1)", "n": len(R), "error, references from days before and after": round(e0.mean(), 3),
             "error, references from past days only": round(e1.mean(), 3),
             "past-only minus original": f"{(e1 - e0).mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]",
             "decisions that differ": round(float((R['agent original'] != R['agent past refs']).mean()), 3)})
T = pd.DataFrame(rows)
T.to_csv(out / "d22_past_refs_dev.csv", index=False)
pd.set_option("display.width", 240)
print(f"agent run: USD {R.cost.sum():.3f}; calls per case {R.calls.mean():.2f}; asks {(R.outcome == 'deferred').mean():.3f}")
print(T.to_string(index=False))
