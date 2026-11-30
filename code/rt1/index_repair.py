"""Pilot D23 (no LLM): repair of the probe index (Pilot D22: degenerate on Agrifusion).

Variants of the index, all without labels; the repaired ones use past days only:
  original        event references from 3 days before and after; mean of three probes (as in the whole log)
  past + floor    event references from the 6 days before; a probe whose span (wet - dry) is below 0.3 points is
                  dropped; mean of the remaining probes
  percentile      per probe, dry = 5th and wet = 95th percentile of its readings over the 6 days before; probes
                  with a span below 0.3 dropped
  z-score         mean of the three raw readings, standardised on the 6 days before (no references at all)
Hours on which no probe remains get the compartment's past median of the index.
For each variant, per compartment, development days, everything online: the probe rule (threshold = the past
quantile of the index with the best balanced accuracy), the learned model (gradient boosting, seven features),
and the hour-of-day null. Day-block bootstrap of the difference to the original index.
Usage: python index_repair.py <timeseries_dir> <rt1_opt_dir>
"""
import sys
import warnings
from pathlib import Path

ARGS = list(sys.argv)
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402

import system as SY  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "index_repair"
out.mkdir(exist_ok=True)
FLOOR, P = 0.3, ["p1", "p2", "p3"]


def window(d, day):
    lo, hi = pd.Timestamp(day) - pd.Timedelta(days=6), pd.Timestamp(day)
    return d[(d.index.tz_localize(None) >= lo) & (d.index.tz_localize(None) < hi)]


def refs_event(d, day):
    o = window(d, day)
    first = o[o.dflow > 0].groupby(o[o.dflow > 0].index.date).head(1).index
    dry = o.loc[o.index.isin([t - pd.Timedelta("5min") for t in first]), P].median()
    wet = o.loc[o.index.isin(o.index[(o.dflow > 0)] + pd.Timedelta("30min")) & (o.index.hour >= 12), P].median()
    return wet, dry


def refs_pct(d, day):
    o = window(d, day)
    return o[P].quantile(0.95), o[P].quantile(0.05)


def refs_z(d, day):
    o = window(d, day)
    m, s = o[P].mean(axis=1).mean(), o[P].mean(axis=1).std()
    # written as wet / dry references so that the mean of the three probe indices is (mean reading - m) / s
    return pd.Series({p: m + s for p in P}), pd.Series({p: m for p in P})


def table(fn, kind):
    SY.local_refs = fn
    C = SY.build(ts)
    SY.local_refs = ORIG
    if kind == "floor":
        v, k = [], []
        for c in C.itertuples():
            wet, dry = c.refs
            ok = [p for p in P if np.isfinite(wet[p] - dry[p]) and wet[p] - dry[p] >= FLOOR]
            v.append(float(np.mean([(c.win[p].iloc[-1] - dry[p]) / (wet[p] - dry[p]) for p in ok])) if ok else np.nan)
            k.append(3 - len(ok))
        C["idx"], C["dropped"] = v, k
    else:
        C["dropped"] = 0.0
    C["nofill"] = C.idx.isna()
    for comp in SY.COMPS:                                             # past median for hours without an index
        m = C.comp == comp
        C.loc[m, "idx"] = C.loc[m, "idx"].fillna(C.loc[m, "idx"].expanding().median().shift()).fillna(0.5)
    return C


ORIG = SY.local_refs
TAB = {"original": table(ORIG, "orig"), "past + floor": table(refs_event, "floor"), "percentile": table(refs_pct, "floor"), "z-score": table(refs_z, "orig")}
rng = np.random.default_rng(0)
QS = np.arange(0.05, 0.96, 0.05)
rows, E = [], {}
for name, C in TAB.items():
    for comp in SY.COMPS:
        G = C[C.comp == comp].sort_values("t").reset_index(drop=True)
        rule, model, null = np.full(len(G), np.nan), np.full(len(G), np.nan), np.full(len(G), np.nan)
        for dy in sorted(G.day.unique())[3:]:
            tr, te = G[G.day < dy], G[G.day == dy]
            if tr.dry.nunique() < 2:
                continue
            th = max(((SY.bacc(tr.dry, (tr.idx < t_).astype(int)), t_) for t_ in tr.idx.quantile(QS).values))[1]
            rule[te.index] = (te.idx < th).astype(float)
            model[te.index] = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(tr[SY.FEATS].values, tr.dry.values).predict(te[SY.FEATS].values)
            null[te.index] = (te.hour.map(tr.groupby("hour").dry.mean()).fillna(tr.dry.mean()) >= 0.5).astype(float).values
        D = G[G.scored & (G.day_no % 2 == 0) & np.isfinite(rule)]
        y = D.dry.values
        E[(name, comp)] = {"pid": D.pid.values, "day": D.day.astype(str).values, "rule": (rule[D.index] != y).astype(float), "model": (model[D.index] != y).astype(float),
                           "null": (null[D.index] != y).astype(float)}
        q = D.idx.quantile([0.01, 0.5, 0.99]).round(2).tolist()
        rows.append({"index": name, "compartment": comp, "n": len(D), "index 1/50/99%": q, "probes dropped per hour": round(float(D.dropped.mean()), 2),
                     "hours without an index": round(float(D.nofill.mean()), 3), "null: hour of day": round(E[(name, comp)]["null"].mean(), 3),
                     "rule: probes": round(E[(name, comp)]["rule"].mean(), 3), "learned model": round(E[(name, comp)]["model"].mean(), 3)})
T = pd.DataFrame(rows)
for i, r in T.iterrows():
    a, o = E[(r["index"], r.compartment)], E[("original", r.compartment)]
    assert (a["pid"] == o["pid"]).all()
    u = np.unique(a["day"])
    draws = [np.concatenate([np.where(a["day"] == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]

    def ci(x):
        b = [x[j].mean() for j in draws]
        return f"{x.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
    T.loc[i, "rule minus original"] = ci(a["rule"] - o["rule"])
    T.loc[i, "model minus original"] = ci(a["model"] - o["model"])
    T.loc[i, "rule minus hour null"] = ci(a["rule"] - a["null"])
    T.loc[i, "model minus hour null"] = ci(a["model"] - a["null"])
T.to_csv(out / "d23_index_repair_dev.csv", index=False)
pd.set_option("display.width", 260)
pd.set_option("display.max_colwidth", 40)
for comp in SY.COMPS:
    print(f"\n== {comp} ==")
    print(T[T.compartment == comp].drop(columns="compartment").T.to_string(header=False))
