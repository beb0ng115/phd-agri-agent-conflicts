"""Pilot D24 (no LLM): a "definition of ready" for a data source. A probe is accepted on the first 5 days of the
season, without labels, if it responds to irrigation; does that test tell which probes are useful later?

Acceptance metrics per probe, first 5 days with irrigation:
  span           median reading 30 min after a shot (from noon) minus median reading 5 min before the first shot
                 of the day (the reference rule of the pipeline); accepted if span >= 0.3 points
  response rate  share of shot starts after which the reading is more than 0.1 points higher 30 min later
Usefulness later (compartments with a scale, development days, online): for each probe alone, the reading
standardised on the 6 days before; AUROC for "short of water" (lower reading = drier) and the error of a
one-probe rule (threshold learned online) against the hour-of-day null. Also: does acceptance persist
(share of later days on which the 5-day span is still >= 0.3)?
Second check (needs the scale): rank correlation of the probe with the pot weight in the first 5 days, levels and hourly changes.
The four compartments without a scale get the acceptance metrics only.
Usage: python sensor_acceptance.py <timeseries_dir> <rt1_opt_dir>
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
from sklearn.metrics import roc_auc_score  # noqa: E402

import system as SY  # noqa: E402
from agc_cases import load  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "sensor_acceptance"
out.mkdir(exist_ok=True)
P, FLOOR = ["p1", "p2", "p3"], 0.3


def span_of(o):
    sh = o[o.dflow > 0]
    first = sh.groupby(sh.index.date).head(1).index
    dry = o.loc[o.index.isin([t - pd.Timedelta("5min") for t in first]), P].median()
    wet = o.loc[o.index.isin(sh.index + pd.Timedelta("30min")) & (o.index.hour >= 12), P].median()
    return wet - dry


def response(o):
    start = o.index[(o.dflow > 0) & (o.dflow.shift(1).fillna(0) == 0)]
    r = {}
    for p in P:
        a = o[p].reindex(start + pd.Timedelta("30min")).values - o[p].reindex(start - pd.Timedelta("5min")).values
        a = a[np.isfinite(a)]
        r[p] = float((a > 0.1).mean()) if len(a) else np.nan
    return r, len(start)


C = SY.build(ts)
rows = []
for comp in ("trigger", "agrifusion", "ideas", "mugrow", "tomatonuts", "reference"):
    try:
        d = load(f"{ts}/{comp}.csv", f"{ts}/weather.csv")
    except Exception as e:  # noqa: BLE001
        print(f"{comp}: not loaded ({str(e)[:80]})")
        continue
    d = d.loc[SY.COMPS[comp]["start"]:] if comp in SY.COMPS else d
    days = [x for x in sorted(set(d.index.date)) if (d.loc[str(x)].dflow > 0).any()]
    if len(days) < 6:
        print(f"{comp}: fewer than 6 days with irrigation")
        continue
    o = d.loc[str(days[0]):str(days[4])]
    sp, (rr, nshots) = span_of(o), response(o)
    later = [span_of(d.loc[str(days[i - 5]):str(days[i - 1])]) for i in range(10, len(days), 5)]
    G = C[(C.comp == comp) & C.scored].sort_values("t") if comp in SY.COMPS else None
    for p in P:
        r = {"compartment": comp, "probe": p, "shots in the first 5 days": nshots, "span, first 5 days": round(float(sp[p]), 2), "response rate": round(rr[p], 2),
             "accepted (span >= 0.3)": bool(sp[p] >= FLOOR), "later 5-day windows with span >= 0.3": f"{sum(float(x[p]) >= FLOOR for x in later)} of {len(later)}"}
        if G is not None:
            # second check, needs the scale: does the probe move with the weighed pot in the first 5 days?
            m5 = o[[p, "mass"]].dropna()
            hr = m5.resample("1h").mean().dropna()
            r["first 5 days: Spearman probe vs pot weight (5 min)"] = round(float(m5[p].corr(m5["mass"], method="spearman")), 2)
            r["same, hourly changes"] = round(float(hr[p].diff().corr(hr["mass"].diff(), method="spearman")), 2)
            z = []
            for c in G.itertuples():
                w = d[(d.index.tz_localize(None) >= pd.Timestamp(c.day) - pd.Timedelta(days=6)) & (d.index.tz_localize(None) < pd.Timestamp(c.day))][p]
                z.append((c.win[p].iloc[-1] - w.mean()) / w.std() if w.std() > 0 else np.nan)
            H = G.assign(z=z).dropna(subset=["z"]).reset_index(drop=True)
            rule, null = np.full(len(H), np.nan), np.full(len(H), np.nan)
            for dy in sorted(H.day.unique())[3:]:
                tr, te = H[H.day < dy], H[H.day == dy]
                if tr.dry.nunique() < 2:
                    continue
                th = max(((SY.bacc(tr.dry, (tr.z < t_).astype(int)), t_) for t_ in tr.z.quantile(np.arange(0.05, 0.96, 0.05)).values))[1]
                rule[te.index] = (te.z < th).astype(float)
                null[te.index] = (te.hour.map(tr.groupby("hour").dry.mean()).fillna(tr.dry.mean()) >= 0.5).astype(float).values
            D = H[(H.day_no % 2 == 0) & np.isfinite(rule)]
            e, n0 = (rule[D.index] != D.dry.values).astype(float), (null[D.index] != D.dry.values).astype(float)
            rng = np.random.default_rng(0)
            cl = D.day.astype(str).values
            u = np.unique(cl)
            b = [np.concatenate([(e - n0)[cl == k] for k in rng.choice(u, len(u))]).mean() for _ in range(3000)]
            r.update({"n": len(D), "AUROC (lower reading = short)": round(float(roc_auc_score(D.dry, -D.z)), 3), "one-probe rule error": round(e.mean(), 3),
                      "hour-of-day null": round(n0.mean(), 3), "rule minus null": f"{(e - n0).mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"})
        rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(out / "d24_sensor_acceptance.csv", index=False)
pd.set_option("display.width", 260)
print(T.fillna("").to_string(index=False))
