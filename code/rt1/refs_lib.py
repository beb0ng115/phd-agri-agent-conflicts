"""Past-only probe references (Pilot D22) and the case table built on them, for reuse by later pilots."""
import numpy as np
import pandas as pd

import system as SY


def past_refs(d, day):
    lo, hi = pd.Timestamp(day) - pd.Timedelta(days=6), pd.Timestamp(day)
    o = d[(d.index.tz_localize(None) >= lo) & (d.index.tz_localize(None) < hi)]
    first = o[o.dflow > 0].groupby(o[o.dflow > 0].index.date).head(1).index
    dry = o.loc[o.index.isin([t - pd.Timedelta("5min") for t in first]), ["p1", "p2", "p3"]].median()
    wet = o.loc[o.index.isin(o.index[(o.dflow > 0)] + pd.Timedelta("30min")) & (o.index.hour >= 12), ["p1", "p2", "p3"]].median()
    return wet.round(2), dry.round(2)


def build_past(ts):
    orig = SY.local_refs
    SY.local_refs = past_refs
    try:
        C = SY.build(ts)
    finally:
        SY.local_refs = orig
    C["pv"] = np.where(C.idx < C.Pt, "dry", "adequate")
    return C
