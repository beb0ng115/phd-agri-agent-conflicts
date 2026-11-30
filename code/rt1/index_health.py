"""Health of the probe index (wet / dry reference values) per compartment: is the normalisation degenerate?
The index of a probe is (reading - dry ref) / max(wet ref - dry ref, 1e-6); the case index is the mean of 3 probes.
Reported for the case table as used in the log (references from days before and after): the spread of the index,
the share of hours with |index| > 5, and the span (wet - dry) of each probe's references.
Usage: python index_health.py <timeseries_dir> <rt1_opt_dir>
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

import system as SY  # noqa: E402

C = SY.build(ARGS[1])
out = Path(ARGS[2]) / "past_refs"
rows = []
for comp, G in C.groupby("comp"):
    S = G[G.scored]
    span = pd.DataFrame([{p: r.refs[0][p] - r.refs[1][p] for p in ("p1", "p2", "p3")} for r in S.itertuples()])
    q = S.idx.quantile([0.01, 0.25, 0.5, 0.75, 0.99]).round(2).tolist()
    rows.append({"compartment": comp, "scored hours": len(S), "index quantiles 1/25/50/75/99%": q, "share |index| > 5": round(float((S.idx.abs() > 5).mean()), 3),
                 "days with |index| > 5": int(S[S.idx.abs() > 5].day.nunique()), "development days among them": int(S[(S.idx.abs() > 5) & (S.day_no % 2 == 0)].day.nunique()),
                 "span wet-dry, median per probe": span.median().round(2).tolist(), "share of hours with a span <= 0.2 on some probe": round(float((span.min(axis=1) <= 0.2).mean()), 3),
                 "share with a span <= 0 on some probe": round(float((span.min(axis=1) <= 0).mean()), 3),
                 "share with a missing reference": round(float(span.isna().any(axis=1).mean()), 3)})
T = pd.DataFrame(rows)
T.to_csv(out / "d22_index_health.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 60)
print(T.T.to_string(header=False))
