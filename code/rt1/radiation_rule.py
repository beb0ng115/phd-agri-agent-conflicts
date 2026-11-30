"""Pilot D36 (no LLM): the rule professional greenhouses use, added to the reference table.
Commercial climate computers start an irrigation shot when the radiation sum since the last shot reaches a set
value (see literature/irrigation-practice-agc-and-ai-2026-11-29.md). As a decider for "is the pot short of water
now?": short when the outside radiation received since the last counted shot is at least R. Variants:
  radiation since last shot, R learned online (best balanced accuracy on past days; needs the scale labels)
  radiation since last shot OR more than G hours since the last shot (both learned online)
  radiation today so far (no irrigation information), R learned online
Compared on the Trigger reference table (247 development hours) with the hour-of-day null, the label-free index
rule, the learned model, the k-NN vote and the SYS agent; with and without the four low-irrigation days (D34).
Usage: python radiation_rule.py <timeseries_dir> <rt1_opt_dir>
"""
import json
import sys
import warnings
from pathlib import Path

ARGS = list(sys.argv)
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import refs_lib as RL  # noqa: E402
import system as SY  # noqa: E402
from agc_cases import load  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "radiation_rule"
out.mkdir(exist_ok=True)
d = load(f"{ts}/trigger.csv", f"{ts}/weather.csv")
start = d.index[(d.dflow > 0)]
e = d.rad_out.clip(lower=0).fillna(0) * 300 / 1e6                      # MJ/m2 per 5-minute row
cum = e.cumsum()
C = RL.build_past(ts)
G = C[C.comp == "trigger"].sort_values("t").reset_index(drop=True)
rs = []
for t in G.t:
    prev = start[start < t]
    t0 = prev[-1] if len(prev) else d.index[0]
    rs.append(float(cum.asof(t) - cum.asof(t0)))
G["rad_since"] = rs
QS = np.arange(0.05, 0.96, 0.05)
dec = {k: np.full(len(G), np.nan) for k in ("radiation since last shot", "radiation since last shot or long gap", "radiation today so far")}
for dy in sorted(G.day.unique())[3:]:
    tr, te = G[G.day < dy], G[G.day == dy]
    if tr.dry.nunique() < 2:
        continue
    def best(col):
        return max(((SY.bacc(tr.dry, (tr[col] >= v).astype(int)), v) for v in tr[col].quantile(QS).values))[1]
    R, R2, Gh = best("rad_since"), best("rad"), best("h")
    dec["radiation since last shot"][te.index] = (te.rad_since >= R).astype(float)
    dec["radiation since last shot or long gap"][te.index] = ((te.rad_since >= R) | (te.h >= Gh)).astype(float)
    dec["radiation today so far"][te.index] = (te.rad >= R2).astype(float)
H = json.load(open(Path(__file__).parent / "explorer" / "data.json"))["hours"]
T = pd.DataFrame([{"pid": h["pid"], "short": h["short"], **{k: v["water"] for k, v in h["deciders"].items()}} for h in H]).merge(
    G[["pid", "day", "rad_since"]].assign(**{k: v for k, v in dec.items()}), on="pid")
A = pd.read_csv(root / "label_audit" / "label_audit_hours.csv")[["pid", "shots_day"]]
T = T.merge(A, on="pid")
low = (T.shots_day <= 2).values
y = T.short.astype(float).values
rng = np.random.default_rng(0)
NAMES = {"null_hour": "null: hour of day", "rule_half": "rule: index < 0.5 (no labels)", **{k: "rule: " + k for k in dec}, "model": "learned model", "knn4": "k-NN vote (k=4)", "agent_sys": "SYS agent"}
rows = []
for k, nm in NAMES.items():
    e_ = (T[k].astype(float).values != y).astype(float)
    r = {"decider": nm, "all hours": round(e_.mean(), 3), "without low-irrigation days": round(e_[~low].mean(), 3),
         "missed dry": round(float(((y == 1) & (T[k].astype(float).values == 0)).mean()), 3), "false water": round(float(((y == 0) & (T[k].astype(float).values == 1)).mean()), 3)}
    for lab, m in (("vs null, all", np.ones(len(T), bool)), ("vs null, without", ~low)):
        diff = (e_ - (T.null_hour.astype(float).values != y).astype(float))[m]
        cl = T.day.astype(str).values[m]
        u = np.unique(cl)
        b = [np.concatenate([diff[cl == x] for x in rng.choice(u, len(u))]).mean() for _ in range(3000)]
        r[lab] = f"{diff.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
    rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(out / "d36_radiation_rule_dev.csv", index=False)
pd.set_option("display.width", 230)
print(f"Trigger development hours: {len(T)}; without the four low-irrigation days: {int((~low).sum())}; radiation since last shot, median {T.rad_since.median():.2f} MJ/m2")
print(R.to_string(index=False))
