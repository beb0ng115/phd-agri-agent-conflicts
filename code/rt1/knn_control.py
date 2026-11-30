"""Pilot D28 (no LLM): is the agent more than a vote over the cases it is shown?

The memory of SYS retrieves the 8 past cases closest to the present hour (standardised distance on the seven
features) and shows them to the agent with their scale outcomes, plus the outcome rate of past cases with the
same pair of path verdicts. Controls computed from exactly that retrieval (system.memory_for), no LLM:
  k-NN vote, own compartment, k = 4 / 8 / 16      majority outcome of the retrieved cases (tie -> short)
  k-NN vote, both compartments, k = 8             the memory SYS itself uses
  same-verdict rate                               majority outcome of past cases with the same two path verdicts
Compared with the agents of Pilots D26-D27 (SYS; own memory only; nothing from the scale), the learned model and
the hour-of-day null. Trigger development hours, past-only probe index.
Usage: python knn_control.py <timeseries_dir> <rt1_opt_dir>
"""
import json
import re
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

import refs_lib as RL  # noqa: E402
import system as SY  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "knn_control"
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
cases = {c.pid: c for c in C[(C.comp == "trigger") & C.scored & (C.day_no % 2 == 0)].itertuples()}
RAW = {}
for f in (root / "past_refs" / "calls.jsonl", root / "cold_start" / "calls.jsonl"):
    for line in open(f):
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
        return float(np.nanmean(v) > 0.5)
    return np.array([one(p) for p in D.pid])


def knn(mode, k):
    v, s = [], []
    for pid in D.pid:
        nn, stat = SY.memory_for(C, cases[pid], mode, k=k)
        v.append(float(nn.dry.mean() >= 0.5) if nn is not None and len(nn) else np.nan)
        s.append(float(stat[1] >= 0.5) if stat is not None and np.isfinite(stat[1]) else np.nan)
    return np.array(v), np.array(s)


y = D.dry.values.astype(float)
DEC = {"SYS agent (tools + memory, seed 1)": forced("SYS past refs"), "agent, own memory only": forced("SYS past refs own memory only"),
       "agent, nothing from the scale": forced("SYS past refs no site labels")}
for k in (4, 8, 16):
    DEC[f"k-NN vote, own compartment, k={k}"], st = knn("self", k)
    if k == 8:
        DEC["same-verdict rate, own compartment"] = st
DEC["k-NN vote, both compartments, k=8"], _ = knn("both", 8)
DEC["learned model"] = (D.p_gb >= 0.5).astype(float).values
DEC["null: hour of day"] = D.null.values
fb = DEC["learned model"]
for k in list(DEC):
    DEC[k] = np.where(np.isfinite(DEC[k]), DEC[k], fb)                # no memory yet -> learned model
rng = np.random.default_rng(0)
cl = D.day.astype(str).values
u = np.unique(cl)
draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]


def ci(x):
    b = [x[i].mean() for i in draws]
    return f"{x.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"


ref, own = DEC["SYS agent (tools + memory, seed 1)"], DEC["agent, own memory only"]
rows = []
for k, d in DEC.items():
    e = (d != y).astype(float)
    rows.append({"decider": k, "error": round(e.mean(), 3), "missed dry": round(float(((y == 1) & (d == 0)).mean()), 3), "false water": round(float(((y == 0) & (d == 1)).mean()), 3),
                 "minus SYS agent": ci(e - (ref != y)), "minus agent, own memory only": ci(e - (own != y)),
                 "same decision as agent, own memory only": round(float((d == own).mean()), 3)})
T = pd.DataFrame(rows)
T.to_csv(out / "d28_knn_control_dev.csv", index=False)
pd.set_option("display.width", 250)
print(f"Trigger development hours: {len(D)} on {len(u)} days")
print(T.to_string(index=False))
kn = DEC["k-NN vote, own compartment, k=8"]
m = kn != own
print(f"\nagent (own memory only) and k-NN (k=8) differ on {m.mean():.3f} of hours ({int(m.sum())}); on those the agent is right on {(own[m] == y[m]).mean():.3f}")
mix = np.mean([(D.dry.values[i] == 1) for i in range(len(D))])
print(f"share short {mix:.3f}")
