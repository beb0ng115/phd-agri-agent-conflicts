"""Pilot D30 (no new LLM calls): the label-free agent as a prior that the first weighings correct.

Pilot D29: with fewer than about one weighed hour per day the agent that uses nothing from the scale (0.300) beats
the nearest-neighbour vote; with more labels the vote wins. Combination rules, fixed before the run:
  prior w     the agent's label-free decision (Pilot D27, seed 1) counts as w extra neighbours in the k=4 vote
              (w = 1, 2, 4); tie -> short
  switch N    the agent decides until N labelled hours exist, then the vote (N = 20, 40)
Controls: agent alone; vote alone; a placebo prior that always says "short" with the same weight (is the gain
information from the agent, or just damping of a small sample?).
Trigger development hours, past-only probe index; labels thinned to m weighed hours per day, 30 draws per budget.
Usage: python prior_plus_labels.py <timeseries_dir> <rt1_opt_dir>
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

import refs_lib as RL  # noqa: E402
import system as SY  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "prior_plus_labels"
out.mkdir(exist_ok=True)
FE, DRAWS, K = SY.FEATS, 30, 4
C = RL.build_past(ts)
G = C[C.comp == "trigger"].sort_values("t").reset_index(drop=True)
days = sorted(G.day.unique())
X, yall = G[FE].values.astype(float), G.dry.values.astype(float)
test = G.index[G.scored & (G.day_no % 2 == 0) & (G.day_no >= 5)].values
RAW = {}
for line in open(root / "cold_start" / "calls.jsonl"):
    r = json.loads(line)
    RAW[r["key"]] = r.get("raw") or ""


def agent(pid, cfg="SYS past refs no site labels"):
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


A = np.full(len(G), np.nan)
A[test] = [agent(p) for p in G.pid.values[test]]
ARMS = ["agent alone", "vote alone", "prior w=1", "prior w=2", "prior w=4", "placebo prior w=2", "switch N=20", "switch N=40"]
rng = np.random.default_rng(0)


def run(mask):
    e = {a: np.full(len(G), np.nan) for a in ARMS}
    for dy in sorted(G.day[test].unique()):
        past = np.where((G.day.values < dy) & mask)[0]
        te = np.where(G.day.values == dy)[0]
        te = te[np.isin(te, test)]
        allpast = np.where(G.day.values < dy)[0]
        mu, sd = X[allpast].mean(axis=0), X[allpast].std(axis=0)
        sd[sd == 0] = 1
        if len(past):
            dist = ((((X[te] - mu) / sd)[:, None, :] - ((X[past] - mu) / sd)[None, :, :]) ** 2).sum(axis=2)
            nb = yall[past][np.argsort(dist, axis=1)[:, :K]]
            s, n = nb.sum(axis=1), nb.shape[1]
        else:
            s, n = np.zeros(len(te)), 0
        a = A[te]
        dec = {"agent alone": a, "vote alone": (s / n >= 0.5).astype(float) if n else np.ones(len(te))}
        for w in (1, 2, 4):
            dec[f"prior w={w}"] = ((s + w * a) / (n + w) >= 0.5).astype(float)
        dec["placebo prior w=2"] = ((s + 2) / (n + 2) >= 0.5).astype(float)
        for N in (20, 40):
            dec[f"switch N={N}"] = dec["vote alone"] if len(past) >= N else a
        for k, d in dec.items():
            e[k][te] = (d != yall[te]).astype(float)
    return {k: v[test] for k, v in e.items()}


cl = G.day.astype(str).values[test]
u = np.unique(cl)
draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]


def ci(x):
    b = [x[i].mean() for i in draws]
    return f"{x.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"


rows = []
for m in (0.25, 0.5, 1, 2, 3, 5, "all"):
    runs = []
    for _ in range(1 if m == "all" else DRAWS):
        mask = np.ones(len(G), bool)
        if m != "all":
            mask[:] = False
            for dy in days:
                ix = np.where(G.day.values == dy)[0]
                n = int(m) if m >= 1 else int(rng.random() < m)
                if n:
                    mask[rng.choice(ix, min(n, len(ix)), replace=False)] = True
        runs.append(run(mask))
    per = {a: np.mean([x[a] for x in runs], axis=0) for a in ARMS}
    r = {"weighed hours per day": m}
    for a in ARMS:
        r[a] = round(float(per[a].mean()), 3)
    best = min(per["agent alone"].mean(), per["vote alone"].mean())
    r["prior w=2 minus agent alone"] = ci(per["prior w=2"] - per["agent alone"])
    r["prior w=2 minus vote alone"] = ci(per["prior w=2"] - per["vote alone"])
    r["prior w=2 minus placebo prior"] = ci(per["prior w=2"] - per["placebo prior w=2"])
    r["prior w=2 minus the better of the two alone"] = round(float(per["prior w=2"].mean() - best), 3)
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(out / "d30_prior_plus_labels_dev.csv", index=False)
pd.set_option("display.width", 250)
print(f"Trigger development hours: {len(test)} on {len(u)} days")
print(T.T.to_string(header=False))
