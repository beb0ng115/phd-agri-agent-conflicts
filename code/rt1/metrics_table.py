"""Classification metrics of every decider on the Trigger reference table (development hours, past-only probe
index, forced decision): accuracy, precision, recall, specificity, F1, balanced accuracy, and AUROC where the
decider gives a score. Positive class = "short of water". Agents: per seed and the mean over three seeds.
Usage: python metrics_table.py <timeseries_dir> <rt1_opt_dir>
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
from sklearn.metrics import roc_auc_score  # noqa: E402

import refs_lib as RL  # noqa: E402
import system as SY  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "metrics_table"
out.mkdir(exist_ok=True)
FE = SY.FEATS
C = RL.build_past(ts)
G = C[C.comp == "trigger"].sort_values("t").reset_index(drop=True)
X, yall = G[FE].values.astype(float), G.dry.values.astype(float)
for c in ("p_gb", "null", "s4", "s8"):
    G[c] = np.nan
for dy in sorted(G.day.unique())[3:]:
    past, te = np.where(G.day.values < dy)[0], np.where(G.day.values == dy)[0]
    if len(np.unique(yall[past])) < 2:
        continue
    tr = G.iloc[past]
    G.loc[te, "p_gb"] = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(X[past], yall[past]).predict_proba(X[te])[:, 1]
    G.loc[te, "null"] = G.hour.iloc[te].map(tr.groupby("hour").dry.mean()).fillna(tr.dry.mean()).values
    mu, sd = X[past].mean(axis=0), X[past].std(axis=0)
    sd[sd == 0] = 1
    order = np.argsort(((((X[te] - mu) / sd)[:, None, :] - ((X[past] - mu) / sd)[None, :, :]) ** 2).sum(axis=2), axis=1)
    G.loc[te, "s4"], G.loc[te, "s8"] = yall[past][order[:, :4]].mean(axis=1), yall[past][order[:, :8]].mean(axis=1)
D = G[G.scored & (G.day_no % 2 == 0)].dropna(subset=["p_gb"]).reset_index(drop=True)
y = D.dry.values.astype(int)
RAW = {}
for f in (root / "past_refs" / "calls.jsonl", root / "cold_start" / "calls.jsonl"):
    for line in open(f):
        r = json.loads(line)
        RAW[r["key"]] = r.get("raw") or ""


def agent(cfg):
    dec, sc = [], []
    for pid in D.pid:
        v, ps = [], []
        for part in ("primary", "ladder0", "ladder1"):
            raw = RAW.get(f"{pid}|{cfg}|revise") if part == "primary" and f"{pid}|{cfg}|revise" in RAW else RAW.get(f"{pid}|{cfg}|{part}")
            m = re.search(r"\{.*\}", raw or "", re.S)
            try:
                o = json.loads(m.group(0))
                x = str(o.get("decision", "")).lower()
                if x in ("water_now", "no_water_now"):
                    v.append(float(x == "water_now"))
                ps.append(float(o.get("p_dry")))
            except Exception:  # noqa: BLE001
                continue
        dec.append(float(np.mean(v) > 0.5) if v else 0.0)
        sc.append(float(np.mean(ps)) if ps else 0.5)
    return np.array(dec), np.array(sc)


def metrics(name, d, score=None):
    d = np.asarray(d).astype(int)
    tp, fp, fn, tn = ((d == 1) & (y == 1)).sum(), ((d == 1) & (y == 0)).sum(), ((d == 0) & (y == 1)).sum(), ((d == 0) & (y == 0)).sum()
    pr, rc, sp = tp / max(tp + fp, 1), tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return {"decider": name, "accuracy": round((tp + tn) / len(y), 3), "precision": round(pr, 3), "recall": round(rc, 3), "specificity": round(sp, 3),
            "F1": round(2 * pr * rc / max(pr + rc, 1e-9), 3), "balanced accuracy": round((rc + sp) / 2, 3),
            "AUROC": round(float(roc_auc_score(y, score)), 3) if score is not None else np.nan, "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}


rows = [metrics("always short", np.ones(len(D))), metrics("null: hour of day (needs labels)", D.null >= 0.5, D.null.values),
        metrics("rule: probes, learned threshold (needs labels)", D.pv == "dry", -D.idx.values), metrics("rule: index < 0.5 (no labels)", D.idx < 0.5, -D.idx.values)]
for label, cfgs in (("agent, nothing from the scale", ["SYS past refs no site labels", "SYS past refs no site labels seed2", "SYS past refs no site labels seed3"]),
                    ("agent, own memory only", ["SYS past refs own memory only"]),
                    ("SYS agent (tools + memory)", ["SYS past refs", "SYS past refs seed2", "SYS past refs seed3"])):
    ms = []
    for i, cfg in enumerate(cfgs):
        d, s = agent(cfg)
        ms.append(metrics(f"{label}, seed {i + 1}", d, s))
    rows += ms
    if len(ms) > 1:
        rows.append({"decider": f"{label}, mean of {len(ms)} seeds", **{k: round(float(np.mean([m[k] for m in ms])), 3) for k in ms[0] if k != "decider"}})
rows += [metrics("k-NN vote, k=4 (needs labels)", D.s4 >= 0.5, D.s4.values), metrics("k-NN vote, k=8 (needs labels)", D.s8 >= 0.5, D.s8.values),
         metrics("learned model (needs labels)", D.p_gb >= 0.5, D.p_gb.values)]
T = pd.DataFrame(rows)
T.to_csv(out / "metrics_table_trigger_dev.csv", index=False)
pd.set_option("display.width", 230)
print(f"Trigger development hours: {len(D)} on {D.day.nunique()} days; short of water on {y.mean():.3f} ({int(y.sum())} hours)")
print(T.to_string(index=False))
