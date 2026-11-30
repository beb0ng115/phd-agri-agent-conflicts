"""How good is each "certainty" number? The agent's own stated probability against the probability computed by
code (online logistic calibration), on the Trigger development hours of the logged run (original probe index).

Certainty numbers compared (all are probabilities that the pot is short of water):
  agent, stated by the primary model             a_p0
  agent, mean stated by the models called        a_pmean
  agent, share of models voting "water"          a_vote
  learned model, raw                             p_gb
  calibrated: agent numbers only                 logistic regression on a_p0, a_pmean, a_vote, refit every morning on past days
  calibrated: learned model only                 the same on p_gb
  calibrated: agent + learned model              the same on all four (the algorithm used in the framework)
Read-outs: accuracy of the decision at 0.5; Brier score and calibration error (5 bins) - is the number honest;
AUROC of the certainty |p - 0.5| for telling right decisions from wrong ones - does it know when it is wrong;
accuracy on the more certain half; cost at d = 0.2 when the 35% least certain hours are asked.
Usage: python confidence_compare.py <rt1_opt_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

root = Path(sys.argv[1])
out = root / "confidence_compare"
out.mkdir(exist_ok=True)
F = pd.read_csv(root / "calibration_iter6.csv")
COLS = {"agent, stated by the primary model": "a_p0", "agent, mean stated by the models called": "a_pmean", "agent, share of models voting water": "a_vote",
        "learned model, raw": "p_gb", "calibrated: agent numbers only": "CAL agent only (p_dry, votes)", "calibrated: learned model only": "CAL model tool only (p_gb)",
        "calibrated: agent + learned model": "CAL agent + model tool"}
D = F[(F.comp == "trigger") & (F.day_no % 2 == 0)].dropna(subset=list(COLS.values())).reset_index(drop=True)
y = D.dry.values.astype(float)
rng = np.random.default_rng(0)
cl = D.day.astype(str).values
u = np.unique(cl)
draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(2000)]


def ece(p):
    edges = np.linspace(0, 1, 6)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return tot


def stats(p):
    dec = (p >= 0.5).astype(float)
    ok = (dec == y).astype(float)
    conf = np.abs(p - 0.5)
    order = np.argsort(-conf, kind="stable")
    half = order[: len(p) // 2]
    n_ask = int(round(0.35 * len(p)))
    jit = conf + 1e-9 * rng.random(len(p))
    ask = np.zeros(len(p), bool)
    ask[np.argsort(jit)[:n_ask]] = True
    cost = np.where(ask, 0.2, 1 - ok)
    return {"accuracy": ok.mean(), "Brier": np.mean((p - y) ** 2), "calibration error": ece(p),
            "knows when wrong (AUROC)": roc_auc_score(ok, conf) if 0 < ok.mean() < 1 else np.nan,
            "accuracy, more certain half": ok[half].mean(), "error left after asking the 35% least certain": (1 - ok[~ask]).mean(), "cost d=0.2, 35% asked": cost.mean()}, cost, ok, conf


rows, costs = [], {}
for name, col in COLS.items():
    s, c, ok, conf = stats(D[col].values.astype(float))
    costs[name] = c
    b = [roc_auc_score(ok[i], conf[i]) for i in draws if 0 < ok[i].mean() < 1]
    s["AUROC interval"] = f"[{np.percentile(b, 2.5):.2f}, {np.percentile(b, 97.5):.2f}]"
    rows.append({"certainty number": name, **{k: (round(float(v), 3) if not isinstance(v, str) else v) for k, v in s.items()}})
T = pd.DataFrame(rows)
ref = costs["calibrated: agent + learned model"]
T["cost minus calibrated agent + model"] = [f"{(costs[n] - ref).mean():+.3f} [{np.percentile([(costs[n] - ref)[i].mean() for i in draws], 2.5):+.3f}, {np.percentile([(costs[n] - ref)[i].mean() for i in draws], 97.5):+.3f}]" for n in COLS]
T.to_csv(out / "confidence_compare_dev.csv", index=False)
pd.set_option("display.width", 250)
print(f"Trigger development hours: {len(D)} on {len(u)} days; short of water on {y.mean():.3f}")
print(T.T.to_string(header=False))
p0 = D.a_p0.values
print("\nwhat the primary agent says, and what happens:")
for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)):
    m = (p0 >= lo) & (p0 < hi)
    if m.any():
        print(f"  says {lo:.1f}-{min(hi, 1):.1f}: {int(m.sum())} hours, short on {y[m].mean():.2f}")
print("most frequent stated values:", pd.Series(np.round(p0, 2)).value_counts().head(8).to_dict())
