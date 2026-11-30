"""Our decide-calibrate-ask loop on the published benchmark of An et al. (2026), Applied Sciences 16, 11585:
a conflict-gated decision framework for daily irrigation adjustment (tomato greenhouse, 307 decision days).
Their reproducibility package gives the derived daily table and every reported number, so a published figure can
be compared with ours on the same days, labels and metric.

Task (theirs): predict the direction of tomorrow's irrigation-volume change (0 decrease, 1 maintain, 2 increase)
from 19 features of the previous days; a gate may defer a day to a person at price d.
Cost (theirs) = (1 - coverage) x d + coverage x (1 - accuracy on covered days).
Split (theirs, frozen chronological): 184 train, 61 validation, 62 test days.

PROTOCOL FIXED BEFORE THE TEST DAYS ARE SCORED (stage 'val' writes it to a file that is committed first):
  deciders, fitted on the training days only: gradient boosting (100 trees, depth 2); logistic regression on
  standardised features; nearest-neighbour vote k = 4 and k = 8 on standardised features; the mean of the
  three probability vectors (GB, logistic, k-NN 8). No LLM.
  ask rule: defer when the largest class probability is below a threshold; the threshold and the decider are the
  pair with the lowest VALIDATION cost at the given d (thresholds 0.34 ... 0.95 in steps of 0.01, and "never").
  primary comparison: test cost at d = 0.35 against the published 0.2565 (their conflict gate) and 0.2742
  (their always-acting, validation-selected agent). Secondary: d = 0.20 against their best gate (0.1742) and
  never-ask test accuracy against their best single agent (0.7258).
  nulls, reported alongside: majority class of the training days; "same direction as yesterday" and "opposite
  direction to yesterday" (yesterday's direction is known on the decision day).
  one scoring run on the test days; intervals: block bootstrap over test days (blocks of 5 days), 5,000 draws.
Usage: python an2026_benchmark.py <package_dir> <out_dir> val|test
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

pkg, out, stage = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
D = pd.read_csv(pkg / "data" / "daily_features.csv", encoding="utf-8-sig")
FE = list(D.columns[D.columns.get_loc("moisture_prev"):D.columns.get_loc("flow_roll3") + 1])
assert len(FE) == 19, len(FE)
y = D.deadband_label.values.astype(int)
tr, va, te = (D.split == "train").values, (D.split == "val").values, (D.split == "test").values
X = D[FE].values.astype(float)
sc = StandardScaler().fit(X[tr])
Z = sc.transform(X)


def knn_proba(k, fit_idx, q_idx):
    d = ((Z[q_idx][:, None, :] - Z[fit_idx][None, :, :]) ** 2).sum(axis=2)
    nb = y[fit_idx][np.argsort(d, axis=1)[:, :k]]
    return np.stack([(nb == c).mean(axis=1) for c in (0, 1, 2)], axis=1)


def probas(fit_mask):
    fit_idx = np.where(fit_mask)[0]
    allidx = np.arange(len(D))
    gb = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(X[fit_idx], y[fit_idx])
    lr = LogisticRegression(max_iter=2000).fit(Z[fit_idx], y[fit_idx])

    def full(m, A):
        p = np.zeros((len(D), 3))
        p[:, m.classes_] = m.predict_proba(A)
        return p
    P = {"gradient boosting": full(gb, X), "logistic regression": full(lr, Z), "k-NN k=4": knn_proba(4, fit_idx, allidx), "k-NN k=8": knn_proba(8, fit_idx, allidx)}
    P["mean of GB, logistic, k-NN 8"] = (P["gradient boosting"] + P["logistic regression"] + P["k-NN k=8"]) / 3
    return P


def cost(p, idx, thr, d):
    conf, dec = p[idx].max(axis=1), p[idx].argmax(axis=1)
    ask = conf < thr
    return np.where(ask, d, (dec != y[idx]).astype(float)), ask


THR = [0.0] + [round(v, 2) for v in np.arange(0.34, 0.951, 0.01)]
P = probas(tr)
cfg_file = out / "an2026_frozen_protocol.json"
if stage == "val":
    idx = np.where(va)[0]
    cfg = {"fit": "training days only", "choices": {}}
    print(f"validation days {len(idx)}; class counts {np.bincount(y[idx], minlength=3).tolist()}")
    for name, p in P.items():
        print(f"  {name}: validation accuracy (never ask) {(p[idx].argmax(axis=1) == y[idx]).mean():.4f}")
    for d in (0.20, 0.35, 0.50):
        best = min(((cost(p, idx, t, d)[0].mean(), name, t) for name, p in P.items() for t in THR), key=lambda r: (round(r[0], 6), r[2]))
        cfg["choices"][str(d)] = {"decider": best[1], "threshold": best[2], "validation cost": round(float(best[0]), 4)}
        print(f"d = {d}: chosen {best[1]}, ask below {best[2]} (validation cost {best[0]:.4f})")
    best_acc = max(((p[idx].argmax(axis=1) == y[idx]).mean(), name) for name, p in P.items())
    cfg["never_ask_decider"] = best_acc[1]
    cfg_file.write_text(json.dumps(cfg, indent=1))
    print("never-ask decider:", best_acc[1], "| protocol written to", cfg_file.name)
else:
    cfg = json.loads(cfg_file.read_text())
    idx = np.where(te)[0]
    rng = np.random.default_rng(0)
    nb = int(np.ceil(len(idx) / 5))
    blocks = [np.arange(i * 5, min((i + 1) * 5, len(idx))) for i in range(nb)]
    draws = [np.concatenate([blocks[j] for j in rng.integers(0, nb, nb)]) for _ in range(5000)]

    def ci(v):
        b = [v[i].mean() for i in draws]
        return f"[{np.percentile(b, 2.5):.4f}, {np.percentile(b, 97.5):.4f}]"
    PUB = {"0.2": ("best published gate (MSP)", 0.1742), "0.35": ("published conflict gate", 0.2565), "0.5": ("best published gate (Jousselme)", 0.3387)}
    rows = []
    print(f"test days {len(idx)}; class counts {np.bincount(y[idx], minlength=3).tolist()}")
    p = P[cfg["never_ask_decider"]]
    acc = (p[idx].argmax(axis=1) == y[idx]).astype(float)
    print(f"never ask, {cfg['never_ask_decider']}: test accuracy {acc.mean():.4f} {ci(acc)} | published best single agent 0.7258, always-acting cost 0.2742")
    for name, pp in P.items():
        rows.append({"row": "accuracy, never ask", "decider": name, "test": round(float((pp[idx].argmax(axis=1) == y[idx]).mean()), 4)})
    lab = y[idx]
    prev = np.sign(D.flow_prev.values - D.flow_prev.shift(1).values)          # yesterday's direction of change, known today
    same = np.where(prev > 0, 2, np.where(prev < 0, 0, 1))[idx]
    for nm, dec in (("null: majority class of training days", np.full(len(idx), np.bincount(y[tr]).argmax())), ("null: same direction as yesterday", same), ("null: opposite direction to yesterday", 2 - same)):
        a = (dec == lab).astype(float)
        rows.append({"row": "accuracy, never ask", "decider": nm, "test": round(float(a.mean()), 4)})
        print(f"{nm}: test accuracy {a.mean():.4f} {ci(a)}")
    for d, ch in cfg["choices"].items():
        c, ask = cost(P[ch["decider"]], idx, ch["threshold"], float(d))
        never = cost(P[ch["decider"]], idx, 0.0, float(d))[0]
        cov = 1 - ask.mean()
        acc_cov = 1 - c[~ask].mean() if (~ask).any() else float("nan")
        pub = PUB.get(str(float(d)).rstrip("0").rstrip(".") if False else d, PUB.get(d))
        pn, pv = PUB[{"0.2": "0.2", "0.35": "0.35", "0.5": "0.5"}[str(float(d))]]
        b = [(c - never)[i].mean() for i in draws]
        print(f"d = {d}: {ch['decider']}, ask below {ch['threshold']}: test cost {c.mean():.4f} {ci(c)}; coverage {cov:.3f}; accuracy on covered days {acc_cov:.4f}; "
              f"same decider never asking {never.mean():.4f}; difference {(c - never).mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}] | {pn}: {pv}")
        rows.append({"row": f"cost at d={d}", "decider": f"{ch['decider']}, ask below {ch['threshold']}", "test": round(float(c.mean()), 4), "coverage": round(float(cov), 3),
                     "accuracy on covered": round(float(acc_cov), 4), "published": pv, "published what": pn})
    pd.DataFrame(rows).to_csv(out / "an2026_test_results.csv", index=False)
