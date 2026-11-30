"""Pilot D8 (no LLM): active testing — with only N weighings, which hours should be weighed to know the advisor's error?

Source practice: active testing / label-efficient evaluation (Berrada et al., NeurIPS 2025, arXiv 2508.09093;
warning that selection methods can lose to random: Hu et al., TOSEM, Jan 2025). Ranks from memory.
Farm analogue: the scale (or a person lifting the pot) is the scarce label. Pool = the development hours of one
compartment. A selector picks N hours to label; from those labels we estimate the error rate of a decider and
compare with its true error on the whole pool (known here because all hours were weighed).
Deciders evaluated: the learned model, and the SYS agent (majority decision).
Selectors: random; stratified by hour of day; surrogate importance sampling (sampling probability proportional to
the surrogate's expected error for that hour, with inverse-probability weighting). The surrogate is the learned
model's probability: expected error = P(model disagrees with the decider's decision).
Reported: mean absolute error and RMSE of the estimated error rate over 2,000 repetitions, N = 10, 20, 40, 80.
Usage: python active_testing.py <rt1_opt_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
F = pd.read_csv(root / "calibration_iter6.csv")
D = F[(F.day_no % 2 == 0)].dropna(subset=["p_gb"]).copy()
D["gb_dec"] = (D.p_gb >= 0.5).astype(float)
D["sys_dec"] = (D.a_vote > 0.5).astype(float)
rng = np.random.default_rng(0)
rows = []
for comp, G in D.groupby("comp"):
    G = G.reset_index(drop=True)
    y, p, hour = G.dry.values, G.p_gb.values, G.hour.values
    for dname, dec in (("learned model", G.gb_dec.values), ("SYS agent", G.sys_dec.values)):
        e = (dec != y).astype(float)
        truth = e.mean()
        q = np.where(dec == 1, 1 - p, p)                 # surrogate: probability that the decision is wrong
        q = np.clip(q, 0.05, 0.95)
        pi = q / q.sum()
        M = len(G)
        hs = np.unique(hour)
        for N in (10, 20, 40, 80):
            est = {"random": [], "stratified by hour": [], "surrogate importance sampling": []}
            for _ in range(2000):
                idx = rng.choice(M, N, replace=False)
                est["random"].append(e[idx].mean())
                # stratified: equal allocation over hours, weighted by the share of each hour
                per = max(1, N // len(hs))
                tot, w = 0.0, 0.0
                for h in hs:
                    ih = np.where(hour == h)[0]
                    take = rng.choice(ih, min(per, len(ih)), replace=False)
                    tot += e[take].mean() * len(ih)
                    w += len(ih)
                est["stratified by hour"].append(tot / w)
                idx = rng.choice(M, N, replace=True, p=pi)
                est["surrogate importance sampling"].append(np.mean(e[idx] / (M * pi[idx])))
            for k, v in est.items():
                v = np.array(v)
                rows.append({"compartment": comp, "decider": dname, "true error": round(truth, 3), "N": N, "selector": k,
                             "mean abs error of the estimate": round(np.abs(v - truth).mean(), 4), "RMSE": round(np.sqrt(((v - truth) ** 2).mean()), 4),
                             "bias": round(v.mean() - truth, 4)})
T = pd.DataFrame(rows)
T.to_csv(root / "active_testing" / "d8_active_testing_dev.csv", index=False)
pd.set_option("display.width", 220)
S = T.pivot_table(index=["decider", "compartment", "true error", "N"], columns="selector", values="mean abs error of the estimate")
print(S.to_string())
A = T.groupby(["decider", "N", "selector"])["mean abs error of the estimate"].mean().unstack()
A["surrogate vs random"] = (A["surrogate importance sampling"] / A["random"] - 1).round(3)
A["stratified vs random"] = (A["stratified by hour"] / A["random"] - 1).round(3)
print("\naverage over the two compartments (relative change against random):")
print(A.round(4).to_string())
print("\nbias of the surrogate estimator (mean over settings):", round(T[T.selector == "surrogate importance sampling"].bias.mean(), 4))
