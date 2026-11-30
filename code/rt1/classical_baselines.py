"""Pilots D38 and D39 (no LLM calls): textbook and published baselines for the certainty-and-ask layer.

Same rows for every arm: compartment Trigger, the logged run of calibration_iter6.csv (original probe index; the
run on which the calibrated ask policy was pre-registered). Every probability is computed online: on each day,
models are fitted on the past days only (both day parities, as in the framework), and only development days
(even day numbers) are scored. Ask thresholds are chosen on past days only, by the cost of each past day under
that threshold, exactly as for our band. Cost per hour = 1 if wrong, d if asked (the person is assumed right).

D38 - prediction with expert advice and selective prediction, over the same four parties our calibration uses
      (agent stated p, agent mean p over models, agent vote share, learned model p_gb):
  ours                 online logistic regression on the four + ask band chosen on past days by cost
  mean of four         plain average + same band rule
  Hedge (eta 0.15/1)   exponential weights on cumulative log loss (Cesa-Bianchi & Lugosi 2006); eta 0.15 is
                       the textbook sqrt(8 ln N / T) for N = 4, T ~ 500; eta 1 is close to follow-the-leader
  follow the leader    the single party with the lowest past log loss
  raw model / raw agent no aggregation
  ask rules on top of a probability: learned band (as ours); Chow's rule (ask if min(p, 1-p) > d, no tuning);
  split conformal at alpha 0.1 / 0.2 (calibration = past hours; for two classes the prediction set has two
  labels exactly when min(p, 1-p) is above a quantile, i.e. a band chosen for coverage, not for cost);
  learning to defer (a rejector: logistic regression predicting "our decision is wrong" from the inputs, the
  margin and the two disagreement flags; ask if the predicted error > d); random asks at our ask rate.
D39 - the conflict gate of An et al. (Applied Sciences 2026) ported to Trigger, with their code's agent forms:
  Rule agent        probe index against the learned threshold Pt; confidence 0.5 + 0.4 * min(1, distance / IQR)
  Experience agent  k-NN, k = 10, on standardised features of past hours; confidence 0.5 + 0.4 * share agreeing
  Data agent        logistic regression on standardised features
  Decision = majority of the three; belief masses by their bpa() reduced to two classes; gate score = 1 - mean
  pairwise Dempster conflict K; threshold chosen on past days by cost with their best_th (min coverage 0.03).
  Their other gates on the same ensemble: max mean probability (MSP), entropy, variation ratio, learning to
  defer, random. Variant: our LLM agent added as a fourth agent.
Controls written before the run: our policy (calibrated agent + model, learned band), never asking, random asks.
Usage: python classical_baselines.py <rt1_opt_dir>
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
root = Path(sys.argv[1])
out = root / "classical_baselines"
out.mkdir(exist_ok=True)
FEATS = ["hour", "idx", "h", "rad", "drain", "irr", "dprobe"]
PARTIES = ["a_p0", "a_pmean", "a_vote", "p_gb"]
HS = np.round(np.arange(0, 0.5, 0.05), 2)
DS = (0.2, 0.35)
MIN_DAYS = 4

F = pd.read_csv(root / "calibration_iter6.csv")
F = F[F.comp == "trigger"].dropna(subset=PARTIES).sort_values("t").reset_index(drop=True)
F["day"] = F.day.astype(str)
y = F.dry.values.astype(int)
days = sorted(F.day.unique())
dev = (F.day_no % 2 == 0).values
clip = lambda p: np.clip(p, 0.01, 0.99)  # noqa: E731
ll = lambda p, yy: -(yy * np.log(clip(p)) + (1 - yy) * np.log(1 - clip(p)))  # noqa: E731

# ------------------------------------------------------------------ online probabilities
P = {k: np.full(len(F), np.nan) for k in ("ours", "calibrated model only", "calibrated agent only", "mean of four", "Hedge eta 0.15", "Hedge eta 1", "follow the leader",
                                          "raw model p_gb", "raw agent stated p", "An: Rule", "An: Experience", "An: Data")}
X = F[FEATS].values.astype(float)
for dy in days:
    tr = np.where(F.day.values < dy)[0]
    te = np.where(F.day.values == dy)[0]
    if F.day.iloc[tr].nunique() < MIN_DAYS if len(tr) else True:
        continue
    if len(np.unique(y[tr])) < 2:
        continue
    A = F[PARTIES].values.astype(float)
    m = LogisticRegression(max_iter=1000).fit(A[tr], y[tr])
    P["ours"][te] = m.predict_proba(A[te])[:, 1]
    P["calibrated model only"][te] = LogisticRegression(max_iter=1000).fit(A[tr][:, 3:], y[tr]).predict_proba(A[te][:, 3:])[:, 1]
    P["calibrated agent only"][te] = LogisticRegression(max_iter=1000).fit(A[tr][:, :3], y[tr]).predict_proba(A[te][:, :3])[:, 1]
    P["mean of four"][te] = A[te].mean(axis=1)
    L = np.array([ll(A[tr, j], y[tr]).sum() for j in range(4)])
    for eta, nm in ((0.15, "Hedge eta 0.15"), (1.0, "Hedge eta 1")):
        w = np.exp(-eta * (L - L.min()))
        w /= w.sum()
        P[nm][te] = A[te] @ w
    P["follow the leader"][te] = A[te, int(np.argmin(L))]
    P["raw model p_gb"][te] = A[te, 3]
    P["raw agent stated p"][te] = A[te, 0]
    # An et al. agents, ported
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    Z = (X - mu) / sd
    pt = F.Pt.values[te]
    iqr = np.subtract(*np.percentile(F.idx.values[tr], [75, 25])) + 1e-9
    conf = 0.5 + 0.4 * np.minimum(1.0, np.abs(F.idx.values[te] - pt) / iqr)
    rule_dry = F.idx.values[te] < pt
    P["An: Rule"][te] = np.where(rule_dry, conf, 1 - conf)
    dist = ((Z[te][:, None, :] - Z[tr][None, :, :]) ** 2).sum(axis=2)
    nn = np.argsort(dist, axis=1)[:, :10]
    share = y[tr][nn].mean(axis=1)
    ce = share >= 0.5
    confE = 0.5 + 0.4 * np.where(ce, share, 1 - share)
    P["An: Experience"][te] = np.where(ce, confE, 1 - confE)
    P["An: Data"][te] = LogisticRegression(max_iter=2000, C=1e3).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
P["An: LLM agent"] = F.a_pmean.values.astype(float)

ok_rows = np.all([np.isfinite(P[k]) for k in P], axis=0)
S = dev & ok_rows  # scored rows
print(f"Trigger development hours scored: {S.sum()} on {F.day[S].nunique()} days; short of water on {y[S].mean():.3f}")


# ------------------------------------------------------------------ ask rules, all tuned on past days only
def band_asks(p, d):
    """Our rule: ask when |p - 0.5| < h, h chosen each morning on past hours by cost."""
    ask = np.zeros(len(F), bool)
    for dy in days:
        te = np.where((F.day.values == dy) & np.isfinite(p))[0]
        tr = np.where((F.day.values < dy) & np.isfinite(p))[0]
        if not len(te):
            continue
        if not len(tr):
            ask[te] = True
            continue
        cost = lambda h: np.where(np.abs(p[tr] - 0.5) < h, d, ((p[tr] >= 0.5) != y[tr]).astype(float)).mean()  # noqa: E731
        h = min(HS, key=cost)
        ask[te] = np.abs(p[te] - 0.5) < h
    return ask


def chow_asks(p, d):
    return np.minimum(p, 1 - p) > d


def conformal_asks(p, alpha):
    ask = np.zeros(len(F), bool)
    for dy in days:
        te = np.where((F.day.values == dy) & np.isfinite(p))[0]
        tr = np.where((F.day.values < dy) & np.isfinite(p))[0]
        if not len(te):
            continue
        if len(tr) < 10:
            ask[te] = True
            continue
        s = 1 - np.where(y[tr] == 1, p[tr], 1 - p[tr])
        n = len(s)
        q = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
        both = (1 - p[te] <= q) & (p[te] <= q)
        empty = (1 - p[te] > q) & (p[te] > q)
        ask[te] = both | empty
    return ask


def ltd_asks(p, d):
    """Learning to defer: a rejector trained online on past hours to predict that the decision of p is wrong."""
    A = F[PARTIES].values.astype(float)
    M = np.column_stack([A, np.abs(p - 0.5), (F.a_vote.values > 0.5) != (F.p_gb.values >= 0.5), F.pvd.values != F.wvd.values]).astype(float)
    err = ((p >= 0.5) != y).astype(int)
    ask = np.zeros(len(F), bool)
    for dy in days:
        te = np.where((F.day.values == dy) & np.isfinite(p))[0]
        tr = np.where((F.day.values < dy) & np.isfinite(p))[0]
        if not len(te):
            continue
        if len(tr) < 20 or len(np.unique(err[tr])) < 2:
            ask[te] = True
            continue
        r = LogisticRegression(max_iter=1000).fit(M[tr], err[tr])
        ask[te] = r.predict_proba(M[te])[:, 1] > d
    return ask


def cost_of(p, ask, d):
    return np.where(ask, d, ((p >= 0.5) != y).astype(float))


rng = np.random.default_rng(2026)
cl = F.day.values[S]
u = np.unique(cl)
draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]


def ci(diff):
    b = [diff[i].mean() for i in draws]
    return f"{diff.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"


def describe(p):
    pp, yy = p[S], y[S]
    ok = ((pp >= 0.5) == yy).astype(int)
    conf = np.abs(pp - 0.5)
    return {"accuracy, never asking": round(ok.mean(), 3), "error, never asking": round(1 - ok.mean(), 3), "Brier": round(np.mean((pp - yy) ** 2), 3),
            "knows when wrong (AUROC)": round(roc_auc_score(ok, conf), 3) if 0 < ok.mean() < 1 else np.nan}


ref = {d: cost_of(P["ours"], band_asks(P["ours"], d), d)[S] for d in DS}
ours_rate = {d: band_asks(P["ours"], d)[S].mean() for d in DS}


def row(name, p, ask_fn, kind):
    r = {"group": kind, "method": name, **describe(p)}
    for d in DS:
        a = ask_fn(p, d) if ask_fn is not None else np.zeros(len(F), bool)
        c = cost_of(p, a, d)[S]
        r[f"asks d={d}"] = round(a[S].mean(), 3)
        r[f"error on decided d={d}"] = round(((p[S] >= 0.5) != y[S])[~a[S]].mean(), 3) if (~a[S]).any() else np.nan
        r[f"cost d={d}"] = round(c.mean(), 3)
        r[f"minus ours d={d}"] = ci(c - ref[d])
    return r


rows = []
rows.append(row("ours: calibrated agent + model, learned band", P["ours"], band_asks, "ours"))
rows.append(row("ours, never asking", P["ours"], None, "ours"))
for nm in ("calibrated model only", "calibrated agent only", "mean of four", "Hedge eta 0.15", "Hedge eta 1", "follow the leader", "raw model p_gb", "raw agent stated p"):
    rows.append(row(f"{nm}, learned band", P[nm], band_asks, "aggregation (expert advice)"))
for nm in ("ours", "Hedge eta 0.15", "raw model p_gb"):
    rows.append(row(f"{nm}, Chow's rule (no tuning)", P[nm], chow_asks, "ask rule"))
    for al in (0.1, 0.2):
        rows.append(row(f"{nm}, split conformal alpha {al}", P[nm], lambda p, d, al=al: conformal_asks(p, al), "ask rule"))
    rows.append(row(f"{nm}, learning to defer (rejector)", P[nm], ltd_asks, "ask rule"))
def random_asks(p, d):
    rr = np.random.default_rng(int(d * 100))
    return rr.random(len(F)) < ours_rate[d]


rows.append(row("ours, random asks at our ask rate", P["ours"], random_asks, "ask rule"))
T38 = pd.DataFrame(rows)
T38.to_csv(out / "d38_classical_dev.csv", index=False)

# ------------------------------------------------------------------ D39: An et al. conflict gate on Trigger
def bpa2(p1):
    """Their bpa() for two classes: m({top}) = p_top - p_other, m(Theta) = 1 - m({top})."""
    top = int(p1 >= 0.5)
    pt = p1 if top else 1 - p1
    return top, 2 * pt - 1


def conflict_k(a, b):
    (ta, ma), (tb, mb) = a, b
    return ma * mb if ta != tb else 0.0


def ensemble(names):
    Pm = np.column_stack([P[k] for k in names])
    votes = (Pm >= 0.5).astype(int)
    pbar = Pm.mean(axis=1)
    maj = np.where(votes.sum(1) * 2 == len(names), pbar >= 0.5, votes.sum(1) * 2 > len(names)).astype(int)
    B = [[bpa2(Pm[i, j]) for j in range(len(names))] for i in range(len(F))]
    K = np.array([np.mean([conflict_k(B[i][a], B[i][b]) for a in range(len(names)) for b in range(a + 1, len(names))]) for i in range(len(F))])
    msp = np.maximum(pbar, 1 - pbar)
    ent = -(pbar * np.log(pbar + 1e-12) + (1 - pbar) * np.log(1 - pbar + 1e-12)) / np.log(2)
    vr = 1 - np.maximum(votes.mean(1), 1 - votes.mean(1))
    return maj, {"evidence conflict K (An et al.)": 1 - K, "max mean probability (MSP)": msp, "predictive entropy": -ent, "variation ratio": -vr}, Pm


def best_th(s, correct, idx, d, mn=0.03):
    bt, bc = None, None
    for th in np.unique(s[idx]):
        keep = s[idx] >= th
        cov = keep.mean()
        if cov < mn:
            continue
        c = (1 - cov) * d + cov * (1 - correct[idx][keep].mean())
        if bc is None or c < bc:
            bt, bc = th, c
    return bt


def gate_asks(score, correct, d):
    ask = np.zeros(len(F), bool)
    for dy in days:
        te = np.where((F.day.values == dy) & ok_rows)[0]
        tr = np.where((F.day.values < dy) & ok_rows)[0]
        if not len(te):
            continue
        th = best_th(score, correct, tr, d) if len(tr) else None
        ask[te] = True if th is None else score[te] < th
    return ask


def ltd_gate(Pm, correct):
    M = np.column_stack([X, np.maximum(Pm, 1 - Pm), np.abs(Pm - 0.5)])
    sc = np.full(len(F), np.nan)
    for dy in days:
        te = np.where((F.day.values == dy) & ok_rows)[0]
        tr = np.where((F.day.values < dy) & ok_rows)[0]
        if not len(te) or len(tr) < 20 or len(np.unique(correct[tr])) < 2:
            sc[te] = 0.0
            continue
        mu, sd = M[tr].mean(0), M[tr].std(0) + 1e-9
        sc[te] = LogisticRegression(max_iter=2000).fit((M[tr] - mu) / sd, correct[tr]).predict_proba((M[te] - mu) / sd)[:, 1]
    return sc


rows = []
for setname, names in (("An et al., three agents (Rule, Experience, Data)", ["An: Rule", "An: Experience", "An: Data"]),
                       ("An et al. + our LLM agent as a fourth agent", ["An: Rule", "An: Experience", "An: Data", "An: LLM agent"])):
    maj, gates, Pm = ensemble(names)
    correct = (maj == y).astype(float)
    gates["learning to defer"] = ltd_gate(Pm, correct)
    gates["random"] = np.random.default_rng(7).random(len(F))
    base = {"ensemble": setname, "decision accuracy, never asking": round(correct[S].mean(), 3)}
    for k in names:
        base[f"agent {k.split(': ')[1]} accuracy"] = round((((P[k] >= 0.5).astype(int)) == y)[S].mean(), 3)
    for gname, s in gates.items():
        r = {**base, "gate": gname}
        for d in DS:
            a = gate_asks(s, correct, d)
            c = np.where(a, d, 1 - correct)[S]
            r[f"asks d={d}"] = round(a[S].mean(), 3)
            r[f"accuracy on decided d={d}"] = round(correct[S][~a[S]].mean(), 3) if (~a[S]).any() else np.nan
            r[f"cost d={d}"] = round(c.mean(), 3)
            r[f"minus ours d={d}"] = ci(c - ref[d])
        rows.append(r)
T39 = pd.DataFrame(rows)
T39.to_csv(out / "d39_an_gate_on_trigger_dev.csv", index=False)

pd.set_option("display.width", 260)
pd.set_option("display.max_colwidth", 52)
print("\nD38")
print(T38.drop(columns=["group"]).to_string(index=False))
print("\nD39")
print(T39.to_string(index=False))
