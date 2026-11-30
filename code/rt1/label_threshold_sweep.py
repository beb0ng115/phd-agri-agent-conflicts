"""Pilot D41 (no LLM calls): how do the results depend on the label threshold?

Label: an hour is "short of water" when the scale is at least tau grams below its 24-hour maximum. tau = 25 g so
far (our provisional choice). Here tau = 15, 20, 22, 24, 25, 26, 28, 30, 35 g. Trigger, the 247 development hours of
the reference table (past-only probe index). For every tau the labels are recomputed and every decider is re-scored:
  null: hour of day            share short at this hour on past days (online)
  rule: index < 0.5            label-free, unchanged across tau
  label-free agent             recorded answers of "SYS past refs no site labels" (never saw a label), seed 1
  rule: learned probe cut      threshold on the index learned online by balanced accuracy
  k-NN vote (k=4)              standardised features, past days (online)
  learned model (GB)           gradient boosting, past days (online)
  SYS agent (recorded)         recorded answers of "SYS past refs"; its memory showed outcomes labelled at 25 g, so
                               at other tau it is re-scored, not re-run: read with care
  framework                    online logistic calibration of [GB p, k-NN share, SYS stated p, label-free agent stated p]
                               on past development hours, then Chow's rule at d = 0.2 (ask if min(p, 1-p) > d);
                               before 3 past development days: the label-free rule, never asking
Read-outs: share of short hours, labels changed against 25 g, error of each decider, framework cost and asks,
k-NN and framework against the hour-of-day null with day-block 95% intervals, all hours and without the four
low-irrigation days (Pilot D34).
Usage: python label_threshold_sweep.py <timeseries_dir> <rt1_opt_dir>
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
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

import refs_lib as RL  # noqa: E402
import system as SY  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "label_threshold_sweep"
out.mkdir(exist_ok=True)
TAUS = [15, 20, 22, 24, 25, 26, 28, 30, 35]
D_ASK = 0.2

C = RL.build_past(ts)
G = C[C.comp == "trigger"].sort_values("t").reset_index(drop=True)
X = G[SY.FEATS].values.astype(float)
days = sorted(G.day.unique())
H = json.load(open(Path(__file__).parent / "explorer" / "data.json"))["hours"]


def agent(h, k):
    a = h["deciders"][k]
    p = next((c.get("p_dry") for c in a.get("calls", []) if c.get("part") == "primary"), None)
    return float(a["water"]), (float(p) if isinstance(p, (int, float)) else np.nan)


T = pd.DataFrame([{"pid": h["pid"], "rule_half": float(h["deciders"]["rule_half"]["water"]),
                   **dict(zip(["free_dec", "free_p"], agent(h, "agent_no_scale"))), **dict(zip(["sys_dec", "sys_p"], agent(h, "agent_sys")))} for h in H])
T = T.merge(G[["pid", "day", "hour", "deficit"]].reset_index().rename(columns={"index": "gi"}), on="pid")
T = T.merge(pd.read_csv(root / "label_audit" / "label_audit_hours.csv")[["pid", "shots_day"]], on="pid")
T = T.sort_values("gi").reset_index(drop=True)
T["free_p"] = T.free_p.fillna(T.free_dec)
T["sys_p"] = T.sys_p.fillna(T.sys_dec)
gi = T.gi.values
low = (T.shots_day <= 2).values
cl = T.day.astype(str).values
rng = np.random.default_rng(0)
u = np.unique(cl)
draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(2000)]


def ci(diff, mask):
    d, c = diff[mask], cl[mask]
    uu = np.unique(c)
    idx = {k: np.where(c == k)[0] for k in uu}
    b = [np.concatenate([d[idx[k]] for k in rng.choice(uu, len(uu))]).mean() for _ in range(2000)]
    return f"{d.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"


y25 = (G.deficit.values >= 25).astype(int)
_rr = root / "tau_sys_rerun" / "d42_sys_by_tau.csv"
RERUN = pd.read_csv(_rr) if _rr.exists() else None
rows = []
for tau in TAUS:
    yall = (G.deficit.values >= tau).astype(int)
    y = yall[gi]
    pred = {k: np.full(len(T), np.nan) for k in ("null", "cut", "knn", "gb", "knn_share", "gb_p")}
    for dy in days:
        te_g = np.where(G.day.values == dy)[0]
        te = np.where(T.day.values == dy)[0]
        if not len(te):
            continue
        tr = np.where(G.day.values < dy)[0]
        tg = gi[te]
        if len(tr) == 0 or G.day.iloc[tr].nunique() < 3 or len(np.unique(yall[tr])) < 2:
            continue
        byh = pd.Series(yall[tr]).groupby(G.hour.values[tr]).mean()
        pred["null"][te] = [float(byh.get(h, yall[tr].mean()) >= 0.5) for h in G.hour.values[tg]]
        cut = max(((SY.bacc(pd.Series(yall[tr]), (G.idx.values[tr] < th).astype(int)), th) for th in np.arange(-1.0, 2.0, 0.05)))[1]
        pred["cut"][te] = (G.idx.values[tg] < cut).astype(float)
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1
        dist = ((((X[tg] - mu) / sd)[:, None, :] - ((X[tr] - mu) / sd)[None, :, :]) ** 2).sum(axis=2)
        sh = yall[tr][np.argsort(dist, axis=1)[:, :4]].mean(axis=1)
        pred["knn_share"][te] = sh
        pred["knn"][te] = (sh >= 0.5).astype(float)
        p = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(X[tr], yall[tr]).predict_proba(X[tg])[:, 1]
        pred["gb_p"][te] = p
        pred["gb"][te] = (p >= 0.5).astype(float)
    ok = np.all([np.isfinite(pred[k]) for k in ("null", "cut", "knn", "gb")], axis=0)
    # framework: calibration on past development hours, Chow's rule
    def framework(Fm):
        cost = np.full(len(T), np.nan)
        ask = np.zeros(len(T), bool)
        fdec = np.full(len(T), np.nan)
        for dy in sorted(T.day.unique()):
            te = np.where((T.day.values == dy) & ok)[0]
            tr = np.where((T.day.values < dy) & ok)[0]
            if not len(te):
                continue
            if T.day.iloc[tr].nunique() < 3 or len(np.unique(y[tr])) < 2:
                fdec[te] = T.rule_half.values[te]
                cost[te] = (fdec[te] != y[te]).astype(float)
                continue
            pc = LogisticRegression(max_iter=1000).fit(Fm[tr], y[tr]).predict_proba(Fm[te])[:, 1]
            fdec[te] = (pc >= 0.5).astype(float)
            a = np.minimum(pc, 1 - pc) > D_ASK
            ask[te] = a
            cost[te] = np.where(a, D_ASK, (fdec[te] != y[te]).astype(float))
        return fdec, cost, ask

    fdec, cost, ask = framework(np.column_stack([pred["gb_p"], pred["knn_share"], T.sys_p.values, T.free_p.values]))
    variants = {"framework without SYS": framework(np.column_stack([pred["gb_p"], pred["knn_share"], T.free_p.values]))}
    if RERUN is not None:
        sub = RERUN[RERUN.tau == tau].set_index("pid") if tau != 25 else None
        if tau == 25 or len(sub):
            sd = T.sys_dec.values if tau == 25 else T.pid.map(sub.forced).values.astype(float)
            sp = T.sys_p.values if tau == 25 else T.pid.map(sub.p_primary).fillna(sub.forced).values.astype(float)
            variants["SYS re-run at tau"] = (sd, None, None)
            variants["framework with SYS re-run at tau"] = framework(np.column_stack([pred["gb_p"], pred["knn_share"], np.nan_to_num(sp, nan=0.5), T.free_p.values]))
    m = ok
    err = lambda v: (v != y).astype(float)  # noqa: E731
    e_null = err(pred["null"])
    r = {"tau (g)": tau, "hours": int(m.sum()), "share short": round(y[m].mean(), 3), "labels changed vs 25 g": round((y != y25[gi])[m].mean(), 3),
         "null: hour of day": round(e_null[m].mean(), 3), "rule: index < 0.5 (no labels)": round(err(T.rule_half.values)[m].mean(), 3),
         "label-free agent": round(err(T.free_dec.values)[m].mean(), 3), "rule: learned probe cut": round(err(pred["cut"])[m].mean(), 3),
         "k-NN vote": round(err(pred["knn"])[m].mean(), 3), "learned model": round(err(pred["gb"])[m].mean(), 3),
         "SYS agent (re-scored)": round(err(T.sys_dec.values)[m].mean(), 3),
         "framework, never asking": round(err(fdec)[m].mean(), 3), "framework cost d=0.2": round(cost[m].mean(), 3), "framework asks": round(ask[m].mean(), 3),
         "k-NN minus null": ci(err(pred["knn"]) - e_null, m), "k-NN minus null, without 4 low days": ci(err(pred["knn"]) - e_null, m & ~low),
         "framework never asking minus null": ci(err(fdec) - e_null, m), "framework never asking minus null, without 4 low days": ci(err(fdec) - e_null, m & ~low)}
    for vn, (vd, vc, va) in variants.items():
        r[f"{vn}: error never asking"] = round(np.nanmean(err(vd)[m]), 3)
        if vc is not None:
            r[f"{vn}: cost d=0.2"] = round(vc[m].mean(), 3)
            r[f"{vn}: asks"] = round(va[m].mean(), 3)
            r[f"{vn}: cost minus null error"] = ci(vc - e_null, m)
    r["framework cost minus null error"] = ci(cost - e_null, m)
    rows.append(r)
    print(f"tau {tau}: done")
R = pd.DataFrame(rows)
R.to_csv(out / "d41_label_threshold_sweep_dev.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
print(R.drop(columns=[c for c in R.columns if "minus" in c]).to_string(index=False))
print(R[["tau (g)"] + [c for c in R.columns if "minus" in c]].to_string(index=False))
