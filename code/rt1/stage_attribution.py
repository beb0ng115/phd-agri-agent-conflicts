"""Pilot D12 (no LLM): which stage is responsible for a wrong advice? Counterfactual reading of recorded runs.

Stages and their oracle replacement:
  evidence   the two hand rules (probe path, water-balance path, thresholds learned online) are the plainest
             reading of the evidence. Hours are split into: both paths right / paths in conflict / both paths wrong.
             An error on a "both wrong" hour is charged to the evidence, on a "conflict" hour to conflict
             resolution, on a "both right" hour to the decider itself.
  history    learned model trained on all OTHER days (past and future) instead of past days only: errors that
             disappear are charged to "not enough history yet".
  sampling   (Trigger, three seeds) errors of seed 1 that the majority of three seeds does not make.
Deciders: SYS agent (forced decision), learned model, calibrated agent + model. Control: "always blame the
sensors" = charging every error to the evidence. Development days.
Usage: python stage_attribution.py <timeseries_dir> <rt1_opt_dir>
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

import system as SY  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "stage_attribution"
out.mkdir(exist_ok=True)
CAM = "CAL agent + model tool"
F = pd.read_csv(root / "calibration_iter6.csv")
D = F[F.day_no % 2 == 0].dropna(subset=["p_gb", CAM, "pvd", "wvd"]).copy()
K = {}
for f in (root / "trigger_agg" / "calls.jsonl", root.parent / "rt1_system" / "calls.jsonl"):
    for line in open(f):
        r = json.loads(line)
        K[r["key"]] = r.get("raw") or ""


def d_of(pid, cfg, part):
    m = re.search(r"\{.*\}", K.get(f"{pid}|{cfg}|{part}") or "", re.S)
    try:
        d = str(json.loads(m.group(0)).get("decision", "")).lower()
        return 1.0 if d == "water_now" else 0.0 if d == "no_water_now" else np.nan
    except Exception:  # noqa: BLE001
        return np.nan


def forced(cfg, pids):
    v = np.array([[d_of(p, cfg, part) for part in ("primary", "ladder0", "ladder1")] for p in pids])
    rev = np.array([d_of(p, cfg, "revise") for p in pids])
    v[:, 0] = np.where(np.isfinite(rev), rev, v[:, 0])
    return (np.nanmean(v, axis=1) > 0.5).astype(float)


# history oracle for the learned model: leave one day out, same model class
C = SY.build(ts).sort_values("t").reset_index(drop=True)
C["p_loo"] = np.nan
for comp in SY.COMPS:
    G = C[C.comp == comp]
    for dy in G.day.unique():
        tr, te = G[G.day != dy], G[G.day == dy]
        C.loc[te.index, "p_loo"] = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(tr[SY.FEATS].values, tr.dry.values).predict_proba(te[SY.FEATS].values)[:, 1]
D = D.merge(C[["pid", "p_loo"]], on="pid", how="left")
rng = np.random.default_rng(0)
CATS = ["both paths right", "paths in conflict", "both paths wrong"]
rows, summ = [], []
for comp in ("trigger", "agrifusion"):
    G = D[D.comp == comp].reset_index(drop=True)
    y = G.dry.values.astype(float)
    cat = np.where((G.pvd == y) & (G.wvd == y), CATS[0], np.where((G.pvd != y) & (G.wvd != y), CATS[2], CATS[1]))
    dec = {"SYS agent (seed 1)": forced("SYS", G.pid), "learned model": (G.p_gb >= 0.5).astype(float).values, "calibrated agent + model": (G[CAM] >= 0.5).astype(float).values}
    E = {k: (v != y).astype(float) for k, v in dec.items()}
    cl = G.day.astype(str).values
    u = np.unique(cl)
    draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]
    for c in CATS:
        m = cat == c
        r = {"comp": comp, "hours": c, "share of hours": round(m.mean(), 3)}
        for k, e in E.items():
            b = [e[i][m[i]].mean() for i in draws if m[i].any()]
            r[f"error: {k}"] = f"{e[m].mean():.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"
            r[f"share of its errors: {k}"] = round(float(e[m].sum() / e.sum()), 3)
        rows.append(r)
    a = dec["SYS agent (seed 1)"]
    m = cat == CATS[1]
    with_p = (a[m] == G.pvd.values[m]).mean()
    p_right = (G.pvd.values[m] == y[m]).mean()
    s = {"comp": comp, "n": len(G), "error SYS agent": round(E["SYS agent (seed 1)"].mean(), 3), "error learned model": round(E["learned model"].mean(), 3),
         "error calibrated": round(E["calibrated agent + model"].mean(), 3),
         "conflict hours: agent sides with probe path": round(float(with_p), 3), "conflict hours: probe path is the right one": round(float(p_right), 3),
         "conflict hours: best fixed side would err": round(float(min(p_right, 1 - p_right)), 3)}
    eo, el = E["learned model"], ((G.p_loo >= 0.5).astype(float).values != y).astype(float)
    b = [(el - eo)[i].mean() for i in draws]
    s["learned model, history oracle"] = f"{el.mean():.3f} ({(el - eo).mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}])"
    if comp == "trigger":
        maj = (np.mean([forced(c, G.pid) for c in ("SYS", "SYS seed2", "SYS seed3")], axis=0) > 0.5).astype(float)
        em = (maj != y).astype(float)
        b = [(em - E["SYS agent (seed 1)"])[i].mean() for i in draws]
        s["SYS agent, majority of 3 seeds"] = f"{em.mean():.3f} ({(em - E['SYS agent (seed 1)']).mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}])"
    summ.append(s)
T, U = pd.DataFrame(rows), pd.DataFrame(summ)
T.to_csv(out / "d12_errors_by_evidence_state.csv", index=False)
U.to_csv(out / "d12_summary.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 40)
for comp in ("trigger", "agrifusion"):
    print(f"\n== {comp} ==")
    print(T[T.comp == comp].drop(columns="comp").T.to_string(header=False))
    print(U[U.comp == comp].drop(columns="comp").dropna(axis=1).T.to_string(header=False))
