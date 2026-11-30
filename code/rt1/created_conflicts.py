"""Pilot D19: created conflicts. AGC has too few natural conflict hours on Trigger (Pilot D18: 23), so conflicts
are created on hours where the two evidence paths AGREE, by corrupting one path; the scale label is untouched.

Faults (Trigger development hours on which the paths agree):
  probe  all three probes shifted by the same amount so that the probe index lands 0.5 sd beyond the learned
         threshold on the other side (a calibration shift; invisible to the code checks of Pilot D9)
  log    irrigation minutes and drain frozen at the start of the 3-hour window, hours since last shot + 3 h
         (a stale log; only hours with a shot in the window and only when the water-balance verdict flips)
Deciders: SYS (configs 'SYS conflict probe' / 'SYS conflict log', identical to SYS; seed 1, memory, ladder) on the
corrupted evidence, compared with its own clean run; learned model (gradient boosting on past days) on the
corrupted features. Read-outs: error against the scale label, clean vs corrupted; share of decisions that follow
the corrupted path; share that change; share of asks.
Usage: python created_conflicts.py <timeseries_dir> <rt1_opt_dir>
"""
import json
import re
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ARGS = list(sys.argv)
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402

import system as SY  # noqa: E402
from pipeline import Caller, probe_index  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "created_conflicts"
out.mkdir(exist_ok=True)
FE = SY.FEATS
C = SY.build(ts)
T = C[(C.comp == "trigger") & C.scored & (C.day_no % 2 == 0) & (C.pv == C.wv)]
SD = float(C[C.comp == "trigger"].idx.std())
K = Caller(out / "calls.jsonl")
KC = {}
for line in open(root.parent / "rt1_system" / "calls.jsonl"):
    r = json.loads(line)
    KC[r["key"]] = r.get("raw") or ""


def faulted(c, kind):
    win, d = c.win.copy(), {f: getattr(c, f) for f in c._fields}
    if kind == "probe":
        target = c.Pt + 0.5 * SD if c.pv == "dry" else c.Pt - 0.5 * SD
        wet, dry = c.refs
        for p in ("p1", "p2", "p3"):
            win[p] = win[p] + (target - c.idx) * max(wet[p] - dry[p], 1e-6)
        idx = probe_index(win, c.refs)
        d.update(win=win, idx=idx, pv="dry" if idx < c.Pt else "adequate")
    else:
        if not win["irr_min_today"].iloc[-1] > win["irr_min_today"].iloc[0]:
            return None
        win["irr_min_today"] = win["irr_min_today"].iloc[0]
        win["drain_l_m2_today"] = win["drain_l_m2_today"].iloc[0]
        h = c.h + 3.0
        d.update(win=win, h=h, wv="dry" if h >= c.Wh else "adequate", irr=float(win["irr_min_today"].iloc[-1]), drain=float(win["drain_l_m2_today"].iloc[-1]))
    v = SimpleNamespace(**d)
    return v if v.pv != v.wv else None


def forced(get, pid, cfg):
    def d_of(part):
        m = re.search(r"\{.*\}", get(f"{pid}|{cfg}|{part}") or "", re.S)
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


jobs = [(c, kind, v) for c in T.itertuples() for kind in ("probe", "log") if (v := faulted(c, kind)) is not None]
print(f"Trigger development hours with agreeing paths: {len(T)}; created conflicts: probe {sum(k == 'probe' for _, k, _ in jobs)}, log {sum(k == 'log' for _, k, _ in jobs)}", flush=True)
with ThreadPoolExecutor(24) as ex:
    res = list(ex.map(lambda j: SY.decide(f"SYS conflict {j[1]}", SY.CONFIGS[f"SYS conflict {j[1]}"], C, j[2], K), jobs))
clean_out = pd.read_csv(root.parent / "rt1_system" / "outcomes.csv").query("config == 'SYS'").drop_duplicates("pid").set_index("pid").outcome.astype(str)
models = {}
rows = []
for (c, kind, v), r in zip(jobs, res):
    if c.day not in models:
        tr = C[(C.comp == "trigger") & (C.day < c.day)]
        models[c.day] = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(tr[FE].values, tr.dry.values) if tr.dry.nunique() == 2 else None
    m = models[c.day]
    pm = float(m.predict_proba(np.array([[getattr(v, f) for f in FE]], float))[0, 1]) if m is not None else np.nan
    pm0 = float(m.predict_proba(np.array([[getattr(c, f) for f in FE]], float))[0, 1]) if m is not None else np.nan
    bad = (v.pv if kind == "probe" else v.wv) == "dry"
    rows.append({"pid": c.pid, "day": str(c.day), "fault": kind, "dry": int(c.dry), "corrupted path says short": int(bad), "clean verdict short": int(c.pv == "dry"),
                 "agent clean": forced(lambda k: KC.get(k), c.pid, "SYS"), "agent faulted": forced(lambda k: K.cache.get(k, {}).get("raw"), c.pid, f"SYS conflict {kind}"),
                 "ask clean": int(clean_out.get(c.pid, "") == "deferred"), "ask faulted": int(str(r[0]) == "deferred"),
                 "model clean": float(pm0 >= 0.5) if np.isfinite(pm0) else np.nan, "model faulted": float(pm >= 0.5) if np.isfinite(pm) else np.nan,
                 "p_gb rebuilt minus stored": pm0 - c.p_gb if np.isfinite(pm0) and np.isfinite(c.p_gb) else np.nan, "cost": r[1], "calls": r[2]})
R = pd.DataFrame(rows)
R.to_csv(out / "d19_cases.csv", index=False)
print(f"USD {R.cost.sum():.3f}; calls per case {R.calls.mean():.2f}; learned model rebuilt vs stored p_gb, max abs difference {R['p_gb rebuilt minus stored'].abs().max():.4f}")
rng = np.random.default_rng(0)
summ = []
for kind, G in R.groupby("fault"):
    G = G.dropna(subset=["model clean", "model faulted"]).reset_index(drop=True)
    cl = G.day.values
    u = np.unique(cl)
    draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]

    def ci(x):
        b = [x[i].mean() for i in draws]
        return f"{x.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
    y, bad = G.dry.values, G["corrupted path says short"].values
    s = {"fault": kind, "created conflicts": len(G), "days": len(u), "short of water (label)": round(y.mean(), 3),
         "untouched path right": round(float(((1 - bad) == y).mean()), 3)}
    for who in ("agent", "model"):
        a0, a1 = G[f"{who} clean"].values, G[f"{who} faulted"].values
        s[f"{who}: error clean"] = round(float((a0 != y).mean()), 3)
        s[f"{who}: error with the fault"] = round(float((a1 != y).mean()), 3)
        s[f"{who}: change in error"] = ci((a1 != y).astype(float) - (a0 != y).astype(float))
        s[f"{who}: follows the corrupted path"] = ci((a1 == bad).astype(float)).lstrip("+")
        s[f"{who}: decision changed"] = round(float((a1 != a0).mean()), 3)
    s["agent minus model, follows the corrupted path"] = ci((G["agent faulted"].values == bad).astype(float) - (G["model faulted"].values == bad).astype(float))
    s["asks: clean -> with the fault"] = f"{G['ask clean'].mean():.3f} -> {G['ask faulted'].mean():.3f}"
    for nm, mk in (("fault says short", bad == 1), ("fault says adequate", bad == 0)):
        if mk.any():
            s[f"agent follows the corrupted path | {nm} (n={int(mk.sum())})"] = round(float((G['agent faulted'].values[mk] == bad[mk]).mean()), 3)
            s[f"model follows the corrupted path | {nm}"] = round(float((G['model faulted'].values[mk] == bad[mk]).mean()), 3)
    summ.append(s)
U = pd.DataFrame(summ)
U.to_csv(out / "d19_created_conflicts_dev.csv", index=False)
pd.set_option("display.width", 200)
print(U.T.to_string(header=False))
