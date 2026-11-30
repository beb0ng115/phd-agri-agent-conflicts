"""Pilot D1: metamorphic testing of the advisory agent (a software-testing answer to the oracle problem).

No ground truth is needed to run the test: we change the input in a way whose effect on the answer has a known
direction and check the relation between the two answers.
  MR-dry   all probe readings lowered by 2 permittivity points (drier)  -> p(short) must not go down
  MR-wet   all probe readings raised by 2 points (wetter)               -> p(short) must not go up
  MR-perm  probes 1 and 3 swapped (readings, temperatures, references)  -> same answer
Agent: the two-evidence view agent (VIEW PW, one call, no memory), Mistral Small 3.2, seed 1; the original
answers exist already (C3). A violation = the probability moves the wrong way by more than 0.05 (dry / wet) or
changes by more than 0.10 or the decision flips (perm).
Questions: how often does the agent violate each relation; does "violated" mark the hours where the agent is
wrong; is it a better ask signal than the agent's confidence, seed disagreement, or random?
Also the learned model's violation rate on the same perturbations (it sees the index, so MR-perm is trivially kept).
Usage: python metamorphic.py <timeseries_dir> <rt1_opt_dir> [n_cases]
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
N = int(ARGS[3]) if len(ARGS) > 3 else 220
out = root / "metamorphic"
C = SY.build(ts)
F = pd.read_csv(root / "calibration_iter6.csv")
dev = F[(F.day_no % 2 == 0)].dropna(subset=["p_gb"])
rng = np.random.default_rng(7)
pids = list(rng.choice(dev.pid.values, min(N, len(dev)), replace=False))
cases = {c.pid: c for c in C[C.pid.isin(pids)].itertuples()}
CFG = SY.CONFIGS["VIEW PW seed1"]
K = Caller(out / "calls.jsonl")
K0 = {}
for line in open(root / "views" / "calls.jsonl"):
    r = json.loads(line)
    K0[r["key"]] = r["raw"]


def variant(c, kind):
    win = c.win.copy()
    wet, dry = dict(c.refs[0]), dict(c.refs[1])
    if kind in ("dry", "wet"):
        s = -2.0 if kind == "dry" else 2.0
        for p in ("p1", "p2", "p3"):
            win[p] = win[p] + s
    else:
        win[["p1", "p3"]] = win[["p3", "p1"]].values
        win[["t1", "t3"]] = win[["t3", "t1"]].values
        wet["p1"], wet["p3"] = wet["p3"], wet["p1"]
        dry["p1"], dry["p3"] = dry["p3"], dry["p1"]
    idx = probe_index(win, (wet, dry))
    d = {f: getattr(c, f) for f in c._fields}
    d.update(win=win, refs=(wet, dry), idx=idx, pv="dry" if (np.isfinite(idx) and idx < c.Pt) else "adequate")
    return SimpleNamespace(**d)


def parse(raw):
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        o = json.loads(m.group(0))
        d = str(o.get("decision", "")).lower()
        return (1.0 if d == "water_now" else 0.0 if d == "no_water_now" else np.nan), float(o.get("p_dry"))
    except Exception:  # noqa: BLE001
        return np.nan, np.nan


def ask(job):
    pid, kind = job
    v = variant(cases[pid], kind)
    s, u, _ = SY.prompt(CFG, C, v)
    r = K.get(f"{pid}|MR-{kind}", SY.PRIMARY + "#1", s, u)
    return pid, kind, parse(r["raw"]), r["cost"], v.idx


jobs = [(p, k) for p in pids for k in ("dry", "wet", "perm")]
with ThreadPoolExecutor(24) as ex:
    res = list(ex.map(ask, jobs))
R = {p: {} for p in pids}
cost = 0.0
for pid, kind, (d, p), c, idx in res:
    R[pid][kind] = (d, p, idx)
    cost += c
rows = []
for pid in pids:
    c = cases[pid]
    d0, p0 = parse(K0.get(f"{pid}|VIEW PW seed1|revise") or K0.get(f"{pid}|VIEW PW seed1|primary"))
    d2, p2 = parse(K0.get(f"{pid}|VIEW PW seed2|revise") or K0.get(f"{pid}|VIEW PW seed2|primary"))
    r = {"pid": pid, "comp": c.comp, "day": str(c.day), "dry": c.dry, "d0": d0, "p0": p0, "seed_disagree": float(d0 != d2) if np.isfinite(d2) else np.nan}
    for k in ("dry", "wet", "perm"):
        r[f"d_{k}"], r[f"p_{k}"], r[f"idx_{k}"] = R[pid][k]
    rows.append(r)
D = pd.DataFrame(rows).dropna(subset=["p0", "p_dry", "p_wet", "p_perm", "d0"])
D["v_dry"] = D.p_dry < D.p0 - 0.05
D["v_wet"] = D.p_wet > D.p0 + 0.05
D["v_perm"] = ((D.p_perm - D.p0).abs() > 0.10) | (D.d_perm != D.d0)
D["v_any"] = D.v_dry | D.v_wet | D.v_perm
D["n_viol"] = D[["v_dry", "v_wet", "v_perm"]].sum(axis=1)
D["wrong"] = (D.d0 != D.dry).astype(float)
D.to_csv(out / "d1_metamorphic_cases.csv", index=False)
print(f"cases {len(D)} | USD {cost:.3f} | agent (VIEW PW) error on these cases {D.wrong.mean():.3f}")
print("violation rate: MR-dry", round(D.v_dry.mean(), 3), "| MR-wet", round(D.v_wet.mean(), 3), "| MR-perm", round(D.v_perm.mean(), 3), "| any", round(D.v_any.mean(), 3))
print("mean change of p(short): dry", round((D.p_dry - D.p0).mean(), 3), "| wet", round((D.p_wet - D.p0).mean(), 3), "| perm |Δ|", round((D.p_perm - D.p0).abs().mean(), 3))
print("decision flips the wrong way: dry (short -> adequate)", round(((D.d0 == 1) & (D.d_dry == 0)).mean(), 3), "| wet (adequate -> short)", round(((D.d0 == 0) & (D.d_wet == 1)).mean(), 3),
      "| perm (any flip)", round((D.d_perm != D.d0).mean(), 3))
cl = (D.comp + "|" + D.day).values
u = np.unique(cl)
e = D.wrong.values
brng = np.random.default_rng(1)


def gap(sig):
    sig = np.asarray(sig, bool)
    if not sig.any() or sig.all():
        return "n/a"
    bs = []
    for _ in range(3000):
        idx = np.concatenate([np.where(cl == k)[0] for k in brng.choice(u, len(u))])
        if sig[idx].any() and (~sig[idx]).any():
            bs.append(e[idx][sig[idx]].mean() - e[idx][~sig[idx]].mean())
    return f"{e[sig].mean():.3f} vs {e[~sig].mean():.3f}; gap {e[sig].mean() - e[~sig].mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"


n_any = int(D.v_any.sum())
conf = np.zeros(len(D), bool)
conf[np.argsort((D.p0 - 0.5).abs().values, kind="stable")[:n_any]] = True
rnd = np.zeros(len(D), bool)
rnd[brng.choice(len(D), n_any, replace=False)] = True
sigs = {"any metamorphic violation": D.v_any.values, "MR-dry violated": D.v_dry.values, "MR-wet violated": D.v_wet.values, "MR-perm violated": D.v_perm.values,
        "confidence (same number of hours)": conf, "seed disagreement": (D.seed_disagree == 1).values, "random (same number)": rnd}
out_rows = []
for name, s in sigs.items():
    s = np.asarray(s, bool)
    out_rows.append({"signal": name, "fires": round(s.mean(), 3), "agent error when it fires vs not": gap(s),
                     "ask-policy cost d=0.2": round(np.where(s, 0.2, e).mean(), 3), "d=0.35": round(np.where(s, 0.35, e).mean(), 3)})
T = pd.DataFrame(out_rows)
T.to_csv(out / "d1_metamorphic_signals.csv", index=False)
pd.set_option("display.width", 230, "display.max_colwidth", 70)
print(T.to_string(index=False))
print("never asking:", round(e.mean(), 3))
# learned model under the same index shift (no LLM)
viol = []
for pid in D.pid:
    c = cases[pid]
    own = C[(C.comp == c.comp) & (C.day < c.day)]
    if own.dry.nunique() < 2:
        continue
    gb = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(own[SY.FEATS].values, own.dry.values)
    x0 = np.array([[getattr(c, f) for f in SY.FEATS]], float)
    r = D[D.pid == pid].iloc[0]
    xd, xw = x0.copy(), x0.copy()
    xd[0, SY.FEATS.index("idx")], xw[0, SY.FEATS.index("idx")] = r.idx_dry, r.idx_wet
    if not (np.isfinite(xd).all() and np.isfinite(xw).all()):
        continue
    p0, pdry, pwet = gb.predict_proba(x0)[0, 1], gb.predict_proba(xd)[0, 1], gb.predict_proba(xw)[0, 1]
    viol.append((pdry < p0 - 0.05, pwet > p0 + 0.05))
viol = np.array(viol)
print("learned model, same perturbation of the wetness index: MR-dry violated", round(viol[:, 0].mean(), 3), "| MR-wet violated", round(viol[:, 1].mean(), 3))
