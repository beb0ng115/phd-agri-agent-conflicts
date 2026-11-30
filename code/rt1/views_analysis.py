"""Experiment C3: is disagreement informative only when the parties hold independent evidence?

Agents (one primary call each, no memory, no ladder; Mistral Small 3.2): P = probes only, W = irrigation log /
drain / hours since last shot only, PW = both; two seeds each. Dev days.
Compared signals of "this hour is hard":
  split      P and W disagree (independent evidence)
  seeds      PW seed 1 and PW seed 2 disagree (same evidence, two runs)
  P seeds / W seeds   two runs of the same single view
  confidence the |p - 0.5| of PW seed 1 (same number of hours as the split signal)
  random     the same number of hours at random
For each: how often it fires, error of deciders when it fires vs not, and the cost of the policy
"decide with PW seed 1, ask a person when the signal fires" (error = 1, ask = d).
Usage: python views_analysis.py <rt1_opt_dir>
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
K = {}
for line in open(root / "views" / "calls.jsonl"):
    r = json.loads(line)
    K[r["key"]] = r["raw"]


def ans(pid, cfg):
    raw = K.get(f"{pid}|{cfg}|revise") or K.get(f"{pid}|{cfg}|primary") or ""
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        o = json.loads(m.group(0))
        d = str(o.get("decision", "")).lower()
        return (1.0 if d == "water_now" else 0.0 if d == "no_water_now" else np.nan), float(o.get("p_dry")), bool(o.get("escalate"))
    except Exception:  # noqa: BLE001
        return np.nan, np.nan, False


F = pd.read_csv(root / "calibration_iter6.csv")
D = F[(F.day_no % 2 == 0)].dropna(subset=["p_gb"]).copy()
for v in ("P", "W", "PW"):
    for s in (1, 2):
        a = [ans(p, f"VIEW {v} seed{s}") for p in D.pid]
        D[f"{v}{s}"], D[f"{v}{s}_p"], D[f"{v}{s}_esc"] = [x[0] for x in a], [x[1] for x in a], [x[2] for x in a]
D = D.dropna(subset=["P1", "W1", "PW1", "P2", "W2", "PW2", "PW1_p"]).copy()
y = D.dry.values
print(f"dev cases with all six answers: {len(D)}; share short of water {y.mean():.2f}")
print("accuracy of each agent:", {c: round(float((D[c] == y).mean()), 3) for c in ("P1", "P2", "W1", "W2", "PW1", "PW2")},
      "| learned model", round(float(((D.p_gb >= 0.5) == y).mean()), 3))
print("escalate flag raised:", {c: round(float(D[c + "_esc"].mean()), 3) for c in ("P1", "W1", "PW1")})
print("says water:", {c: round(float(D[c].mean()), 2) for c in ("P1", "W1", "PW1")})
rng = np.random.default_rng(0)
sig = {"split: P vs W": (D.P1 != D.W1).values, "seeds: PW run 1 vs run 2": (D.PW1 != D.PW2).values,
       "P seeds": (D.P1 != D.P2).values, "W seeds": (D.W1 != D.W2).values,
       "split, other seeds: P2 vs W2": (D.P2 != D.W2).values}
n_split = int(sig["split: P vs W"].sum())
u = (D.PW1_p - 0.5).abs().values
conf = np.zeros(len(D), bool)
conf[np.argsort(u, kind="stable")[:n_split]] = True
sig["confidence of PW (same number of hours)"] = conf
rnd = np.zeros(len(D), bool)
rnd[rng.choice(len(D), n_split, replace=False)] = True
sig["random (same number of hours)"] = rnd
errs = {"PW agent": (D.PW1 != y).values, "learned model": ((D.p_gb >= 0.5).astype(float) != y).values,
        "SYS (full system)": ((D.a_vote > 0.5).astype(float) != y).values,
        "calibrated agent + model": ((D["CAL agent + model tool"] >= 0.5).astype(float) != y).values if D["CAL agent + model tool"].notna().all() else None}
cl = (D.comp + "|" + D.day.astype(str)).values
days = np.unique(cl)
rows = []
for name, s in sig.items():
    r = {"signal": name, "fires": round(s.mean(), 3)}
    for dn, e in errs.items():
        if e is None:
            continue
        r[f"{dn}: error when it fires"] = round(e[s].mean(), 3) if s.any() else np.nan
        r[f"{dn}: error otherwise"] = round(e[~s].mean(), 3)
    for d in (0.2, 0.35):
        r[f"cost d={d}"] = round(np.where(s, d, errs["PW agent"]).mean(), 3)
    rows.append(r)
T = pd.DataFrame(rows)
(root / "views").mkdir(exist_ok=True)
T.to_csv(root / "views" / "c3_disagreement_signals_dev.csv", index=False)
pd.set_option("display.width", 250)
print(T.T.to_string(header=False))
print("\nnever asking, PW agent:", round(errs["PW agent"].mean(), 3))


def boot(a, b):
    diff = a - b
    bs = [np.concatenate([diff[cl == k] for k in rng.choice(days, len(days))]).mean() for _ in range(3000)]
    return f"{diff.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"


e = errs["PW agent"].astype(float)
for d in (0.2, 0.35):
    c = {k: np.where(s, d, e) for k, s in sig.items()}
    print(f"d={d}: split vs seeds {boot(c['split: P vs W'], c['seeds: PW run 1 vs run 2'])} | split vs confidence "
          f"{boot(c['split: P vs W'], c['confidence of PW (same number of hours)'])} | split vs random {boot(c['split: P vs W'], c['random (same number of hours)'])} "
          f"| split vs never ask {boot(c['split: P vs W'], e)}")
# lift of the error rate (fires vs not), with interval, for the PW agent and the learned model
for dn in ("PW agent", "learned model"):
    ee = errs[dn].astype(float)
    for name in ("split: P vs W", "seeds: PW run 1 vs run 2"):
        s = sig[name]
        bs = []
        for _ in range(3000):
            idx = np.concatenate([np.where(cl == k)[0] for k in rng.choice(days, len(days))])
            if s[idx].any() and (~s[idx]).any():
                bs.append(ee[idx][s[idx]].mean() - ee[idx][~s[idx]].mean())
        print(f"{dn}: error gap (fires - otherwise) for {name}: {ee[s].mean() - ee[~s].mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
# when P and W agree, how good is their common answer?
ag = ~sig["split: P vs W"]
print(f"\nP and W agree on {ag.mean():.2f} of hours; their common answer is wrong on {(D.P1.values[ag] != y[ag]).mean():.3f}; "
      f"PW agent on the same hours {e[ag].mean():.3f}; learned model {errs['learned model'][ag].mean():.3f}")
print(f"on the hours where P and W disagree: P right {(D.P1.values[~ag] == y[~ag]).mean():.3f}, W right {(D.W1.values[~ag] == y[~ag]).mean():.3f}, "
      f"PW right {(D.PW1.values[~ag] == y[~ag]).mean():.3f}; PW sides with P on {(D.PW1.values[~ag] == D.P1.values[~ag]).mean():.2f}")
