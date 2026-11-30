"""Pilot D20 (no LLM): wire a conflict the code can see into the ask step, scored on the bench of Pilot D19.

Population: Trigger development hours. Hours on which the two paths agree exist in two versions, clean and with
the probe fault of Pilot D19 (which creates a conflict); a share q of them is taken in the faulted version
(expected value, q = 0, 0.1, 0.3, 1). Hours with a natural conflict are always clean.
The decider on unasked hours is the SYS agent (forced decision, seed 1) in every policy; a person is always right.
Ask policies:
  never
  system's own rule        the deferral SYS produced in the recorded runs
  paths conflict           ask when probe verdict != water-balance verdict (visible to code, no label)
  agent vs model           ask when the agent's decision != the learned model's decision
  conflict or agent/model  either of the two
  random                   same number of asks as 'paths conflict'
Cost = d x asks + errors on the rest, d = 0.2 and 0.35; differences to 'never' and to 'random' with day-block bootstrap.
Usage: python ask_on_conflict.py <rt1_opt_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
out = root / "ask_on_conflict"
out.mkdir(exist_ok=True)
F = pd.read_csv(root / "calibration_iter6.csv")
F = F[(F.comp == "trigger") & (F.day_no % 2 == 0)].dropna(subset=["p_gb", "a_vote", "pvd", "wvd"])
R = pd.read_csv(root / "created_conflicts" / "d19_cases.csv").query("fault == 'probe'").dropna(subset=["model faulted"]).set_index("pid")
own = pd.read_csv(root.parent / "rt1_system" / "outcomes.csv").query("config == 'SYS'").drop_duplicates("pid").set_index("pid").outcome.astype(str)
F = F[F.pid.isin(R.index) | (F.pvd != F.wvd)].reset_index(drop=True)
y = F.dry.values.astype(float)
has = F.pid.isin(R.index).values
r = R.reindex(F.pid)
clean = {"agent": (F.a_vote > 0.5).astype(float).values, "model": (F.p_gb >= 0.5).astype(float).values, "conflict": (F.pvd != F.wvd).values.astype(float),
         "own": (F.pid.map(own) == "deferred").values.astype(float)}
fault = {"agent": r["agent faulted"].values, "model": r["model faulted"].values, "conflict": np.ones(len(F)), "own": r["ask faulted"].values}


def asks(v, pol):
    if pol == "never":
        return np.zeros(len(F))
    if pol == "system's own rule":
        return v["own"]
    if pol == "paths conflict":
        return v["conflict"]
    if pol == "agent vs model":
        return (v["agent"] != v["model"]).astype(float)
    return np.maximum(v["conflict"], (v["agent"] != v["model"]).astype(float))


POL = ["never", "system's own rule", "paths conflict", "agent vs model", "conflict or agent/model", "random"]
cl = F.day.astype(str).values
u = np.unique(cl)
rng = np.random.default_rng(0)
draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]
rows = []
print(f"Trigger development hours: {len(F)} ({int(has.sum())} with agreeing paths, each also in a faulted version; {int((~has).sum())} natural conflicts)")
for q in (0.0, 0.1, 0.3, 1.0):
    w = np.where(has, q, 0.0)                                   # weight of the faulted version of each hour
    for d in (0.2, 0.35):
        C = {}
        for pol in POL:
            if pol == "random":
                rate = ((1 - w) * asks(clean, "paths conflict") + w * np.nan_to_num(asks(fault, "paths conflict"))).mean()
                a0, a1 = np.full(len(F), rate), np.full(len(F), rate)
            else:
                a0, a1 = asks(clean, pol), np.nan_to_num(asks(fault, pol))
            c0 = a0 * d + (1 - a0) * (clean["agent"] != y)
            c1 = a1 * d + (1 - a1) * (np.nan_to_num(fault["agent"]) != y)
            C[pol] = ((1 - w) * c0 + w * c1, ((1 - w) * a0 + w * a1).mean())
        for pol in POL:
            c, a = C[pol]

            def ci(x):
                b = [x[i].mean() for i in draws]
                return f"{x.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
            rows.append({"share faulted": q, "d": d, "policy": pol, "asks": round(float(a), 3), "cost": round(float(c.mean()), 3),
                         "minus never": ci(c - C["never"][0]), "minus random": ci(c - C["random"][0])})
T = pd.DataFrame(rows)
T.to_csv(out / "d20_ask_on_conflict_dev.csv", index=False)
pd.set_option("display.width", 220)
print(T.to_string(index=False))
