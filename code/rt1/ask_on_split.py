"""Pilot D4: is disagreement between repeated runs of the same agent a better signal for asking a person than
the agent's probability? Trigger development days, existing calls only (SYS seeds 1-3 from Pilot D17).

Every arm asks on the same number of hours N (= hours on which the three seeds do not all give the same forced
decision). Unasked hours take seed 1's forced decision in every arm, so arms differ only in WHICH hours are asked.
Ties in a ranking are shared equally (fractional ask weight), so nothing depends on a random tie-break.
Extra rows: calibrated arms using their own decision on the unasked hours.
Usage: python ask_on_split.py <rt1_opt_dir>
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
out = root / "ask_on_split"
out.mkdir(exist_ok=True)
F = pd.read_csv(root / "calibration_iter6.csv")
CA, CM, CAM = "CAL agent only (p_dry, votes)", "CAL model tool only (p_gb)", "CAL agent + model tool"
D = F[(F.day_no % 2 == 0) & (F.comp == "trigger")].dropna(subset=["p_gb", CA, CM, CAM, "a_p0"]).copy()
y = D.dry.values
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


def votes(cfg):
    v = np.array([[d_of(p, cfg, part) for part in ("primary", "ladder0", "ladder1")] for p in D.pid])
    rev = np.array([d_of(p, cfg, "revise") for p in D.pid])
    v[:, 0] = np.where(np.isfinite(rev), rev, v[:, 0])
    return np.nanmean(v, axis=1)


V = {c: votes(c) for c in ("SYS", "SYS seed2", "SYS seed3")}
fd = {c: (v > 0.5).astype(float) for c, v in V.items()}
dec1 = fd["SYS"]
err1 = (dec1 != y).astype(float)
split = ~((fd["SYS"] == fd["SYS seed2"]) & (fd["SYS seed2"] == fd["SYS seed3"]))
N, n = int(split.sum()), len(D)


def weights(score):
    """Ask weight per hour: the N lowest scores are asked; hours tied at the cut share what is left."""
    s = np.round(np.asarray(score, float), 9)
    cut = np.sort(s)[N - 1]
    w = (s < cut).astype(float)
    tie = s == cut
    w[tie] = (N - w.sum()) / tie.sum()
    return w


nine = np.mean([V[c] for c in V], axis=0)
arms = {
    "seeds split (3 runs of SYS)": split.astype(float),
    "random hours": np.full(n, N / n),
    "models inside one run split (seed 1 vote share)": weights(np.abs(V["SYS"] - 0.5)),
    "vote share over 3 runs x 3 models": weights(np.abs(nine - 0.5)),
    "stated probability of the primary agent": weights(np.abs(D.a_p0.values - 0.5)),
    "calibrated agent": weights(np.abs(D[CA].values - 0.5)),
    "learned model p_gb": weights(np.abs(D.p_gb.values - 0.5)),
    "calibrated agent + model": weights(np.abs(D[CAM].values - 0.5)),
    "hindsight (ask exactly where seed 1 errs)": weights(1 - err1 + 1e-6 * np.arange(n)),
}
own = {"calibrated agent": CA, "calibrated agent + model": CAM}
cl = D.day.astype(str).values
u = np.unique(cl)
rng = np.random.default_rng(0)
draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]
cost = lambda w, e, d: w * d + (1 - w) * e  # noqa: E731
ref = arms["seeds split (3 runs of SYS)"]
rows = []
for name, w in arms.items():
    r = {"ask signal": name, "asks": round(w.mean(), 3), "share of seed-1 errors asked": round(float((w * err1).sum() / err1.sum()), 3),
         "error on asked hours": round(float((w * err1).sum() / w.sum()), 3)}
    for d in (0.2, 0.35):
        c = cost(w, err1, d)
        diff = c - cost(ref, err1, d)
        b = [diff[i].mean() for i in draws]
        r[f"cost d={d}"] = round(c.mean(), 3)
        r[f"minus seeds split d={d}"] = f"{diff.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
    rows.append(r)
    if name in own:
        e = ((D[own[name]].values >= 0.5).astype(float) != y).astype(float)
        r2 = {"ask signal": name + ", own decision on the rest", "asks": round(w.mean(), 3)}
        for d in (0.2, 0.35):
            c = cost(w, e, d)
            diff = c - cost(ref, err1, d)
            b = [diff[i].mean() for i in draws]
            r2[f"cost d={d}"] = round(c.mean(), 3)
            r2[f"minus seeds split d={d}"] = f"{diff.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
        rows.append(r2)
T = pd.DataFrame(rows)
T.to_csv(out / "d4_ask_on_split_dev.csv", index=False)
pd.set_option("display.width", 260)
pd.set_option("display.max_colwidth", 60)
print(f"Trigger development days: {n} hours on {len(u)} days; seeds split on {N} hours ({N / n:.3f}); seed-1 forced error {err1.mean():.3f} (never asking)")
g = err1[split].mean() - err1[~split].mean()
b = [err1[i][split[i]].mean() - err1[i][~split[i]].mean() for i in draws]
print(f"seed-1 error where seeds split {err1[split].mean():.3f} vs where they agree {err1[~split].mean():.3f}: gap {g:+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]")
print(T.to_string(index=False))
