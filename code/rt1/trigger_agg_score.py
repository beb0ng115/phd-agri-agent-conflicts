"""Pilot D17 scoring: SYS with summarised probes (mean / lowest / highest) vs SYS as is, three seeds each,
Trigger development days. Outcome with the system's own ask rule, forced majority decision, seed spread and
between-seed agreement. Usage: python trigger_agg_score.py <rt1_opt_dir>
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
out = root / "trigger_agg"
F = pd.read_csv(root / "calibration_iter6.csv")
D = F[(F.day_no % 2 == 0) & (F.comp == "trigger")].dropna(subset=["p_gb"]).copy()
y = D.dry.values
K = {}
for f in (out / "calls.jsonl", root.parent / "rt1_system" / "calls.jsonl"):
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


def forced(cfg):
    v = np.array([[d_of(p, cfg, part) for part in ("primary", "ladder0", "ladder1")] for p in D.pid])
    rev = np.array([d_of(p, cfg, "revise") for p in D.pid])
    v[:, 0] = np.where(np.isfinite(rev), rev, v[:, 0])
    return (np.nanmean(v, axis=1) > 0.5).astype(float)


R = pd.concat([pd.read_csv(out / "outcomes.csv"), pd.read_csv(root.parent / "rt1_system" / "outcomes.csv").query("config == 'SYS'")])
cl = D.day.astype(str).values
u = np.unique(cl)
rng = np.random.default_rng(0)
rows, fd = [], {}
for cfg in ("SYS", "SYS seed2", "SYS seed3", "SYS agg probes seed1", "SYS agg probes seed2", "SYS agg probes seed3"):
    g = R[R.config == cfg].drop_duplicates("pid").set_index("pid").reindex(D.pid)
    a = (g.outcome.astype(str) == "deferred").values
    o = pd.to_numeric(g.outcome, errors="coerce").values
    fd[cfg] = forced(cfg)
    rows.append({"config": cfg, "n": len(D), "forced error": round(float((fd[cfg] != y).mean()), 3), "asks": round(a.mean(), 3),
                 "error on decided": round(float((o[~a] != y[~a]).mean()), 3), "cost d=0.2": round(np.where(a, 0.2, (o != y).astype(float)).mean(), 3)})
T = pd.DataFrame(rows)
orig, agg = ["SYS", "SYS seed2", "SYS seed3"], [f"SYS agg probes seed{i}" for i in (1, 2, 3)]
eo = np.mean([(fd[c] != y).astype(float) for c in orig], axis=0)
ea = np.mean([(fd[c] != y).astype(float) for c in agg], axis=0)
bs = [np.concatenate([(ea - eo)[cl == k] for k in rng.choice(u, len(u))]).mean() for _ in range(3000)]
em = ((D.p_gb >= 0.5).astype(float).values != y).astype(float)
bm = [np.concatenate([(ea - em)[cl == k] for k in rng.choice(u, len(u))]).mean() for _ in range(3000)]
T.to_csv(out / "d17_trigger_agg_dev.csv", index=False)
pd.set_option("display.width", 200)
print(T.to_string(index=False))
agree = lambda cs: float(np.mean((fd[cs[0]] == fd[cs[1]]) & (fd[cs[1]] == fd[cs[2]])))  # noqa: E731
print(f"\nforced error, mean of three seeds: original {eo.mean():.3f} (range {max((fd[c] != y).mean() for c in orig) - min((fd[c] != y).mean() for c in orig):.3f}) | "
      f"summarised probes {ea.mean():.3f} (range {max((fd[c] != y).mean() for c in agg) - min((fd[c] != y).mean() for c in agg):.3f})")
print(f"summarised minus original: {(ea - eo).mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] | summarised minus learned model ({em.mean():.3f}): "
      f"{(ea - em).mean():+.3f} [{np.percentile(bm, 2.5):+.3f}, {np.percentile(bm, 97.5):+.3f}]")
print(f"all three seeds give the same forced decision: original {agree(orig):.3f} | summarised probes {agree(agg):.3f}")
