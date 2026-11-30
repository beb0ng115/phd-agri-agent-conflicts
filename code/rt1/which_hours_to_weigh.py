"""Pilot D33 (no LLM; queue item E): with a budget of m weighed hours per day, WHICH hours should be weighed so
that the nearest-neighbour vote learns fastest? (Pilot D8 asked which hours to weigh to ESTIMATE the error and
found random hard to beat; learning is a different question.)

Policies for choosing today's m weighed hours, all online (today's choice uses labels of past days only):
  random          m random hours of the day (30 draws)
  fixed times     what a person would do: 13h (m=1); 9h and 15h (m=2); 9h, 13h and 16h (m=3)
  uncertain       the m hours of the day whose vote share is closest to 0.5 (needs the whole day: an upper bound
                  for an online rule), ties at random
  uncertain, first come   the first m hours of the day with a vote share between 0.25 and 0.75; the day's last
                  hours fill what is left
  rule vs vote    hours on which the label-free rule (index < 0.5) and the vote disagree, first come; filled as above
Decider: k-NN vote, k = 4, on the weighed hours of past days (label-free rule "index < 0.5" until 4 labels exist).
Trigger development hours, past-only probe index.
Usage: python which_hours_to_weigh.py <timeseries_dir> <rt1_opt_dir>
"""
import sys
import warnings
from pathlib import Path

ARGS = list(sys.argv)
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import refs_lib as RL  # noqa: E402
import system as SY  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "which_hours_to_weigh"
out.mkdir(exist_ok=True)
FE, K, DRAWS = SY.FEATS, 4, 30
C = RL.build_past(ts)
G = C[C.comp == "trigger"].sort_values("t").reset_index(drop=True)
days = sorted(G.day.unique())
X, y, hour = G[FE].values.astype(float), G.dry.values.astype(float), G.hour.values
rule = (G.idx.values < 0.5).astype(float)
test = G.scored.values & (G.day_no.values % 2 == 0) & (G.day_no.values >= 5)
FIXED = {1: [13], 2: [9, 15], 3: [9, 13, 16]}
rng = np.random.default_rng(0)


def run(policy, m):
    mask = np.zeros(len(G), bool)
    err = np.full(len(G), np.nan)
    for dy in days:
        te = np.where(G.day.values == dy)[0]
        past = np.where((G.day.values < dy) & mask)[0]
        allpast = np.where(G.day.values < dy)[0]
        if len(past) >= K and len(allpast):
            mu, sd = X[allpast].mean(axis=0), X[allpast].std(axis=0)
            sd[sd == 0] = 1
            dist = ((((X[te] - mu) / sd)[:, None, :] - ((X[past] - mu) / sd)[None, :, :]) ** 2).sum(axis=2)
            share = y[past][np.argsort(dist, axis=1)[:, :K]].mean(axis=1)
            dec = (share >= 0.5).astype(float)
        else:
            share, dec = np.full(len(te), 0.5), rule[te]
        err[te] = (dec != y[te]).astype(float)
        n = min(m, len(te))
        if policy == "random":
            pick = rng.choice(te, n, replace=False)
        elif policy == "fixed times":
            pick = te[np.isin(hour[te], FIXED[m])]
        elif policy == "uncertain":
            pick = te[np.lexsort((rng.random(len(te)), np.abs(share - 0.5)))[:n]]
        else:
            flag = ((share >= 0.25) & (share <= 0.75)) if policy == "uncertain, first come" else (dec != rule[te])
            first = te[flag][:n]
            rest = [i for i in te[::-1] if i not in set(first)][:n - len(first)]
            pick = np.concatenate([first, np.array(rest, dtype=int)])
        mask[pick] = True
    return err[test], float(y[mask].mean()) if mask.any() else np.nan, int(mask.sum())


cl = G.day.astype(str).values[test]
u = np.unique(cl)
draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]
rows = []
for m in (1, 2, 3):
    R = {}
    for pol in ("random", "fixed times", "uncertain", "uncertain, first come", "rule vs vote"):
        runs = [run(pol, m) for _ in range(DRAWS if pol != "fixed times" else 1)]
        R[pol] = (np.mean([r[0] for r in runs], axis=0), [r[0].mean() for r in runs], np.mean([r[1] for r in runs]), runs[0][2])
    for pol, (per, errs, ys, nl) in R.items():
        d = per - R["random"][0]
        b = [d[i].mean() for i in draws]
        rows.append({"weighed hours per day": m, "policy": pol, "error": round(float(np.mean(errs)), 3), "range over draws": f"{min(errs):.3f}-{max(errs):.3f}" if len(errs) > 1 else "",
                     "minus random": f"{d.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]", "share short among weighed hours": round(float(ys), 3), "labels by the end": nl})
T = pd.DataFrame(rows)
T.to_csv(out / "d33_which_hours_dev.csv", index=False)
pd.set_option("display.width", 220)
print(f"Trigger development hours: {int(test.sum())} on {len(u)} days; share short {y[test].mean():.3f}; label-free rule alone {(rule[test] != y[test]).mean():.3f}; all labels 0.231 (Pilot D28)")
print(T.to_string(index=False))
