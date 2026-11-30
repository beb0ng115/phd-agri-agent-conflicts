"""Batch 27 Nov, B1 (no LLM) and B3: Kanban WIP limit on operator asks, and Definition of Ready.

B1  The operator can take at most K "ask" work orders per compartment-day. System: calibrated agent + model
    tool (Iter 6 probabilities). Policies for spending the K tokens within a day, all online (hour by hour):
      first-come   ask whenever the probability is inside the online-tuned band and a token is left
      reserve      ask only if inside a narrower band = the K/11 most uncertain share of past days' hours
      random       ask K random hours (control)
      hindsight    the K most uncertain hours of the day (upper bound, not online)
    Cost per decision = errors + asks * d, person right with probability q.
B3  Definition of Ready: error of each decider on hours whose inputs raise a validity flag vs clean hours;
    value of routing flagged hours to the person.
Usage: python kanban_wip.py <timeseries_dir> <rt1_opt_dir>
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

import system as SY  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
F = pd.read_csv(root / "calibration_iter6.csv")
Cc = "CAL agent + model tool"
F = F[F[Cc].notna()].sort_values(["comp", "t"]).copy()
F["u"] = (F[Cc] - 0.5).abs()                       # small = uncertain
F["wrong"] = ((F[Cc] >= 0.5).astype(int) != F.dry).astype(float)
rng = np.random.default_rng(0)
H = np.round(np.arange(0, 0.5, 0.05), 2)
rows = []
for d, q in ((0.2, 1.0), (0.2, 0.9), (0.35, 1.0)):
    ask_cost = d + (1 - q)
    for K in (1, 2, 3, 5, 11):
        tot = {p: [] for p in ("first-come", "reserve", "random", "hindsight")}
        asks = {p: [] for p in tot}
        for comp in F.comp.unique():
            G = F[F.comp == comp]
            for dy in sorted(G.day.unique()):
                tr, te = G[G.day < dy], G[G.day == dy]
                if tr.day.nunique() < 3 or te.day_no.iloc[0] % 2:
                    continue
                h = min(H, key=lambda h: np.where(tr.u.values < h, ask_cost, tr.wrong.values).mean())
                thr = min(h, np.quantile(tr.u.values, min(1.0, K / 11)))      # reserve: only the K/11 most uncertain share
                u, w = te.u.values, te.wrong.values
                def run(mask_fn):
                    left, a = K, np.zeros(len(u), bool)
                    for i in range(len(u)):
                        if left > 0 and mask_fn(i):
                            a[i], left = True, left - 1
                    return a
                pol = {"first-come": run(lambda i: u[i] < h), "reserve": run(lambda i: u[i] < thr)}
                r = np.zeros(len(u), bool); r[rng.choice(len(u), min(K, len(u)), replace=False)] = True
                pol["random"] = r
                hs = np.zeros(len(u), bool); hs[np.argsort(u)[:K]] = True
                hs &= u < h                                                   # hindsight never asks outside the band
                pol["hindsight"] = hs
                for p, a in pol.items():
                    tot[p] += list(np.where(a, ask_cost, w)); asks[p] += list(a)
        for p in tot:
            rows.append({"d": d, "person right q": q, "K per day": K if K < 11 else "no limit", "policy": p, "n": len(tot[p]),
                         "asks share": round(np.mean(asks[p]), 2), "cost": round(np.mean(tot[p]), 3)})
T = pd.DataFrame(rows)
T.to_csv(root / "kanban" / "b1_wip_limit_dev.csv", index=False)
pd.set_option("display.width", 200)
print("B1 — never asking costs", round(F[(F.day_no % 2 == 0)].wrong.mean(), 3), "(dev cases with a calibrated probability)")
print(T.pivot_table(index=["d", "person right q", "K per day"], columns="policy", values="cost", sort=False).to_string())
print(T[T.policy == "first-come"].pivot_table(index=["d", "person right q"], columns="K per day", values="asks share", sort=False).to_string())

# B3 Definition of Ready
C = SY.build(ts)
C["flagged"] = C["flags"].map(lambda x: len(x) > 0)
C["n_flags"] = C["flags"].map(len)
D = F.merge(C[["pid", "flagged", "n_flags"]], on="pid")
D = D[D.day_no % 2 == 0]
D["sys_wrong"] = ((D.a_vote > 0.5).astype(int) != D.dry).astype(float)
D["gb_wrong"] = ((D.p_gb >= 0.5).astype(int) != D.dry).astype(float)
print("\nB3 — Definition of Ready (dev): share of hours with at least one input flag:", round(D.flagged.mean(), 3))
print(D.groupby("flagged").agg(n=("pid", "size"), calibrated_system_error=("wrong", "mean"), SYS_error=("sys_wrong", "mean"),
                              model_error=("gb_wrong", "mean"), uncertainty=("u", "mean")).round(3).to_string())
kinds = pd.Series([f.rsplit("_", 1)[-1] if f.startswith("p") else f for fl in C.loc[C.pid.isin(D.pid), "flags"] for f in fl]).value_counts()
print("flag types:", kinds.to_dict())
for d in (0.2, 0.35):
    base = D.wrong.mean()
    routed = np.where(D.flagged, d, D.wrong).mean()
    print(f"d={d}: never ask {base:.3f} | route flagged hours to the person {routed:.3f}")
