"""Pilot D7 (no LLM): what to ask — which single extra observation is worth most, and does choosing it per
situation beat always asking for the same one?

Source practice: selecting clarification questions by value and answerability (Vijayvargiya et al., ICML 2026,
arXiv 2604.14624; rank not verified). Farm analogue on recorded data: start from what is always available (hour of
day, radiation so far) and allow ONE extra observation per decision hour, revealed on request:
  P  substrate probes        (wetness index, probe change over 3 h)
  L  irrigation log          (hours since last shot, irrigation minutes today)
  D  drain measurement       (drain today)
Deciders are the learned model (gradient boosting) trained online on each subset of channels.
Policies: none; always P; always L; always D; random; selector = the channel that had the lowest error at this
hour of day on past days (online); hindsight = best channel for the case (upper bound, not usable); all three.
Dev days; error at p >= 0.5; paired day-block bootstrap.
Usage: python what_to_ask.py <timeseries_dir> <rt1_opt_dir>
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
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402

import system as SY  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
C = SY.build(ts).sort_values("t").reset_index(drop=True)
BASE = ["hour", "rad"]
CH = {"P": ["idx", "dprobe"], "L": ["h", "irr"], "D": ["drain"]}
SETS = {"none": BASE, "P": BASE + CH["P"], "L": BASE + CH["L"], "D": BASE + CH["D"], "all": BASE + CH["P"] + CH["L"] + CH["D"]}
P = {k: pd.Series(np.nan, index=C.index) for k in SETS}
for comp in SY.COMPS:
    for dy in sorted(C[C.comp == comp].day.unique())[3:]:
        tr, te = C[(C.comp == comp) & (C.day < dy)], C[(C.comp == comp) & (C.day == dy)]
        if tr.dry.nunique() < 2:
            continue
        for k, cols in SETS.items():
            P[k].loc[te.index] = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(
                tr[cols].values, tr.dry.values).predict_proba(te[cols].values)[:, 1]
# control for the hindsight bound: three copies of the all-channel model trained on bootstrap resamples of the past
# cases (same information three times); "best of three tries" is low even without complementary information
B = {j: pd.Series(np.nan, index=C.index) for j in range(3)}
brng = np.random.default_rng(1)
for comp in SY.COMPS:
    for dy in sorted(C[C.comp == comp].day.unique())[3:]:
        tr, te = C[(C.comp == comp) & (C.day < dy)], C[(C.comp == comp) & (C.day == dy)]
        if tr.dry.nunique() < 2:
            continue
        for j in range(3):
            bs = tr.iloc[brng.integers(0, len(tr), len(tr))]
            if bs.dry.nunique() < 2:
                bs = tr
            B[j].loc[te.index] = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=j).fit(
                bs[SETS["all"]].values, bs.dry.values).predict_proba(te[SETS["all"]].values)[:, 1]
G = C.copy()
for j in range(3):
    G[f"e_boot{j}"] = ((B[j] >= 0.5).astype(float) != G.dry).astype(float)
G["e_bootbest"] = G[["e_boot0", "e_boot1", "e_boot2"]].min(axis=1)
for k in SETS:
    G["p_" + k] = P[k]
    G["e_" + k] = ((P[k] >= 0.5).astype(float) != G.dry).astype(float)
G = G.dropna(subset=["p_" + k for k in SETS])
rng = np.random.default_rng(0)
G["e_random"] = [G.loc[i, "e_" + rng.choice(list(CH))] for i in G.index]
sel, selc = pd.Series(np.nan, index=G.index), pd.Series("", index=G.index)
unc = pd.Series("", index=G.index)
for comp in SY.COMPS:
    Gc = G[G.comp == comp]
    for dy in sorted(Gc.day.unique()):
        past, te = Gc[Gc.day < dy], Gc[Gc.day == dy]
        for i, r in te.iterrows():
            ph = past[past.hour == r.hour]
            best = min(CH, key=lambda k: ph["e_" + k].mean()) if len(ph) >= 5 else "P"
            sel.loc[i], selc.loc[i] = r["e_" + best], best
G["e_selector"], G["chosen"] = sel, selc
G["e_hindsight"] = G[["e_P", "e_L", "e_D"]].min(axis=1)
D = G[G.scored & (G.day_no % 2 == 0)].copy()
cl = (D.comp + "|" + D.day.astype(str)).values
u = np.unique(cl)


def ci(diff):
    bs = [np.concatenate([diff[cl == k] for k in rng.choice(u, len(u))]).mean() for _ in range(3000)]
    return f"{diff.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"


names = [("none", "no extra observation (hour, radiation only)"), ("P", "always the probes"), ("L", "always the irrigation log"), ("D", "always the drain"),
         ("random", "a random one of the three"), ("selector", "selector: best channel for this hour on past days"),
         ("hindsight", "hindsight best of the three (upper bound)"), ("all", "all three (current system)"),
         ("boot0", "control: all-channel model, bootstrap copy"), ("bootbest", "control: hindsight best of three bootstrap copies (same information)")]
rows = []
for k, lab in names:
    e = D["e_" + k].values
    r = {"policy": lab, "n": len(D), "error": round(e.mean(), 3), "vs none": ci(e - D.e_none.values), "vs always probes": ci(e - D.e_P.values), "vs all three": ci(e - D.e_all.values)}
    for comp in SY.COMPS:
        r[comp] = round(e[(D.comp == comp).values].mean(), 3)
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(root / "what_to_ask" / "d7_what_to_ask_dev.csv", index=False)
pd.set_option("display.width", 250)
print(T.to_string(index=False))
print("\nselector's choices on dev:", D.chosen.value_counts(normalize=True).round(2).to_dict())
print("by compartment:", {c: D[D.comp == c].chosen.value_counts(normalize=True).round(2).to_dict() for c in SY.COMPS})
print("share of dev hours where exactly one channel would have been right:", round(float((D[['e_P', 'e_L', 'e_D']].sum(axis=1) == 2).mean()), 3),
      "| none right:", round(float((D[['e_P', 'e_L', 'e_D']].sum(axis=1) == 3).mean()), 3), "| all three right:", round(float((D[['e_P', 'e_L', 'e_D']].sum(axis=1) == 0).mean()), 3))
