"""Pilot D10 (no new LLM calls): do different models fail on the same hours?

Source practice: measuring error correlation before trusting disagreement or ensembles (Kim et al., ICML 2025:
models share wrong answers far more than independence predicts). Farm analogue: six LLM agents (primary agent,
same evidence package, seed 1: Mistral Small 3.2, Qwen3-235B, Llama 3.3 70B, Gemma 3 27B, Gemini 2.5 Flash,
GPT-4.1-mini) and the learned model, on the DEVELOPMENT days.
Reported: pairwise error correlation; P(B wrong | A wrong) against B's base error; distribution of the number of
agents wrong per hour against what independence would give; majority vote of the six; disagreement among the six
as an ask signal against (a) the learned model's own uncertainty on the same number of hours and (b) disagreement
among six bootstrap copies of the learned model (same information six times).
Usage: python error_correlation.py <timeseries_dir> <rt1_opt_dir>
"""
import json
import re
import sys
import warnings
from itertools import combinations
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
VM = root / "validation_models"
SRC = {"mistral": (root.parent / "rt1_system" / "calls.jsonl", "SYS"), "qwen": (root.parent / "rt1_ext" / "calls.jsonl", "SYS[qwen]")}
for t in ("llama33", "gemma27", "gemini", "gpt41mini"):
    SRC[t] = (VM / t / "calls.jsonl", f"PRIM {t} seed1")


def load(path, cfg, pids):
    K = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if f"|{cfg}|" in r["key"]:
            K[r["key"]] = r.get("raw") or ""
    out = []
    for p in pids:
        raw = K.get(f"{p}|{cfg}|revise") or K.get(f"{p}|{cfg}|primary") or ""
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            o = json.loads(m.group(0))
            d = str(o.get("decision", "")).lower()
            out.append(1.0 if d == "water_now" else 0.0 if d == "no_water_now" else np.nan)
        except Exception:  # noqa: BLE001
            out.append(np.nan)
    return np.array(out)


C = SY.build(ts).sort_values("t").reset_index(drop=True)
F = pd.read_csv(root / "calibration_iter6.csv")
D = F[(F.day_no % 2 == 0)].dropna(subset=["p_gb"]).copy()
for t, (path, cfg) in SRC.items():
    D[t] = load(path, cfg, D.pid.values)
models = list(SRC)
D = D.dropna(subset=models).copy()
y = D.dry.values
E = pd.DataFrame({t: (D[t].values != y).astype(float) for t in models})
E["learned model"] = ((D.p_gb >= 0.5).astype(float).values != y).astype(float)
print(f"development hours with an answer from all six agents: {len(D)}")
print("error rate:", E.mean().round(3).to_dict())
print("\npairwise correlation of errors:")
print(E.corr().round(2).to_string())
rows = []
for a, b in combinations(E.columns, 2):
    both = (E[a] == 1) & (E[b] == 1)
    rows.append({"A": a, "B": b, "P(B wrong | A wrong)": round(E.loc[E[a] == 1, b].mean(), 3), "B base error": round(E[b].mean(), 3),
                 "P(both wrong)": round(both.mean(), 3), "if independent": round(E[a].mean() * E[b].mean(), 3)})
T = pd.DataFrame(rows)
T.to_csv(root / "error_correlation" / "d10_pairs_dev.csv", index=False)
aa = T[~T.A.eq("learned model") & ~T.B.eq("learned model")]
am = T[T.A.eq("learned model") | T.B.eq("learned model")]
print(f"\nagent-agent pairs (15): mean P(B wrong | A wrong) {aa['P(B wrong | A wrong)'].mean():.3f} vs mean base error {aa['B base error'].mean():.3f}; "
      f"mean P(both wrong) {aa['P(both wrong)'].mean():.3f} vs {aa['if independent'].mean():.3f} if independent")
print(f"agent-model pairs (6): mean P(model wrong | agent wrong) {am['P(B wrong | A wrong)'].mean():.3f} vs model base error {E['learned model'].mean():.3f}")
k = E[models].sum(axis=1)
p = E[models].mean().values
# distribution of the number wrong under independence (Poisson-binomial by convolution)
dist = np.array([1.0])
for q in p:
    dist = np.convolve(dist, [1 - q, q])
obs = k.value_counts(normalize=True).reindex(range(7), fill_value=0).values
print("\nnumber of agents wrong per hour (0..6): observed", np.round(obs, 3).tolist())
print("                                   if independent", np.round(dist, 3).tolist())
maj = (D[models].mean(axis=1) > 0.5).astype(float).values
tie = (D[models].mean(axis=1) == 0.5).values
print(f"majority vote of the six agents: error {np.where(tie, 0.5, maj != y).mean():.3f} (best single agent {E[models].mean().min():.3f}, learned model {E['learned model'].mean():.3f})")
# disagreement among agents as an ask signal
split = np.minimum(D[models].sum(axis=1).values, 6 - D[models].sum(axis=1).values)        # 0 = unanimous ... 3 = 3 vs 3
rng = np.random.default_rng(0)
cl = (D.comp + "|" + D.day.astype(str)).values
u = np.unique(cl)
e_gb = E["learned model"].values
# control: six bootstrap copies of the learned model (same information six times)
B = np.zeros((len(D), 6))
pos = {pid: i for i, pid in enumerate(D.pid)}
for comp in SY.COMPS:
    for dy in sorted(C[C.comp == comp].day.unique())[3:]:
        tr, te = C[(C.comp == comp) & (C.day < dy)], C[(C.comp == comp) & (C.day == dy) & C.pid.isin(D.pid)]
        if tr.dry.nunique() < 2 or te.empty:
            continue
        for j in range(6):
            bs = tr.iloc[rng.integers(0, len(tr), len(tr))]
            if bs.dry.nunique() < 2:
                bs = tr
            pr = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=j).fit(bs[SY.FEATS].values, bs.dry.values).predict(te[SY.FEATS].values)
            for pid, v in zip(te.pid, pr):
                B[pos[pid], j] = v
bsplit = np.minimum(B.sum(axis=1), 6 - B.sum(axis=1))
out = []
for name, sig in (("agents not unanimous", split >= 1), ("agents split 2-4 or 3-3", split >= 2), ("bootstrap copies of the model not unanimous", bsplit >= 1)):
    n = int(sig.sum())
    conf = np.zeros(len(D), bool)
    conf[np.argsort(np.abs(D.p_gb.values - 0.5), kind="stable")[:n]] = True
    rnd = np.zeros(len(D), bool)
    rnd[rng.choice(len(D), n, replace=False)] = True
    def gap(s):
        bs = []
        for _ in range(2000):
            idx = np.concatenate([np.where(cl == kk)[0] for kk in rng.choice(u, len(u))])
            if s[idx].any() and (~s[idx]).any():
                bs.append(e_gb[idx][s[idx]].mean() - e_gb[idx][~s[idx]].mean())
        return f"{e_gb[s].mean():.3f} vs {e_gb[~s].mean():.3f}; gap {e_gb[s].mean() - e_gb[~s].mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"
    out.append({"signal": name, "fires": round(sig.mean(), 3), "learned-model error when it fires vs not": gap(sig),
                "cost d=0.2: decide with the model, ask when it fires": round(np.where(sig, 0.2, e_gb).mean(), 3),
                "same number of asks by the model's own uncertainty": round(np.where(conf, 0.2, e_gb).mean(), 3),
                "same number at random": round(np.where(rnd, 0.2, e_gb).mean(), 3)})
S = pd.DataFrame(out)
S.to_csv(root / "error_correlation" / "d10_disagreement_dev.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 70)
print("\n" + S.T.to_string(header=False))
print("never asking, learned model:", round(e_gb.mean(), 3))
