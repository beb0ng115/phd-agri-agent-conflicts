"""Pilot D21 (no new LLM calls): the calibrated ask band against the code rule of Pilot D20, on the bench of D19,
without and with a cap of 2 questions per day.

Trigger development hours that have a calibrated probability. Hours with agreeing paths also exist in the faulted
version of D19 (probe index pushed across the threshold); a share q of them is faulted (0, 0.1, 0.3; 300 random
assignments each, costs averaged per hour).
Calibration as everywhere in the log: logistic regression on (a_p0, a_pmean, a_vote, p_gb), trained online on the
compartment's past days (clean history); ask band tuned online on the same history for the given d. For a faulted
hour the four inputs are recomputed from the D19 calls and from the learned model on the corrupted features.
Policies:
  never (agent)             SYS agent decides every hour
  code rule                 ask when the path verdicts differ or agent != learned model; agent decides the rest
  calibrated band           ask when |p - 0.5| < band; calibrated decision on the rest
  calibrated band + conflict  as above, and also ask when the path verdicts differ
Cap: at most 2 questions per day, first come first served. The person is always right.
Usage: python calibrated_under_fault.py <timeseries_dir> <rt1_opt_dir>
"""
import json
import re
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
from sklearn.linear_model import LogisticRegression  # noqa: E402

import created_conflicts_lib as CL  # noqa: E402
import system as SY  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "calibrated_under_fault"
out.mkdir(exist_ok=True)
COLS, CAM, Hs = ["a_p0", "a_pmean", "a_vote", "p_gb"], "CAL agent + model tool", np.round(np.arange(0, 0.5, 0.05), 2)
F = pd.read_csv(root / "calibration_iter6.csv")
F = F[F.comp == "trigger"].dropna(subset=COLS).sort_values("t").reset_index(drop=True)
F["day"] = F["day"].astype(str)
C = SY.build(ts)
K = {}
for line in open(root / "created_conflicts" / "calls.jsonl"):
    r = json.loads(line)
    K[r["key"]] = r.get("raw") or ""


def part(pid, p):
    m = re.search(r"\{.*\}", K.get(f"{pid}|SYS conflict probe|{p}") or "", re.S)
    try:
        o = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return np.nan, np.nan
    d = str(o.get("decision", "")).lower()
    try:
        pr = float(o.get("p_dry"))
    except Exception:  # noqa: BLE001
        pr = np.nan
    return (1.0 if d == "water_now" else 0.0 if d == "no_water_now" else np.nan), pr


# faulted inputs of the calibrator
FA = {}
cases = {c.pid: c for c in C[(C.comp == "trigger") & C.scored & (C.day_no % 2 == 0) & (C.pv == C.wv)].itertuples()}
models = {}
for pid, c in cases.items():
    if f"{pid}|SYS conflict probe|primary" not in K:
        continue
    v = CL.probe_fault(c, float(C[C.comp == "trigger"].idx.std()))
    d0, p0 = part(pid, "revise") if f"{pid}|SYS conflict probe|revise" in K else part(pid, "primary")
    (d1, p1), (d2, p2) = part(pid, "ladder0"), part(pid, "ladder1")
    ps, ds = [x for x in (p0, p1, p2) if np.isfinite(x)], [x for x in (d0, d1, d2) if np.isfinite(x)]
    if c.day not in models:
        tr = C[(C.comp == "trigger") & (C.day < c.day)]
        models[c.day] = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(tr[SY.FEATS].values, tr.dry.values) if tr.dry.nunique() == 2 else None
    if models[c.day] is None:
        continue
    FA[pid] = {"a_p0": p0 if np.isfinite(p0) else 0.5, "a_pmean": np.mean(ps) if ps else 0.5, "a_vote": np.mean(ds) if ds else 0.5,
               "p_gb": float(models[c.day].predict_proba(np.array([[getattr(v, f) for f in SY.FEATS]], float))[0, 1])}


def loss(p, y, h, d):
    return np.where(np.abs(p - 0.5) < h, d, ((p >= 0.5).astype(int) != y).astype(float))


rows_h = []
for dy in sorted(F.day.unique()):
    tr, te = F[F.day < dy], F[F.day == dy]
    if tr.day.nunique() < 4 or tr.dry.nunique() < 2 or te.day_no.iloc[0] % 2:
        continue
    m = LogisticRegression(max_iter=1000).fit(tr[COLS].values, tr.dry.values)
    ptr = m.predict_proba(tr[COLS].values)[:, 1]                     # in-sample band tuning would differ from the log: use stored online p
    hist = tr.dropna(subset=[CAM])
    band = {d: float(min(Hs, key=lambda h: loss(hist[CAM].values, hist.dry.values, h, d).mean())) if len(hist) else 0.0 for d in (0.2, 0.35)}
    pc = m.predict_proba(te[COLS].values)[:, 1]
    for (i, r), p in zip(te.iterrows(), pc):
        f = FA.get(r.pid)
        rows_h.append({"pid": r.pid, "day": dy, "hour": r.hour, "dry": r.dry, "p clean": p, "p stored": r[CAM], "band 0.2": band[0.2], "band 0.35": band[0.35],
                       "agent clean": float(r.a_vote > 0.5), "model clean": float(r.p_gb >= 0.5), "conflict clean": float(r.pvd != r.wvd),
                       "has fault": f is not None,
                       "p fault": float(m.predict_proba(np.array([[f[c] for c in COLS]]))[0, 1]) if f else np.nan,
                       "agent fault": float(f["a_vote"] > 0.5) if f else np.nan, "model fault": float(f["p_gb"] >= 0.5) if f else np.nan})
H = pd.DataFrame(rows_h)
H.to_csv(out / "d21_hours.csv", index=False)
print(f"hours {len(H)} on {H.day.nunique()} days; with a faulted version {int(H['has fault'].sum())}; calibrator rebuilt vs stored, max abs difference {np.nanmax(np.abs(H['p clean'] - H['p stored'])):.4f}")
y = H.dry.values.astype(float)
POL = ["never (agent)", "code rule", "calibrated band", "calibrated band + conflict"]
rng = np.random.default_rng(0)
cl = H.day.values
u = np.unique(cl)
draws = [np.concatenate([np.where(cl == k)[0] for k in rng.choice(u, len(u))]) for _ in range(3000)]
dayidx = [np.where(cl == k)[0] for k in u]


def costs(isf, d, cap):
    p = np.where(isf, H["p fault"].values, H["p clean"].values)
    ag = np.where(isf, H["agent fault"].values, H["agent clean"].values)
    mo = np.where(isf, H["model fault"].values, H["model clean"].values)
    cf = np.where(isf, 1.0, H["conflict clean"].values)
    inband = np.abs(p - 0.5) < H[f"band {d}"].values
    trig = {"never (agent)": np.zeros(len(H), bool), "code rule": (cf == 1) | (ag != mo), "calibrated band": inband, "calibrated band + conflict": inband | (cf == 1)}
    res = {}
    for pol, a in trig.items():
        a = a.copy()
        if cap:
            for ix in dayidx:
                on = ix[a[ix]]
                a[on[cap:]] = False
        dec = ag if pol in ("never (agent)", "code rule") else (p >= 0.5).astype(float)
        res[pol] = (np.where(a, d, (dec != y).astype(float)), a.astype(float))
    return res


rows = []
for cap in (0, 2):
    for q in (0.0, 0.1, 0.3):
        for d in (0.2, 0.35):
            acc = {pol: [np.zeros(len(H)), np.zeros(len(H))] for pol in POL}
            reps = 1 if q == 0 else 300
            for _ in range(reps):
                isf = H["has fault"].values & (rng.random(len(H)) < q)
                for pol, (c, a) in costs(isf, d, cap).items():
                    acc[pol][0] += c / reps
                    acc[pol][1] += a / reps
            for pol in POL:
                c = acc[pol][0]

                def ci(x):
                    b = [x[i].mean() for i in draws]
                    return f"{x.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
                rows.append({"cap per day": cap or "none", "share faulted": q, "d": d, "policy": pol, "asks": round(float(acc[pol][1].mean()), 3), "cost": round(float(c.mean()), 3),
                             "minus never": ci(c - acc["never (agent)"][0]), "minus calibrated band": ci(c - acc["calibrated band"][0])})
T = pd.DataFrame(rows)
T.to_csv(out / "d21_calibrated_under_fault_dev.csv", index=False)
pd.set_option("display.width", 220)
print(T.to_string(index=False))
