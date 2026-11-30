"""Validation across models, as pre-registered in writing/reports/rt1-validation-models-prereg-2026-11.md
(frozen 27 Nov 2026, commit 9861719). Scores every model of the panel that has finished, on the ODD days.

Per model: M1 calibration + ask band vs raw primary agent; M1b agent + model vs model alone; M2 backlog vs
no-agent control; M3 real vs shuffled labels; M5 Kanban K = 2; M6 single-view agents; M7 seed range.
Usage: python validation_models.py <timeseries_dir> <rt1_opt_dir>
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
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import system as SY  # noqa: E402
from criteria_audit import hits  # noqa: E402

FEATS, X, NMIN = SY.FEATS, 0.85, 5
ts, root = ARGS[1], Path(ARGS[2])
VM = root / "validation_models"
C = SY.build(ts).sort_values("t").reset_index(drop=True)
F = pd.read_csv(root / "calibration_iter6.csv")
F["day"] = F["day"].astype(str)
F["sys_dec"], F["gb_dec"] = (F.a_vote > 0.5).astype(float), (F.p_gb >= 0.5).astype(float)
rng = np.random.default_rng(2026)
Hh = np.round(np.arange(0, 0.5, 0.05), 2)

# where each model's answers and plans live: (calls file, key template for seed s) ; views ; plans
SRC = {
    "mistral": {"prim": {1: (root.parent / "rt1_system" / "calls.jsonl", "SYS"), 2: (root / "validation" / "calls.jsonl", "SYS seed2"), 3: (root / "validation" / "calls.jsonl", "SYS seed3")},
                "view": (root / "validation" / "calls.jsonl", "VIEW {v} seed1"), "plan": (root / "plan_exec" / "exec_mistral.csv", "mistral")},
    "qwen": {"prim": {1: (root.parent / "rt1_ext" / "calls.jsonl", "SYS[qwen]"), 2: (VM / "qwen" / "odd" / "calls.jsonl", "PRIM qwen seed2"), 3: (VM / "qwen" / "odd" / "calls.jsonl", "PRIM qwen seed3")},
             "view": (VM / "qwen" / "odd" / "calls.jsonl", "VIEW {v} qwen"), "plan": (root / "plan_exec" / "exec_qwen3.csv", "qwen3")},
}
for t in ("llama33", "gemma27", "gemini", "gpt41mini"):
    SRC[t] = {"prim": {1: (VM / t / "calls.jsonl", f"PRIM {t} seed1"), 2: (VM / t / "odd" / "calls.jsonl", f"PRIM {t} seed2"), 3: (VM / t / "odd" / "calls.jsonl", f"PRIM {t} seed3")},
              "view": (VM / t / "odd" / "calls.jsonl", "VIEW {v} " + t),
              "plan": ((root / "plan_samples" / "exec_geminis1.csv", "geminis1") if t == "gemini" else (VM / t / "plans" / f"exec_{t}s1.csv", f"{t}s1"))}
_cache = {}


def calls(path):
    if path not in _cache:
        d = {}
        if Path(path).exists():
            for line in open(path):
                try:
                    r = json.loads(line)
                    d[r["key"]] = r.get("raw") or ""
                except Exception:  # noqa: BLE001
                    pass
        _cache[path] = d
    return _cache[path]


def ans(K, pid, cfg):
    raw = K.get(f"{pid}|{cfg}|revise") or K.get(f"{pid}|{cfg}|primary") or ""
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        o = json.loads(m.group(0))
        d = str(o.get("decision", "")).lower()
        return (1.0 if d == "water_now" else 0.0 if d == "no_water_now" else np.nan), float(o.get("p_dry")), bool(o.get("escalate"))
    except Exception:  # noqa: BLE001
        return np.nan, np.nan, True


def boot(diff, cl, n=3000):
    u = np.unique(cl)
    bs = [np.concatenate([diff[cl == k] for k in rng.choice(u, len(u))]).mean() for _ in range(n)]
    return f"{diff.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]", float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def online_cal(G, cols):
    p = pd.Series(np.nan, index=G.index)
    for comp in G.comp.unique():
        for dy in sorted(G[G.comp == comp].day.unique()):
            tr, te = G[(G.comp == comp) & (G.day < dy)], G[(G.comp == comp) & (G.day == dy)]
            if tr.day.nunique() < 4 or tr.dry.nunique() < 2:
                continue
            p.loc[te.index] = LogisticRegression(max_iter=500).fit(tr[cols].values, tr.dry.values).predict_proba(te[cols].values)[:, 1]
    return p


def band_cost(G, col, d=0.2):
    loss, asked = pd.Series(np.nan, index=G.index), pd.Series(False, index=G.index)
    for comp in G.comp.unique():
        for dy in sorted(G[G.comp == comp].day.unique()):
            tr, te = G[(G.comp == comp) & (G.day < dy) & G[col].notna()], G[(G.comp == comp) & (G.day == dy) & G[col].notna()]
            if tr.day.nunique() < 3 or te.empty:
                continue
            L = lambda g, h: np.where(np.abs(g[col].values - 0.5) < h, d, ((g[col].values >= 0.5).astype(int) != g.dry.values).astype(float))  # noqa: E731
            h = min(Hh, key=lambda h: L(tr, h).mean())
            loss.loc[te.index] = L(te, h)
            asked.loc[te.index] = np.abs(te[col].values - 0.5) < h
    return loss, asked


def backlog(exec_path, tag):
    A = pd.read_csv(exec_path).rename(columns=lambda c: c.replace(tag + "_", ""))
    L = A.merge(C[["pid", "comp", "day", "hour"]], on="pid")[["comp", "day", "hour", "ac", "plan_dec"]].dropna(subset=["ac", "plan_dec"])
    L = L[L.ac != ""]
    res, ctl = {}, {}
    prng = np.random.default_rng(0)
    for (comp, hour), Gr in C.groupby(["comp", "hour"]):
        Gr = Gr.sort_values("day")
        yy, days = Gr.dry.values, Gr.day.values
        for j, pid in enumerate(Gr.pid.values):
            past = np.where(days < days[j])[0]
            if len(past) >= NMIN:
                maj = float(yy[past].mean() >= 0.5)
                if float((yy[past] == maj).mean()) >= X:
                    ctl[pid] = maj
        B = L[(L.comp == comp) & (L.hour == hour)].sort_values("day").drop_duplicates(["ac", "plan_dec"])
        if B.empty:
            continue
        rows = [dict(zip(FEATS, r)) for r in Gr[FEATS].astype(float).itertuples(index=False)]
        try:
            M = np.array([hits(ac, rows) for ac in B.ac])
        except ValueError:
            continue
        bdays, bdec = B.day.values, B.plan_dec.values
        ysh = prng.permutation(yy)
        for j, pid in enumerate(Gr.pid.values):
            past = days < days[j]
            best = {"real": None, "placebo": None}
            for i in np.where((bdays <= days[j]) & M[:, j])[0]:
                m_ = M[i] & past
                n = int(m_.sum())
                if n < NMIN:
                    continue
                for key, lab in (("real", yy), ("placebo", ysh)):
                    r = float((lab[m_] == bdec[i]).mean())
                    if r >= X and (best[key] is None or (r, n) > best[key][:2]):
                        best[key] = (r, n, bdec[i])
            res[pid] = {k: (b[2] if b else np.nan) for k, b in best.items()}
    return res, ctl


rows = []
for tag, src in SRC.items():
    K1 = calls(src["prim"][1][0])
    cfg1 = src["prim"][1][1]
    G = F.dropna(subset=["p_gb"]).copy()
    a = [ans(K1, p, cfg1) for p in G.pid]
    G["dec"], G["p"], G["esc"] = [x[0] for x in a], [x[1] for x in a], [x[2] for x in a]
    have = G.dec.notna().mean()
    if have < 0.9:
        rows.append({"model": tag, "status": f"not run or incomplete ({have:.0%} of answers)"})
        continue
    G["p"] = G.p.fillna(0.5).clip(0, 1)
    G["cal_a"] = online_cal(G, ["p"])
    G["cal_am"] = online_cal(G, ["p", "p_gb"])
    G["cal_m"] = online_cal(G, ["p_gb"])
    l_am, ask_am = band_cost(G, "cal_am")
    l_m, _ = band_cost(G, "cal_m")
    V = G[(G.day_no % 2 == 1) & l_am.notna() & l_m.notna()].copy()
    cl = (V.comp + "|" + V.day).values
    y = V.dry.values
    esc = (V.esc | V.dec.isna()).values
    raw = np.where(esc, 0.2, (V.dec.fillna(0).values != y).astype(float))
    r = {"model": tag, "status": "done", "n": len(V), "raw agent accuracy": round(float((V.dec.fillna(1 - V.dry) == V.dry).mean()), 3),
         "AUROC of p": round(roc_auc_score(y, V.p), 3), "says water": round(float(V.dec.mean()), 2), "raw cost d=0.2": round(raw.mean(), 3),
         "calibrated agent+model cost": round(l_am.loc[V.index].mean(), 3), "asks": round(ask_am.loc[V.index].mean(), 2),
         "calibrated model-only cost": round(l_m.loc[V.index].mean(), 3)}
    s, lo, hi = boot(l_am.loc[V.index].values - raw, cl)
    r["M1 (cal+ask − raw)"], r["M1 holds"] = s, hi < 0
    s, lo, hi = boot(l_am.loc[V.index].values - l_m.loc[V.index].values, cl)
    r["M1b (agent+model − model)"], r["M1b agent adds"] = s, hi < 0
    # M7 seeds
    sc = [raw.mean()]
    for sd in (2, 3):
        Ks = calls(src["prim"][sd][0])
        aa = [ans(Ks, p, src["prim"][sd][1]) for p in V.pid]
        dd, ee = np.array([x[0] for x in aa]), np.array([x[2] for x in aa])
        if np.isfinite(dd).mean() > 0.9:
            ee = ee | ~np.isfinite(dd)
            sc.append(np.where(ee, 0.2, (np.nan_to_num(dd) != y).astype(float)).mean())
    r["M7 seeds raw cost"] = " / ".join(f"{v:.3f}" for v in sc)
    r["M7 range"] = round(max(sc) - min(sc), 3) if len(sc) == 3 else np.nan
    # M5 Kanban on cal_am
    Gk = G[G.cal_am.notna()].sort_values(["comp", "t"]).copy()
    Gk["u"] = (Gk.cal_am - 0.5).abs()
    Gk["wrong"] = ((Gk.cal_am >= 0.5).astype(int) != Gk.dry).astype(float)
    cst = {p: [] for p in ("reserve", "random", "never")}
    clk = []
    for comp in Gk.comp.unique():
        Gc = Gk[Gk.comp == comp]
        for dy in sorted(Gc.day.unique()):
            tr, te = Gc[Gc.day < dy], Gc[Gc.day == dy]
            if tr.day.nunique() < 3 or te.day_no.iloc[0] % 2 == 0:
                continue
            h = min(Hh, key=lambda h: np.where(tr.u.values < h, 0.2, tr.wrong.values).mean())
            thr = min(h, np.quantile(tr.u.values, 2 / 11))
            u_, w_ = te.u.values, te.wrong.values
            left, av = 2, np.zeros(len(u_), bool)
            for i in range(len(u_)):
                if left > 0 and u_[i] < thr:
                    av[i], left = True, left - 1
            rr = np.zeros(len(u_), bool)
            rr[rng.choice(len(u_), min(2, len(u_)), replace=False)] = True
            for p, am in (("reserve", av), ("random", rr), ("never", np.zeros(len(u_), bool))):
                cst[p] += list(np.where(am, 0.2, w_))
            clk += [f"{comp}|{dy}"] * len(u_)
    clk = np.array(clk)
    cst = {k: np.array(v) for k, v in cst.items()}
    s1, _, hi1 = boot(cst["reserve"] - cst["never"], clk)
    s2, _, hi2 = boot(cst["reserve"] - cst["random"], clk)
    r["M5 Kanban reserve/random/never"] = f"{cst['reserve'].mean():.3f} / {cst['random'].mean():.3f} / {cst['never'].mean():.3f}"
    r["M5 (reserve − never ; reserve − random)"], r["M5 holds"] = s1 + " ; " + s2, (hi1 < 0 and hi2 < 0)
    # M2 / M3 planner
    D = F[(F.day_no % 2 == 1)].dropna(subset=["p_gb"]).copy()
    cl2 = (D.comp + "|" + D.day).values
    e_sys = (D.sys_dec != D.dry).values.astype(float)
    if Path(src["plan"][0]).exists():
        res, ctl = backlog(src["plan"][0], src["plan"][1])
        fl = {}
        for name, getter in (("real", lambda p: res.get(p, {}).get("real", np.nan)), ("placebo", lambda p: res.get(p, {}).get("placebo", np.nan)), ("control", lambda p: ctl.get(p, np.nan))):
            dec = np.array([getter(p) for p in D.pid], float)
            fl[name] = np.where(np.isfinite(dec), dec != D.dry.values, e_sys).astype(float)
            if name == "real":
                r["M2 hours settled by backlog"] = round(float(np.isfinite(dec).mean()), 2)
        r["M2 flow backlog/control/SYS"] = f"{fl['real'].mean():.3f} / {fl['control'].mean():.3f} / {e_sys.mean():.3f}"
        s, lo, hi = boot(fl["real"] - fl["control"], cl2)
        r["M2 (backlog − control)"], r["M2 criteria add nothing"] = s, hi >= 0
        s, lo, hi = boot(fl["real"] - fl["placebo"], cl2)
        r["M3 (real − shuffled)"], r["M3 holds"] = s, (lo <= 0 <= hi)
    else:
        r["M2 flow backlog/control/SYS"] = "plans not run"
    # M6 views
    Kv = calls(src["view"][0])
    W = D.copy()
    for v in ("P", "W", "PW"):
        aa = [ans(Kv, p, src["view"][1].format(v=v)) for p in W.pid]
        W[v], W[v + "_p"] = [x[0] for x in aa], [x[1] for x in aa]
    W = W.dropna(subset=["P", "W", "PW", "PW_p"])
    if len(W) > 0.9 * len(D):
        clw = (W.comp + "|" + W.day).values
        yw = W.dry.values
        e = (W.PW != yw).values.astype(float)
        split = (W.P != W.W).values
        conf = np.zeros(len(W), bool)
        conf[np.argsort((W.PW_p - 0.5).abs().values, kind="stable")[:int(split.sum())]] = True
        r["M6 accuracy P/W/PW"] = f"{(W.P == yw).mean():.3f} / {(W.W == yw).mean():.3f} / {(W.PW == yw).mean():.3f}"
        r["M6 P≠W share"] = round(float(split.mean()), 3)
        u = np.unique(clw)
        gaps = []
        for _ in range(3000):
            idx = np.concatenate([np.where(clw == k)[0] for k in rng.choice(u, len(u))])
            if split[idx].any() and (~split[idx]).any():
                gaps.append(e[idx][split[idx]].mean() - e[idx][~split[idx]].mean())
        if split.any() and (~split).any():
            r["M6 error gap (disagree − agree)"] = f"{e[split].mean() - e[~split].mean():+.3f} [{np.percentile(gaps, 2.5):+.3f}, {np.percentile(gaps, 97.5):+.3f}]"
            r["M6 gap > 0"] = np.percentile(gaps, 2.5) > 0
            s, lo, hi = boot(np.where(split, 0.2, e) - np.where(conf, 0.2, e), clw)
            r["M6 (split − confidence as ask rule)"], r["M6 split no better than confidence"] = s, (lo <= 0 <= hi) or lo > 0
    else:
        r["M6 accuracy P/W/PW"] = "views not run"
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(VM / "validation_models_results.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 60)
print(T.set_index("model").T.to_string())
ref = F[(F.day_no % 2 == 1)].dropna(subset=["p_gb"])
print("\nreference on odd days: learned model error", round(float((ref.gb_dec != ref.dry).mean()), 3), "| n", len(ref))
