"""RT1 validation on the ODD day numbers of AGC 2024, exactly as pre-registered in
writing/reports/rt1-validation-prereg-2026-11.md (frozen 27 Nov 2026, commit e8caa08). Run once.

H1 calibration + online ask band vs raw SYS (cost d = 0.2)
H2 agent-written backlog (Mistral solo, gate 85% / 5 hits) vs no-agent hourly majority with the same gate
H3 backlog with real vs shuffled outcome labels in the track record
H4 backlog under the base-rate gate (precision >= base rate + 0.10) vs SYS on all hours
H5 Kanban: K = 2 asks per compartment-day, reserve vs never asking and vs random
H6 single-view agents: error gap of the PW agent when P and W disagree; split vs confidence as ask rule
H7 seed spread of SYS (cost d = 0.2), seeds 1-3
Intervals: day-block bootstrap, 95%, 3,000 resamples. Usage: python validation.py <timeseries_dir> <rt1_opt_dir>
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

import system as SY  # noqa: E402
from criteria_audit import hits  # noqa: E402

FEATS, X, NMIN = SY.FEATS, 0.85, 5
ts, root = ARGS[1], Path(ARGS[2])
C = SY.build(ts).sort_values("t").reset_index(drop=True)
F = pd.read_csv(root / "calibration_iter6.csv")
F["day"] = F["day"].astype(str)
F["sys_dec"], F["gb_dec"] = (F.a_vote > 0.5).astype(float), (F.p_gb >= 0.5).astype(float)
ODD = F.day_no % 2 == 1
rng = np.random.default_rng(2026)
out = []


def boot(diff, cl, n=3000):
    u = np.unique(cl)
    bs = [np.concatenate([diff[cl == k] for k in rng.choice(u, len(u))]).mean() for _ in range(n)]
    return float(diff.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fmt(m, lo, hi):
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def raw_cost(R, pids, d):
    g = R[R.pid.isin(pids)].set_index("pid").loc[list(pids)]
    a = (g.outcome.astype(str) == "deferred").values
    dec = pd.to_numeric(g.outcome, errors="coerce").values
    return a, dec


# ------------------------------------------------------------------ H1 and H7
Cc = "CAL agent + model tool"
G = F[F[Cc].notna()].copy()
Hh = np.round(np.arange(0, 0.5, 0.05), 2)
loss = pd.Series(np.nan, index=G.index)
asked = pd.Series(False, index=G.index)
for comp in G.comp.unique():
    for dy in sorted(G[G.comp == comp].day.unique()):
        tr, te = G[(G.comp == comp) & (G.day < dy)], G[(G.comp == comp) & (G.day == dy)]
        if tr.day.nunique() < 3:
            continue
        L = lambda g, h: np.where(np.abs(g[Cc].values - 0.5) < h, 0.2, ((g[Cc].values >= 0.5).astype(int) != g.dry.values).astype(float))  # noqa: E731
        h = min(Hh, key=lambda h: L(tr, h).mean())
        loss.loc[te.index] = L(te, h)
        asked.loc[te.index] = np.abs(te[Cc].values - 0.5) < h
V = G[(G.day_no % 2 == 1) & loss.notna()].copy()
V["cal_cost"] = loss.loc[V.index]
V["cal_ask"] = asked.loc[V.index]
cl = (V.comp + "|" + V.day).values
R1 = pd.read_csv(root.parent / "rt1_system" / "outcomes.csv")
R1 = R1[R1.config == "SYS"]
RV = pd.read_csv(root / "validation" / "outcomes.csv")
y = V.dry.values
seedcost = {}
for name, R in (("seed 1", R1), ("seed 2", RV[RV.config == "SYS seed2"]), ("seed 3", RV[RV.config == "SYS seed3"]), ("date-filtered memory", RV[RV.config == "SYS mem datefilter"])):
    a, dec = raw_cost(R, V.pid.values, 0.2)
    c = np.where(a, 0.2, (dec != y).astype(float))
    seedcost[name] = c
    out.append({"block": "systems", "row": f"raw SYS, {name}", "n": len(V), "cost d=0.2": round(c.mean(), 3), "asks": round(a.mean(), 3),
                "error on decided": round((dec[~a] != y[~a]).mean(), 3), "cost d=0.35": round(np.where(a, 0.35, (dec != y).astype(float)).mean(), 3)})
m, lo, hi = boot(V.cal_cost.values - seedcost["seed 1"], cl)
calp = V[Cc].values
out.append({"block": "systems", "row": "calibrated agent + model tool, online ask band", "n": len(V), "cost d=0.2": round(V.cal_cost.mean(), 3),
            "asks": round(V.cal_ask.mean(), 3), "error on decided": round(((calp >= 0.5).astype(int) != y)[~V.cal_ask.values].mean(), 3)})
out.append({"block": "H1", "row": "calibrated + ask band minus raw SYS (cost d=0.2)", "n": len(V), "result": fmt(m, lo, hi),
            "support": "YES" if hi < 0 else "NO"})
rngs = [seedcost[f"seed {i}"].mean() for i in (1, 2, 3)]
out.append({"block": "H7", "row": "SYS cost d=0.2, seeds 1-3", "n": len(V), "result": " / ".join(f"{v:.3f}" for v in rngs) + f"; range {max(rngs) - min(rngs):.3f}",
            "support": "YES" if max(rngs) - min(rngs) <= 0.02 else "NO"})

# ------------------------------------------------------------------ baselines on the same rows
for name, e in (("rule: water-balance path", (V.wvd != V.dry)), ("rule: probe path", (V.pvd != V.dry)), ("learned model (gradient boosting)", (V.gb_dec != V.dry)),
                ("SYS majority decision, seed 1 (no deferral)", (V.sys_dec != V.dry)), ("calibrated agent + model, never asking", ((calp >= 0.5).astype(int) != y))):
    out.append({"block": "baselines", "row": name, "n": len(V), "error": round(float(np.mean(e)), 3)})
both = np.where(V.pvd == V.wvd, (V.pvd != V.dry).astype(float), 0.2)
out.append({"block": "baselines", "row": "rule: two paths, ask if they disagree", "n": len(V), "cost d=0.2": round(both.mean(), 3), "asks": round((V.pvd != V.wvd).mean(), 3)})

# ------------------------------------------------------------------ H2-H4: backlog, placebo, base-rate gate, no-agent control
D = F[ODD].dropna(subset=["p_gb"]).copy()
cl2 = (D.comp + "|" + D.day).values
e_sys = (D.sys_dec != D.dry).values.astype(float)
A = pd.read_csv(root / "plan_exec" / "exec_mistral.csv").rename(columns=lambda c: c.replace("mistral_", ""))
L = A.merge(C[["pid", "comp", "day", "hour"]], on="pid")[["comp", "day", "hour", "ac", "plan_dec"]].dropna(subset=["ac", "plan_dec"])
L = L[L.ac != ""]
res, ctl = {}, {}
prng = np.random.default_rng(0)
for (comp, hour), Gr in C.groupby(["comp", "hour"]):
    Gr = Gr.sort_values("day")
    yy, days = Gr.dry.values, Gr.day.values
    for j, pid in enumerate(Gr.pid.values):          # no-agent control
        past = np.where(days < days[j])[0]
        if len(past) >= NMIN:
            maj = float(yy[past].mean() >= 0.5)
            if float((yy[past] == maj).mean()) >= X:
                ctl[pid] = maj
    B = L[(L.comp == comp) & (L.hour == hour)].sort_values("day").drop_duplicates(["ac", "plan_dec"])
    if B.empty:
        continue
    rows = [dict(zip(FEATS, r)) for r in Gr[FEATS].astype(float).itertuples(index=False)]
    M = np.array([hits(ac, rows) for ac in B.ac])
    bdays, bdec = B.day.values, B.plan_dec.values
    ysh = prng.permutation(yy)
    for j, pid in enumerate(Gr.pid.values):
        past = days < days[j]
        best = {"G0": None, "G1": None, "placebo": None}
        for i in np.where((bdays <= days[j]) & M[:, j])[0]:
            m_ = M[i] & past
            n = int(m_.sum())
            if n < NMIN:
                continue
            r = float((yy[m_] == bdec[i]).mean())
            base = float((yy[past] == bdec[i]).mean())
            if r >= X:
                for g, ok in (("G0", True), ("G1", r >= base + 0.10)):
                    if ok and (best[g] is None or (r, n) > best[g][:2]):
                        best[g] = (r, n, bdec[i])
            rs = float((ysh[m_] == bdec[i]).mean())
            if rs >= X and (best["placebo"] is None or (rs, n) > best["placebo"][:2]):
                best["placebo"] = (rs, n, bdec[i])
        res[pid] = {g: (b[2] if b else np.nan) for g, b in best.items()}
flow = {}
for name, getter in (("backlog, gate 85%/5", lambda p: res.get(p, {}).get("G0", np.nan)), ("backlog, shuffled labels", lambda p: res.get(p, {}).get("placebo", np.nan)),
                     ("backlog, base-rate gate", lambda p: res.get(p, {}).get("G1", np.nan)), ("no agent: hourly majority, gate 85%/5", lambda p: ctl.get(p, np.nan))):
    dec = np.array([getter(p) for p in D.pid], float)
    rel = np.isfinite(dec)
    flow[name] = np.where(rel, dec != D.dry.values, e_sys).astype(float)
    out.append({"block": "sprint flow (raw error)", "row": name + ", else SYS", "n": len(D), "error": round(flow[name].mean(), 3), "settled": round(rel.mean(), 3),
                "error on settled": round((dec[rel] != D.dry.values[rel]).mean(), 3) if rel.any() else np.nan})
out.append({"block": "sprint flow (raw error)", "row": "SYS on all hours", "n": len(D), "error": round(e_sys.mean(), 3)})
out.append({"block": "sprint flow (raw error)", "row": "learned model on all hours", "n": len(D), "error": round((D.gb_dec != D.dry).mean(), 3)})
m, lo, hi = boot(flow["backlog, gate 85%/5"] - flow["no agent: hourly majority, gate 85%/5"], cl2)
out.append({"block": "H2", "row": "agent-written backlog minus no-agent control", "n": len(D), "result": fmt(m, lo, hi),
            "support": "YES (criteria add nothing)" if (lo <= 0 <= hi and lo > -0.03) else ("criteria help" if hi < 0 else "NO")})
m, lo, hi = boot(flow["backlog, gate 85%/5"] - flow["backlog, shuffled labels"], cl2)
out.append({"block": "H3", "row": "backlog real minus shuffled labels", "n": len(D), "result": fmt(m, lo, hi), "support": "YES" if lo <= 0 <= hi else "NO"})
m, lo, hi = boot(flow["backlog, base-rate gate"] - e_sys, cl2)
out.append({"block": "H4", "row": "backlog under base-rate gate minus SYS", "n": len(D), "result": fmt(m, lo, hi), "support": "YES" if lo <= 0 <= hi else "NO"})
m, lo, hi = boot(flow["backlog, gate 85%/5"] - e_sys, cl2)
out.append({"block": "sprint flow (raw error)", "row": "backlog (gate 85%/5) minus SYS", "n": len(D), "result": fmt(m, lo, hi)})
m, lo, hi = boot(flow["no agent: hourly majority, gate 85%/5"] - e_sys, cl2)
out.append({"block": "sprint flow (raw error)", "row": "no-agent control minus SYS", "n": len(D), "result": fmt(m, lo, hi)})

# ------------------------------------------------------------------ H5 Kanban
G = G.sort_values(["comp", "t"])
G["u"] = (G[Cc] - 0.5).abs()
G["wrong"] = ((G[Cc] >= 0.5).astype(int) != G.dry).astype(float)
Kk, d = 2, 0.2
cst = {p: [] for p in ("reserve", "first-come", "random", "never")}
clk = []
for comp in G.comp.unique():
    Gc = G[G.comp == comp]
    for dy in sorted(Gc.day.unique()):
        tr, te = Gc[Gc.day < dy], Gc[Gc.day == dy]
        if tr.day.nunique() < 3 or te.day_no.iloc[0] % 2 == 0:
            continue
        h = min(Hh, key=lambda h: np.where(tr.u.values < h, d, tr.wrong.values).mean())
        thr = min(h, np.quantile(tr.u.values, Kk / 11))
        u_, w_ = te.u.values, te.wrong.values

        def run(th):
            left, a = Kk, np.zeros(len(u_), bool)
            for i in range(len(u_)):
                if left > 0 and u_[i] < th:
                    a[i], left = True, left - 1
            return a
        r = np.zeros(len(u_), bool)
        r[rng.choice(len(u_), min(Kk, len(u_)), replace=False)] = True
        for p, a in (("reserve", run(thr)), ("first-come", run(h)), ("random", r), ("never", np.zeros(len(u_), bool))):
            cst[p] += list(np.where(a, d, w_))
        clk += [f"{comp}|{dy}"] * len(u_)
clk = np.array(clk)
cst = {k: np.array(v) for k, v in cst.items()}
for p in cst:
    out.append({"block": "Kanban K=2 (cost d=0.2)", "row": p, "n": len(clk), "cost d=0.2": round(cst[p].mean(), 3)})
m1, lo1, hi1 = boot(cst["reserve"] - cst["never"], clk)
m2, lo2, hi2 = boot(cst["reserve"] - cst["random"], clk)
out.append({"block": "H5", "row": "reserve minus never asking; reserve minus random", "n": len(clk), "result": fmt(m1, lo1, hi1) + " ; " + fmt(m2, lo2, hi2),
            "support": "YES" if (hi1 < 0 and hi2 < 0) else ("PARTLY" if (hi1 < 0 or hi2 < 0) else "NO")})

# ------------------------------------------------------------------ H6 single-view agents
Kc = {}
for line in open(root / "validation" / "calls.jsonl"):
    r = json.loads(line)
    if "|VIEW " in r["key"]:
        Kc[r["key"]] = r["raw"]


def ans(pid, cfg):
    raw = Kc.get(f"{pid}|{cfg}|revise") or Kc.get(f"{pid}|{cfg}|primary") or ""
    mm = re.search(r"\{.*\}", raw, re.S)
    try:
        o = json.loads(mm.group(0))
        dd = str(o.get("decision", "")).lower()
        return (1.0 if dd == "water_now" else 0.0 if dd == "no_water_now" else np.nan), float(o.get("p_dry"))
    except Exception:  # noqa: BLE001
        return np.nan, np.nan


W = D.copy()
for v in ("P", "W", "PW"):
    a = [ans(p, f"VIEW {v} seed1") for p in W.pid]
    W[v], W[v + "_p"] = [x[0] for x in a], [x[1] for x in a]
W = W.dropna(subset=["P", "W", "PW", "PW_p"])
clw = (W.comp + "|" + W.day).values
yw = W.dry.values
e = (W.PW != yw).values.astype(float)
split = (W.P != W.W).values
conf = np.zeros(len(W), bool)
conf[np.argsort((W.PW_p - 0.5).abs().values, kind="stable")[:int(split.sum())]] = True
out.append({"block": "single-view agents", "row": "accuracy P / W / PW; learned model", "n": len(W),
            "result": f"{(W.P == yw).mean():.3f} / {(W.W == yw).mean():.3f} / {(W.PW == yw).mean():.3f}; {(W.gb_dec == yw).mean():.3f}"})
out.append({"block": "single-view agents", "row": "P and W disagree on", "n": len(W), "result": f"{split.mean():.3f}; PW error when they disagree {e[split].mean():.3f}, otherwise {e[~split].mean():.3f}; "
            f"common answer wrong when they agree {(W.P.values[~split] != yw[~split]).mean():.3f}"})
u = np.unique(clw)
gaps = []
for _ in range(3000):
    idx = np.concatenate([np.where(clw == k)[0] for k in rng.choice(u, len(u))])
    if split[idx].any() and (~split[idx]).any():
        gaps.append(e[idx][split[idx]].mean() - e[idx][~split[idx]].mean())
gap = e[split].mean() - e[~split].mean()
glo, ghi = np.percentile(gaps, 2.5), np.percentile(gaps, 97.5)
c_split, c_conf = np.where(split, 0.2, e), np.where(conf, 0.2, e)
m, lo, hi = boot(c_split - c_conf, clw)
out.append({"block": "single-view agents", "row": "ask-policy cost d=0.2: split / confidence / never", "n": len(W),
            "result": f"{c_split.mean():.3f} / {c_conf.mean():.3f} / {e.mean():.3f}"})
out.append({"block": "H6", "row": "error gap (disagree - agree); split minus confidence as ask rule", "n": len(W),
            "result": fmt(gap, glo, ghi) + " ; " + fmt(m, lo, hi), "support": "YES" if (glo > 0 and lo <= 0 <= hi) else ("PARTLY" if (glo > 0 or lo <= 0 <= hi) else "NO")})

T = pd.DataFrame(out)
T.to_csv(root / "validation" / "validation_results.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 120)
for b, g in T.groupby("block", sort=False):
    print(f"\n== {b}")
    print(g.drop(columns=["block"]).dropna(axis=1, how="all").to_string(index=False))
