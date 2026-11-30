"""Block B, no-LLM experiments on dev days: B4 (QA regression / conflict between released criteria),
B8 (PM error budget), B9 (EM cost-accuracy table).

B4  At each hour several released criteria may hold. Count hours where released criteria disagree on the
    decision; regression-aware rule: settle the hour only when all released criteria that hold agree,
    otherwise hand it to the execution agent. Compared with 'best track record wins' (Iter 24).
B8  Error budget: the grower allows a share of truly-dry hours to be missed. For each decider's probability the
    decision threshold is set ONLINE (past days) to the highest threshold whose past missed-dry share stays
    within the budget; reported: achieved missed-dry share, false-water share, i.e. the price of the budget.
B9  Cost-accuracy table: error, LLM calls and USD per decision hour for every system that can decide alone.
Usage: python block_b.py <timeseries_dir> <rt1_opt_dir>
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
from criteria_audit import hits  # noqa: E402

FEATS, X, NMIN = SY.FEATS, 0.85, 5
ts, root = ARGS[1], Path(ARGS[2])
C = SY.build(ts).sort_values("t").reset_index(drop=True)
F = pd.read_csv(root / "calibration_iter6.csv")
F["sys_dec"], F["gb_dec"] = (F.a_vote > 0.5).astype(float), (F.p_gb >= 0.5).astype(float)
D = F[(F.day_no % 2 == 0)].dropna(subset=["p_gb"]).copy()
e_sys, e_gb = (D.sys_dec != D.dry).values.astype(float), (D.gb_dec != D.dry).values.astype(float)
rng = np.random.default_rng(0)
cl = (D.comp + "|" + D.day.astype(str)).values
u = np.unique(cl)


def ci(diff):
    bs = [np.concatenate([diff[cl == k] for k in rng.choice(u, len(u))]).mean() for _ in range(2000)]
    return f"{diff.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"


# ---------- B4
print("B4 — conflicts between released criteria (gate: >= 85%, >= 5 hits)")
pools = {"Mistral solo": [("plan_exec", "mistral")], "Qwen solo": [("plan_exec", "qwen3")],
         "Mistral 6 samples": [("plan_samples", f"mistrals{i}") for i in range(1, 7)],
         "all planners pooled": [("plan_exec", "mistral"), ("plan_exec", "qwen3"), ("plan_team", "mistralTeam"), ("plan_team", "qwen3Team")] +
                                [("plan_samples", f"{m}s{i}") for m in ("mistral", "qwen3") for i in range(1, 7)] + [("plan_samples", f"geminis{i}") for i in (1, 2, 3)]}
b4, saved = [], {}
for pool, src in pools.items():
    L = []
    for d, tag in src:
        A = pd.read_csv(root / d / f"exec_{tag}.csv").rename(columns=lambda c: c.replace(tag + "_", ""))
        L.append(A.merge(C[["pid", "comp", "day", "hour"]], on="pid")[["comp", "day", "hour", "ac", "plan_dec"]])
    L = pd.concat(L).dropna(subset=["ac", "plan_dec"])
    L = L[L.ac != ""]
    res = {}
    for (comp, hour), G in C.groupby(["comp", "hour"]):
        G = G.sort_values("day")
        B = L[(L.comp == comp) & (L.hour == hour)].sort_values("day").drop_duplicates(["ac", "plan_dec"])
        if B.empty:
            continue
        rows = [dict(zip(FEATS, r)) for r in G[FEATS].astype(float).itertuples(index=False)]
        M = np.array([hits(ac, rows) for ac in B.ac])
        y, days, bdays, bdec = G.dry.values, G.day.values, B.day.values, B.plan_dec.values
        for j, pid in enumerate(G.pid.values):
            past = days < days[j]
            rel = []
            for i in np.where((bdays <= days[j]) & M[:, j])[0]:
                m = M[i] & past
                n = int(m.sum())
                if n >= NMIN:
                    r = float((y[m] == bdec[i]).mean())
                    if r >= X:
                        rel.append((r, n, bdec[i]))
            if rel:
                decs = {x[2] for x in rel}
                res[pid] = {"best": max(rel)[2], "n_rel": len(rel), "conflict": len(decs) > 1,
                            "unanimous": rel[0][2] if len(decs) == 1 else np.nan,
                            "vote": float(np.mean([x[2] for x in rel]) >= 0.5)}
    saved[pool] = res
    R = pd.DataFrame([{"pid": p, **res.get(p, {})} for p in D.pid])
    has = R.n_rel.notna().values
    conf = R.conflict.fillna(False).astype(bool).values
    for rule in ("best", "unanimous", "vote"):
        dec = R[rule].astype(float).values
        ok = np.isfinite(dec)
        f = np.where(ok, dec != D.dry.values, e_sys).astype(float)
        b4.append({"backlog": pool, "rule": {"best": "best record wins (Iter 24)", "unanimous": "settle only if released criteria agree", "vote": "majority of released criteria"}[rule],
                   "hours with a released criterion": round(has.mean(), 2), "of those in conflict": round(conf[has].mean(), 2) if has.any() else np.nan,
                   "median released per hour": float(np.nanmedian(R.n_rel)) if has.any() else np.nan,
                   "settled": round(ok.mean(), 2), "error there": round((dec[ok] != D.dry.values[ok]).mean(), 3),
                   "flow (else SYS)": round(f.mean(), 3), "vs SYS": ci(f - e_sys)})
    best = R["best"].astype(float).values
    if conf.any():
        print(f"  {pool}: error of 'best record wins' on conflict hours {np.mean(best[conf] != D.dry.values[conf]):.3f} (n={conf.sum()}), "
              f"on agreeing hours {np.mean(best[has & ~conf] != D.dry.values[has & ~conf]):.3f} (n={(has & ~conf).sum()}); SYS on conflict hours {e_sys[conf].mean():.3f}")
T4 = pd.DataFrame(b4)
T4.to_csv(root / "block_b" / "b4_criteria_conflict_dev.csv", index=False)
pd.set_option("display.width", 260)
print(T4.to_string(index=False))

# ---------- B8
print("\nB8 — error budget on missed dry hours (threshold set online from past days)")
probs = {"calibrated agent + model tool": "CAL agent + model tool", "calibrated model tool": "CAL model tool only (p_gb)",
         "calibrated agent": "CAL agent only (p_dry, votes)", "raw model tool": "p_gb", "raw agent (mean p_dry)": "a_pmean"}
G = F[F["CAL agent + model tool"].notna()].copy()
b8 = []
for budget in (0.05, 0.10, 0.20):
    for name, col in probs.items():
        dec = pd.Series(np.nan, index=G.index)
        for comp in G.comp.unique():
            for dy in sorted(G[G.comp == comp].day.unique()):
                tr, te = G[(G.comp == comp) & (G.day < dy)], G[(G.comp == comp) & (G.day == dy)]
                if tr.day.nunique() < 3 or tr.dry.sum() < 5:
                    continue
                pd_ = np.sort(tr.loc[tr.dry == 1, col].values)
                thr = pd_[int(np.floor(budget * len(pd_)))]          # highest threshold that misses <= budget of past dry hours
                dec.loc[te.index] = (te[col].values >= thr).astype(float)
        dv = G[(G.day_no % 2 == 0) & dec.notna()]
        x = dec.loc[dv.index].values
        b8.append({"budget (missed dry share)": budget, "decider": name, "n": len(dv),
                   "achieved missed dry": round(((x == 0) & (dv.dry == 1)).sum() / max((dv.dry == 1).sum(), 1), 3),
                   "false water": round(((x == 1) & (dv.dry == 0)).sum() / max((dv.dry == 0).sum(), 1), 3),
                   "says water": round(x.mean(), 2), "error": round((x != dv.dry.values).mean(), 3)})
T8 = pd.DataFrame(b8)
T8.to_csv(root / "block_b" / "b8_error_budget_dev.csv", index=False)
print(T8.to_string(index=False))

# ---------- B9
print("\nB9 — cost-accuracy table, raw decisions, dev (USD and calls per decision hour)")
SYS_CALLS, SYS_USD, PLAN_USD = 2.90, 0.63 / 459, 0.047 / 1045
rows = [{"system": "rule: water-balance path", "error": round(((D.wvd) != D.dry).mean(), 3), "LLM calls": 0, "USD": 0},
        {"system": "rule: probe path", "error": round(((D.pvd) != D.dry).mean(), 3), "LLM calls": 0, "USD": 0},
        {"system": "learned model (gradient boosting)", "error": round(e_gb.mean(), 3), "LLM calls": 0, "USD": 0},
        {"system": "agent SYS on every hour", "error": round(e_sys.mean(), 3), "LLM calls": SYS_CALLS, "USD": SYS_USD}]
conf = (np.abs(D.p_gb - 0.5) >= 0.15).values
orch = np.where(conf, e_gb, e_sys)
rows.append({"system": "orchestrator: model when confident, else SYS", "error": round(orch.mean(), 3), "LLM calls": (~conf).mean() * SYS_CALLS, "USD": (~conf).mean() * SYS_USD})
for pool in ("Mistral solo",):
    R = pd.DataFrame([{"pid": p, **saved[pool].get(p, {})} for p in D.pid])
    dec = R["best"].astype(float).values
    ok = np.isfinite(dec)
    rows.append({"system": "sprint flow: agent-written backlog, else SYS", "error": round(np.where(ok, dec != D.dry.values, e_sys).mean(), 3),
                 "LLM calls": (~ok).mean() * SYS_CALLS + 1 / 11, "USD": (~ok).mean() * SYS_USD + PLAN_USD})
    rows.append({"system": "sprint flow: agent-written backlog, else model", "error": round(np.where(ok, dec != D.dry.values, e_gb).mean(), 3), "LLM calls": 1 / 11, "USD": PLAN_USD})
T9 = pd.DataFrame(rows)
T9["LLM calls"] = T9["LLM calls"].astype(float).round(2)
T9["USD"] = T9["USD"].astype(float).map(lambda v: f"{v:.5f}")
T9.to_csv(root / "block_b" / "b9_cost_accuracy_dev.csv", index=False)
print(T9.to_string(index=False))
