"""Pilot D15 (no LLM): do the main conclusions hold on Trigger alone, where the label has construct validity (D14)?

Re-reads existing outputs per compartment, on development days and — marked POST HOC — on the odd days of the
validation. Rows: null advisors (majority, hour of day only, both online), hand rules, learned model, six LLM agents
(primary agent, seed 1), SYS majority decision; calibrated systems with online ask band (cost d = 0.2);
Kanban K = 2; agent-written backlog (Mistral) vs the no-agent hourly-majority control (unsettled hours to SYS).
Usage: python per_compartment.py <timeseries_dir> <rt1_opt_dir>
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

ts, root = ARGS[1], Path(ARGS[2])
VM = root / "validation_models"
C = SY.build(ts).sort_values("t").reset_index(drop=True)
F = pd.read_csv(root / "calibration_iter6.csv")
F["day"] = F["day"].astype(str)
G = F.dropna(subset=["p_gb"]).copy()
# nulls, online
maj, hr = {}, {}
for comp in SY.COMPS:
    Cc = C[C.comp == comp]
    for dy in sorted(Cc.day.unique()):
        tr, te = Cc[Cc.day < dy], Cc[Cc.day == dy]
        if len(tr) < 20:
            continue
        hm = tr.groupby("hour").dry.mean()
        for r in te.itertuples():
            maj[r.pid] = float(tr.dry.mean() >= 0.5)
            hr[r.pid] = float(hm.get(r.hour, tr.dry.mean()) >= 0.5)
G["null_majority"], G["null_hour"] = G.pid.map(maj), G.pid.map(hr)
SRC = {"Mistral Small 3.2": (root.parent / "rt1_system" / "calls.jsonl", "SYS"), "Qwen3-235B": (root.parent / "rt1_ext" / "calls.jsonl", "SYS[qwen]"),
       "Llama 3.3 70B": (VM / "llama33" / "calls.jsonl", "PRIM llama33 seed1"), "Gemma 3 27B": (VM / "gemma27" / "calls.jsonl", "PRIM gemma27 seed1"),
       "Gemini 2.5 Flash": (VM / "gemini" / "calls.jsonl", "PRIM gemini seed1"), "GPT-4.1-mini": (VM / "gpt41mini" / "calls.jsonl", "PRIM gpt41mini seed1")}
for name, (path, cfg) in SRC.items():
    K = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if f"|{cfg}|" in r["key"]:
            K[r["key"]] = r.get("raw") or ""
    dec = []
    for p in G.pid:
        raw = K.get(f"{p}|{cfg}|revise") or K.get(f"{p}|{cfg}|primary") or ""
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            d = str(json.loads(m.group(0)).get("decision", "")).lower()
            dec.append(1.0 if d == "water_now" else 0.0 if d == "no_water_now" else np.nan)
        except Exception:  # noqa: BLE001
            dec.append(np.nan)
    G["agent: " + name] = dec
# calibrated costs with online band
Hh = np.round(np.arange(0, 0.5, 0.05), 2)


def band(col, d=0.2):
    loss = pd.Series(np.nan, index=G.index)
    for comp in G.comp.unique():
        for dy in sorted(G[G.comp == comp].day.unique()):
            tr, te = G[(G.comp == comp) & (G.day < dy) & G[col].notna()], G[(G.comp == comp) & (G.day == dy) & G[col].notna()]
            if tr.day.nunique() < 3 or te.empty:
                continue
            L = lambda g, h: np.where(np.abs(g[col].values - 0.5) < h, d, ((g[col].values >= 0.5).astype(int) != g.dry.values).astype(float))  # noqa: E731
            h = min(Hh, key=lambda h: L(tr, h).mean())
            loss.loc[te.index] = L(te, h)
    return loss


G["cost_cal_agent_model"] = band("CAL agent + model tool")
G["cost_cal_model"] = band("CAL model tool only (p_gb)")
G["cost_cal_agent"] = band("CAL agent only (p_dry, votes)")
# backlog (Mistral solo) and no-agent control
A = pd.read_csv(root / "plan_exec" / "exec_mistral.csv").rename(columns=lambda c: c.replace("mistral_", ""))
L = A.merge(C[["pid", "comp", "day", "hour"]], on="pid")[["comp", "day", "hour", "ac", "plan_dec"]].dropna(subset=["ac", "plan_dec"])
L = L[L.ac != ""]
bl, ctl = {}, {}
for (comp, hour), Gr in C.groupby(["comp", "hour"]):
    Gr = Gr.sort_values("day")
    yy, days = Gr.dry.values, Gr.day.values
    for j, pid in enumerate(Gr.pid.values):
        past = np.where(days < days[j])[0]
        if len(past) >= 5:
            m_ = float(yy[past].mean() >= 0.5)
            if float((yy[past] == m_).mean()) >= 0.85:
                ctl[pid] = m_
    B = L[(L.comp == comp) & (L.hour == hour)].sort_values("day").drop_duplicates(["ac", "plan_dec"])
    if B.empty:
        continue
    rows_ = [dict(zip(SY.FEATS, r)) for r in Gr[SY.FEATS].astype(float).itertuples(index=False)]
    M = np.array([hits(ac, rows_) for ac in B.ac])
    bd, bc = B.day.values, B.plan_dec.values
    for j, pid in enumerate(Gr.pid.values):
        past = days < days[j]
        best = None
        for i in np.where((bd <= days[j]) & M[:, j])[0]:
            m_ = M[i] & past
            n = int(m_.sum())
            if n >= 5:
                r = float((yy[m_] == bc[i]).mean())
                if r >= 0.85 and (best is None or (r, n) > best[:2]):
                    best = (r, n, bc[i])
        if best:
            bl[pid] = best[2]
G["sys_dec"] = (G.a_vote > 0.5).astype(float)
G["flow_backlog"] = [float(bl[p] != y) if p in bl else float(s != y) for p, y, s in zip(G.pid, G.dry, G.sys_dec)]
G["flow_control"] = [float(ctl[p] != y) if p in ctl else float(s != y) for p, y, s in zip(G.pid, G.dry, G.sys_dec)]
rng = np.random.default_rng(0)
rows = []
for part, sel in (("development days", G.day_no % 2 == 0), ("odd days (POST HOC re-read of the validation)", G.day_no % 2 == 1)):
    for comp in ("trigger", "agrifusion"):
        S = G[sel & (G.comp == comp) & G.cost_cal_agent_model.notna() & G.cost_cal_model.notna()].copy()
        y = S.dry.values
        cl = S.day.values
        u = np.unique(cl)

        def ci(diff):
            bs = [np.concatenate([diff[cl == k] for k in rng.choice(u, len(u))]).mean() for _ in range(2000)]
            return f"{diff.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"
        e = lambda col: (S[col].values != y).astype(float)  # noqa: E731
        r = {"part": part, "compartment": comp, "n hours": len(S), "days": len(u), "share short": round(y.mean(), 3),
             "null: majority": round(e("null_majority").mean(), 3), "null: hour of day": round(e("null_hour").mean(), 3),
             "rule: probes": round((S.pvd.values != y).mean(), 3), "rule: water balance": round((S.wvd.values != y).mean(), 3),
             "learned model": round(((S.p_gb >= 0.5).astype(float).values != y).mean(), 3), "SYS majority decision": round(e("sys_dec").mean(), 3)}
        for name in SRC:
            r["agent: " + name] = round(float((S["agent: " + name].fillna(1 - S.dry) != S.dry).mean()), 3)
        em = ((S.p_gb >= 0.5).astype(float).values != y).astype(float)
        r["learned model − hour-of-day null"] = ci(em - e("null_hour"))
        r["SYS agent − hour-of-day null"] = ci(e("sys_dec") - e("null_hour"))
        r["SYS agent − learned model"] = ci(e("sys_dec") - em)
        r["cost d=0.2: calibrated agent+model"] = round(S.cost_cal_agent_model.mean(), 3)
        r["cost d=0.2: calibrated model alone"] = round(S.cost_cal_model.mean(), 3)
        r["cost d=0.2: calibrated agent alone"] = round(S.cost_cal_agent.mean(), 3)
        r["agent+model − model alone (cost)"] = ci(S.cost_cal_agent_model.values - S.cost_cal_model.values)
        r["flow: backlog / no-agent control / SYS"] = f"{S.flow_backlog.mean():.3f} / {S.flow_control.mean():.3f} / {e('sys_dec').mean():.3f}"
        r["backlog − control"] = ci(S.flow_backlog.values - S.flow_control.values)
        rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(root / "per_compartment" / "d15_per_compartment.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 50)
print(T.set_index(["part", "compartment"]).T.to_string())
