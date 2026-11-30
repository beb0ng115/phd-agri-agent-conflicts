"""Analyse RT1 round-1 LLM experiments and write a markdown report.

AGC 2024 (with scale ground truth): RQ2 (2x2 checking design + baselines, per fault)
and RQ3 (which signal predicts wrong advice; risk-coverage; cost over a range of d).
TTU round 1 (no ground truth): propagation of data disagreement into advice, and the
effect of derived channels (N, P, K, salinity) on advice and confidence.

Usage: python analyze.py <agc_dir> <ttu_dir> <ttu_rq1_points.csv> <report.md>
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(0)
FAULT_ORDER = ["clean", "single_offset", "shared_offset", "shared_heat"]


def load_results(path):
    rows = []
    for l in open(path):
        r = json.loads(l)
        p = r.get("parsed")
        rows.append({**{k: r[k] for k in ["pid", "fault", "view", "ctx", "model", "rep", "cost"]},
                     "ok": p is not None and p["decision"] in ("water", "wait"),
                     "water": None if not p else int(p["decision"] == "water"),
                     "p_dry": None if not p else p["p_dry"],
                     "suspect": None if not p else " ".join(map(str, p.get("suspect") or [])),
                     "evidence": None if not p else " ".join(map(str, p.get("evidence") or []))})
    return pd.DataFrame(rows)


def member(R, view, ctx, model, rep, name):
    s = R[(R.view == view) & (R.ctx == ctx) & (R.model == model) & (R.rep == rep)]
    s = s.set_index(["pid", "fault"])[["water", "p_dry", "cost", "suspect", "ok"]]
    return s.add_prefix(name + "_")


def boot_ci(df, col, n=1000):
    """Day-block bootstrap 95% CI of the mean of col."""
    days = df.day.unique()
    g = {d: df[df.day == d][col].values for d in days}
    stats = []
    for _ in range(n):
        pick = RNG.choice(days, len(days))
        v = np.concatenate([g[d] for d in pick])
        stats.append(v.mean())
    return np.percentile(stats, [2.5, 97.5])


def fit_logit(X, y):
    from numpy.linalg import solve
    X = np.c_[np.ones(len(X)), X]
    w = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w))
        W = p * (1 - p) + 1e-6
        H = X.T @ (X * W[:, None]) + 1e-3 * np.eye(X.shape[1])
        w = w + solve(H, X.T @ (y - p))
    return w


def predict_logit(w, X):
    X = np.c_[np.ones(len(X)), X]
    return 1 / (1 + np.exp(-X @ w))


def rules_lodo(P):
    """Leave-one-day-out logistic baselines, trained on clean data only."""
    feats = {"rule_probes": ["p_mean"], "rule_wb": ["h_since_irr", "irr_min_today", "rad_sum_today"],
             "rule_all": ["p_mean", "h_since_irr", "irr_min_today", "rad_sum_today"]}
    out = P.copy()
    for name, f in feats.items():
        out[name + "_p"] = np.nan
        for d in P.day.unique():
            tr = P[(P.day != d) & (P.fault == "clean")].dropna(subset=f + ["dry"])
            mu, sd = tr[f].mean(), tr[f].std() + 1e-9
            w = fit_logit(((tr[f] - mu) / sd).values, tr.dry.values)
            te = P.day == d
            out.loc[te, name + "_p"] = predict_logit(w, ((P.loc[te, f] - mu) / sd).values)
        out[name + "_water"] = np.where(out[name + "_p"].isna(), np.nan, (out[name + "_p"] >= 0.5).astype(float))
    return out


def rc_curve(err, signal):
    """Risk-coverage: keep the cases with the lowest signal first. Returns AURC and acc@coverages."""
    o = np.argsort(signal, kind="stable")
    e = np.asarray(err)[o]
    risk = np.cumsum(e) / np.arange(1, len(e) + 1)
    aurc = risk.mean()
    at = {c: 1 - risk[int(np.ceil(c * len(e))) - 1] for c in (0.5, 0.8, 1.0)}
    return aurc, at


def best_cost(err, signal, d):
    o = np.argsort(signal, kind="stable")
    e = np.asarray(err)[o]
    n = len(e)
    best = (1.0, None)
    for k in range(0, n + 1):  # keep k lowest-signal cases, defer the rest
        cov = k / n
        c = (1 - cov) * d + (e[:k].sum() / n)
        if c < best[0]:
            best = (c, cov)
    return best


def auroc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, int)
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = pd.Series(np.r_[pos, neg]).rank().values
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def entropy3(*cols):
    v = np.vstack(cols).T.astype(float)
    m = v.mean(axis=1)
    return np.where((m == 0) | (m == 1), 0.0, -(m * np.log2(m) + (1 - m) * np.log2(1 - m)))


def agc(agc_dir):
    A = Path(agc_dir)
    P = pd.read_csv(A / "points.csv", dtype={"pid": str})
    P["day"] = P.pid.str[:8]
    R = load_results(A / "results.jsonl")
    P = rules_lodo(P).set_index(["pid", "fault"])
    M = P.join([member(R, "all", "correct", "haiku", 0, "h0"), member(R, "all", "correct", "haiku", 1, "h1"),
                member(R, "all", "correct", "haiku", 2, "h2"), member(R, "all", "correct", "sonnet", 0, "s"),
                member(R, "all", "correct", "opus", 0, "o"), member(R, "probes", "correct", "haiku", 0, "hP"),
                member(R, "wb", "correct", "haiku", 0, "hW"), member(R, "wb", "correct", "sonnet", 0, "sW"),
                member(R, "all", "none", "haiku", 0, "hN"), member(R, "all", "wrong", "haiku", 0, "hX")],
               how="left").reset_index()
    pil = A / "pilot_pids.csv"
    if pil.exists():
        keep = set(pd.read_csv(pil, dtype=str).iloc[:, 0])
        M = M[M.pid.isin(keep)].copy()
        R = R[R.pid.isin(keep)]
    groups = {
        "C3 same model, same data (Haiku x3)": ["h0", "h1", "h2"],
        "C4 different models, same data (Haiku, Sonnet, Opus)": ["h0", "s", "o"],
        "C5 same model, split data (Haiku: probes / water balance / all)": ["hP", "hW", "h0"],
        "C6 different models, split data (Haiku probes / Sonnet water balance / Opus all)": ["hP", "sW", "o"],
    }
    singles = {"Single Haiku (all data)": "h0", "Single Sonnet (all data)": "s", "Single Opus (all data)": "o",
               "Haiku, probes only": "hP", "Haiku, water balance only": "hW"}
    rules = {"Rule: probes (logistic, LODO)": "rule_probes", "Rule: water balance (logistic, LODO)": "rule_wb",
             "Rule: probes + water balance (logistic, LODO)": "rule_all"}
    complete = {}
    for name, ms in groups.items():
        ok = np.ones(len(M), bool)
        for m in ms:
            ok &= M[f"{m}_ok"].fillna(False).astype(bool).values
        M[name + "_n_ok"] = ok
        votes = np.vstack([M[f"{m}_water"].values for m in ms]).T.astype(float)
        M[name + "_water"] = np.where(ok, (np.nanmean(votes, axis=1) >= 0.5).astype(float), np.nan)
        M[name + "_allwrong"] = np.where(ok, np.all(votes != M.dry.values[:, None], axis=1), np.nan)
        M[name + "_cost"] = sum(M[f"{m}_cost"].fillna(0) for m in ms)
        M[name + "_entropy"] = np.where(ok, entropy3(*[M[f"{m}_water"].fillna(0) for m in ms]), np.nan)
        M[name + "_pmean"] = np.nanmean(np.vstack([M[f"{m}_p_dry"].astype(float) for m in ms]), axis=0)
        complete[name] = ok.mean()

    def summarise(col_water, label, cost_col=None, allwrong_col=None):
        out = []
        for f in FAULT_ORDER:
            s = M[(M.fault == f) & M[col_water].notna()].copy()
            if len(s) == 0:
                continue
            s["correct"] = (s[col_water] == s.dry).astype(float)
            lo, hi = boot_ci(s, "correct", 400)
            dry = s[s.dry == 1]
            out.append({"condition": label, "fault": f, "n": len(s),
                        "accuracy": s.correct.mean(), "ci95": f"{lo:.2f}-{hi:.2f}",
                        "missed_dry": 1 - dry[col_water].mean() if len(dry) else np.nan,
                        "false_water": s[s.dry == 0][col_water].mean(),
                        "all_wrong": s[allwrong_col].mean() if allwrong_col else np.nan,
                        "cost_usd_per_decision": s[cost_col].mean() if cost_col else 0.0})
        return out

    rows = []
    base = M.dry.mean()
    for f in FAULT_ORDER:
        s = M[M.fault == f]
        rows.append({"condition": "Always water", "fault": f, "n": len(s), "accuracy": s.dry.mean(),
                     "ci95": "", "missed_dry": 0.0, "false_water": 1.0, "all_wrong": np.nan,
                     "cost_usd_per_decision": 0.0})
    for lab, c in rules.items():
        rows += summarise(c + "_water", lab)
    for lab, m in singles.items():
        rows += summarise(f"{m}_water", lab, f"{m}_cost")
    for lab in groups:
        rows += summarise(lab + "_water", lab, lab + "_cost", lab + "_allwrong")
    T = pd.DataFrame(rows)

    # context ablation (single Haiku, all data)
    ctx_rows = []
    for f in FAULT_ORDER:
        for lab, m in [("correct context", "h0"), ("no context", "hN"), ("wrong context (seedlings, probes 'reliable')", "hX")]:
            s = M[(M.fault == f) & M[f"{m}_water"].notna()]
            ctx_rows.append({"context": lab, "fault": f, "n": len(s),
                             "accuracy": (s[f"{m}_water"] == s.dry).mean(),
                             "water_rate": s[f"{m}_water"].mean(), "mean_p_dry": s[f"{m}_p_dry"].astype(float).mean(),
                             "missed_dry": 1 - s[s.dry == 1][f"{m}_water"].mean()})
    CT = pd.DataFrame(ctx_rows)

    # fault detection by single agents (did the agent name a probe as suspect?)
    det = []
    for f in FAULT_ORDER:
        for lab, m in [("Haiku all", "h0"), ("Sonnet all", "s"), ("Opus all", "o"), ("Haiku probes", "hP")]:
            s = M[(M.fault == f) & M[f"{m}_suspect"].notna()]
            sus = s[f"{m}_suspect"].str.lower()
            det.append({"agent": lab, "fault": f, "n": len(s),
                        "flags any probe": sus.str.contains("probe").mean(),
                        "flags probe1": sus.str.contains("probe1").mean()})
    DT = pd.DataFrame(det)

    # RQ3: which signal predicts wrong advice of the C4 ensemble (and of single Haiku)
    rq3 = []
    for target, col in [("C4 ensemble", "C4 different models, same data (Haiku, Sonnet, Opus)_water"),
                        ("Single Haiku", "h0_water")]:
        s = M[M[col].notna()].copy()
        s["err"] = (s[col] != s.dry).astype(int)
        s["sig_probe_spread"] = s.p_spread
        s["sig_probe_vs_wb"] = (s.rule_probes_p - s.rule_wb_p).abs()
        s["sig_agent_disagree_C4"] = s["C4 different models, same data (Haiku, Sonnet, Opus)_entropy"]
        s["sig_agent_disagree_C5"] = s["C5 same model, split data (Haiku: probes / water balance / all)_entropy"]
        s["sig_low_confidence"] = -(s["h0_p_dry"].astype(float) - 0.5).abs()
        s["sig_low_conf_C4mean"] = -(s["C4 different models, same data (Haiku, Sonnet, Opus)_pmean"] - 0.5).abs()
        for sig in [c for c in s.columns if c.startswith("sig_")]:
            v = s[sig].astype(float).fillna(s[sig].astype(float).median()).values + RNG.normal(0, 1e-9, len(s))
            aurc, at = rc_curve(s.err.values, v)
            costs = {f"cost_d{d}": best_cost(s.err.values, v, d)[0] for d in (0.1, 0.2, 0.35, 0.5)}
            rq3.append({"advice judged": target, "signal": sig.replace("sig_", ""), "n": len(s),
                        "error_rate": s.err.mean(), "AUROC(signal->error)": auroc(v, s.err.values),
                        "AURC": aurc, "acc@50%": at[0.5], "acc@80%": at[0.8], **costs})
    Q = pd.DataFrame(rq3)
    M.to_csv(A / "merged.csv", index=False)
    spent = R.cost.sum()
    parsed = R.ok.mean()
    return T, CT, DT, Q, complete, spent, parsed, len(R), base, M


def ttu(ttu_dir, rq1_csv):
    D = Path(ttu_dir)
    R = load_results(D / "results.jsonl")
    pil = D / "pilot_cases.jsonl"
    if pil.exists():
        keep = {json.loads(l)["pid"] for l in open(pil)}
        R = R[R.pid.isin(keep)]
    F = pd.read_csv(rq1_csv, parse_dates=["t"])
    F["pid"] = F.t.dt.strftime("%Y%m%d%H")
    F["ec_flag"] = F.ec_opp_cross > 0
    F["temp_flag"] = F.soilT_rs_minus_mf.abs() > 2
    F["any_flag"] = F.ec_flag | F.temp_flag
    out = {}
    for model, reps in [("haiku", [0, 1]), ("sonnet", [0])]:
        W = {}
        for v in ["rs", "rs_npk", "mf", "both"]:
            for r in reps:
                s = R[(R.model == model) & (R.view == v) & (R.rep == r) & R.ok].set_index("pid")
                W[(v, r)] = s
        rows = []
        X = F.set_index("pid")
        def pair(a, b):
            j = W[a][["water", "p_dry"]].join(W[b][["water", "p_dry"]], lsuffix="_a", rsuffix="_b", how="inner")
            j = j.join(X[["ec_flag", "temp_flag", "any_flag"]], how="inner")
            j["flip"] = (j.water_a != j.water_b).astype(int)
            j["dp"] = (j.p_dry_a.astype(float) - j.p_dry_b.astype(float)).abs()
            return j
        res = {}
        if model == "haiku":
            res["noise: rs rep0 vs rs rep1"] = pair(("rs", 0), ("rs", 1))
            res["noise: mf rep0 vs mf rep1"] = pair(("mf", 0), ("mf", 1))
        res["RS-only vs MiFlora-only"] = pair(("rs", 0), ("mf", 0))
        res["RS-only vs RS+NPK"] = pair(("rs", 0), ("rs_npk", 0))
        for k, j in res.items():
            for flag in ["any_flag", "ec_flag", "temp_flag"]:
                a, b = j[j[flag]], j[~j[flag]]
                rows.append({"model": model, "comparison": k, "split by": flag,
                             "n flagged / not": f"{len(a)} / {len(b)}",
                             "decision differs (flagged)": a.flip.mean(), "decision differs (not)": b.flip.mean(),
                             "mean |dp_dry| (flagged)": a.dp.mean(), "mean |dp_dry| (not)": b.dp.mean()})
        view_rows = []
        for v in ["rs", "rs_npk", "mf", "both"]:
            s = W[(v, 0)]
            ev = s.evidence.fillna("").str.lower()
            view_rows.append({"model": model, "view": v, "n": len(s), "water_rate": s.water.mean(),
                              "mean_p_dry": s.p_dry.astype(float).mean(),
                              "confidence |p-0.5|": (s.p_dry.astype(float) - 0.5).abs().mean(),
                              "cites N/P/K/salinity": ev.str.contains("nitrogen|phosph|potass|salin|npk").mean(),
                              "flags a sensor": (s.suspect.fillna("") != "").mean()})
        out[model] = (pd.DataFrame(rows), pd.DataFrame(view_rows))
    return out, R.cost.sum(), R.ok.mean(), len(R)


def fmt(df, cols=None):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda x: "" if pd.isna(x) else (f"{x:.4f}" if "usd" in c else f"{x:.2f}"))
    return df.to_markdown(index=False)


def main(agc_dir, ttu_dir, rq1_csv, report):
    T, CT, DT, Q, complete, spent_a, parsed_a, n_a, base, M = agc(agc_dir)
    TT, spent_t, parsed_t, n_t = ttu(ttu_dir, rq1_csv)
    L = []
    L.append("# RT1 round 1 — RQ2 and RQ3 experiments (exploratory, NOT complete)\n")
    L.append(f"Generated automatically by `code/rt1/analyze.py`. LLM calls: AGC {n_a} (parsed {parsed_a:.1%}, "
             f"cost ${spent_a:.2f}); TTU {n_t} (parsed {parsed_t:.1%}, cost ${spent_t:.2f}).\n")
    L.append("## What is incomplete (read first)\n")
    L.append("- **Exploratory, not confirmatory.** Hypotheses were not pre-registered; thresholds (label 25 g, fault sizes) "
             "were set by the analyst. Results are for generating hypotheses for round 2.\n"
             "- **Ground truth only on AGC 2024, one compartment (Trigger), 263 decision points over 27 days.** "
             "The label (deficit from the scale >= 25 g) is a provisional definition, not an agronomic threshold. "
             "The scale weighs one pot; the probes may sit in other pots.\n"
             "- **TTU data have no ground truth.** TTU results show how advice changes with the data shown, not whether it is right.\n"
             "- **Model diversity is within one provider** (Claude Haiku, Sonnet, Opus via Claude Code CLI). "
             "Different providers (e.g. Gemini, open models) were not run, so 'different models' is a weak test of model diversity.\n"
             "- **Faults are injected, not real** on AGC (offset 1.5 permittivity units; heat artefact 0.4 per degC above 20 degC). "
             "The AGC greenhouse is heated and cool (substrate ~16-30 degC), so the heat fault is mild compared with TTU.\n"
             "- Sampling settings of the CLI cannot be fixed (no temperature/seed control); repetitions measure that noise. "
             "One software environment only.\n"
             "- Fault rows for the same decision point are paired, so they are not independent samples. "
             "CIs are day-block bootstrap of accuracy within each fault.\n")
    L.append("## Part A — AGC 2024 (with scale ground truth)\n")
    npts = M.pid.nunique()
    L.append(f"Decision points: {npts} (hourly 07:00–17:00, 30 Sep–26 Oct 2024). Share labelled dry: {base:.2f}. "
             "Each point is run under 4 fault conditions (clean, one probe offset, all probes offset, shared heat artefact).\n")
    L.append("Share of decision points where every ensemble member returned valid JSON: " +
             ", ".join(f"{k.split(' ')[0]} {v:.0%}" for k, v in complete.items()) + ".\n")
    L.append("### Table A1 — RQ2: accuracy of each condition by fault\n")
    L.append("`missed_dry` = share of dry cases where the advice was 'wait' (the dangerous error). "
             "`all_wrong` = share of cases where all three ensemble members were wrong together (common error).\n")
    L.append(fmt(T) + "\n")
    L.append("### Table A2 — 2x2 summary (accuracy; rows: base models, columns: data)\n")
    piv = T[T.condition.str.startswith("C")].copy()
    piv["cell"] = piv.condition.str[:2]
    for f in FAULT_ORDER:
        s = piv[piv.fault == f].set_index("cell")
        if not len(s):
            continue
        g = lambda c, k="accuracy": s.loc[c, k] if c in s.index else np.nan  # noqa: E731
        L.append(f"**{f}** — same model: same data {g('C3'):.2f} (all wrong {g('C3','all_wrong'):.2f}), "
                 f"split data {g('C5'):.2f} (all wrong {g('C5','all_wrong'):.2f}); different models: same data "
                 f"{g('C4'):.2f} (all wrong {g('C4','all_wrong'):.2f}), split data {g('C6'):.2f} (all wrong {g('C6','all_wrong'):.2f}).\n")
    L.append("### Table A3 — Context ablation (single Haiku, all data)\n")
    L.append(fmt(CT) + "\n")
    L.append("### Table A4 — Did the agent name a faulty probe? (share of cases)\n")
    L.append(fmt(DT) + "\n")
    L.append("### Table A5 — RQ3: which signal predicts wrong advice\n")
    L.append("Signals: probe spread (data disagreement among probes); probe vs water balance (disagreement between the two "
             "evidence paths, from the non-LLM rules); agent disagreement (vote entropy of C4 or C5); low confidence. "
             "`AUROC` > 0.5 means higher signal goes with more errors. `AURC` = area under the risk–coverage curve "
             "(lower is better). `acc@50%` = accuracy on the 50% of cases the signal trusts most. "
             "`cost_dX` = lowest expected cost per decision, (1−coverage)·d + errors/n, when asking a person costs d "
             "(an error costs 1). Pooled over all four fault conditions.\n")
    L.append(fmt(Q) + "\n")
    L.append("## Part B — TTU round 1 (no ground truth): does data disagreement reach the advice?\n")
    for model, (tab, views) in TT.items():
        L.append(f"### Table B1 ({model}) — advice under different data views\n")
        L.append(fmt(views) + "\n")
        L.append(f"### Table B2 ({model}) — decision differences, split by RQ1 data-disagreement flags\n")
        L.append("Rows starting with 'noise' compare two runs of the same view: they show how much advice changes "
                 "by chance. A view difference only matters if it is larger than this noise.\n")
        L.append(fmt(tab) + "\n")
    Path(report).write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:5])
