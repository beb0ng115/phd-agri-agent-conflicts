"""Best-effort advisory SYSTEM with case memory (RAG), evaluated online in time order on real AGC cases.

Online protocol: for a decision on day D of compartment c, every threshold, model and memory uses only
cases from days before D (own compartment), plus, for cross-team memory, the other compartment's season.
The first 5 days of each compartment are warm-up and are not scored.

SYSTEM (LLM): validator + tool verdicts of the two evidence paths (probe path P, water-balance path W) +
memory (8 most similar past cases with their scale outcome, and the share of 'short' among past cases
with the same P/W pattern) + structured spec answer + output check with one revision + ladder (Qwen3-235B,
Gemini 2.5 Flash) when paths conflict, the validator flags or the agent is unsure. Deferred to a person
only if conflict remains after the ladder and memory is inconclusive.

Non-LLM baselines: two-path rule with deferral; two-path + memory resolves conflicts; kNN; logistic regression.

Usage: python system.py <timeseries_dir> <spec.yaml> <out_dir> run|report [report.md] [--configs A,B]
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ARGV = list(sys.argv)
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).parent))
from agc_cases import load, table  # noqa: E402
from agc_cases_v2 import CONTEXT, DEF  # noqa: E402
from pipeline import PRIMARY, XPROV, Caller, parse_obj, probe_index, spec_violations, validate  # noqa: E402
from spec_cases import local_refs  # noqa: E402

COMPS = {"trigger": {"start": "2024-09-26", "end": "2024-11-20", "tau": 25.0},
         "agrifusion": {"start": "2024-10-04", "end": "2024-11-19", "tau": None}}
WARMUP_DAYS = 5
FEATS = ["hour", "idx", "h", "rad", "drain", "irr", "dprobe"]
CONFIGS = {
    "SYS": dict(tools=True, validator=True, memory="both", ladder=True),
    "SYS - memory": dict(tools=True, validator=True, memory=None, ladder=True),
    "SYS memory self only": dict(tools=True, validator=True, memory="self", ladder=True),
    "SYS memory other team only": dict(tools=True, validator=True, memory="other", ladder=True),
    "SYS - ladder": dict(tools=True, validator=True, memory="both", ladder=False),
    "SYS - tools": dict(tools=False, validator=True, memory="both", ladder=True),
    # Iter 3: the agent also gets the learned model's probability as a tool on every case
    # Extended test: second primary agent (Qwen3-235B, open weights); ladder = the other two models
    "SYS[qwen]": dict(tools=True, validator=True, memory="both", primary="or:qwen/qwen3-235b-a22b-2507",
                      ladder=["or:mistralai/mistral-small-3.2-24b-instruct", "or:google/gemini-2.5-flash"]),
    # Iter 10: per-team profile from the team's own past days (when it irrigates; what short vs adequate cases looked like)
    "SYS + team profile": dict(tools=True, validator=True, memory="both", ladder=True, team_profile=True),
    # Iter 5: the agent gets the compartment's own base rates (overall and at this hour) from past days
    "SYS + base rate": dict(tools=True, validator=True, memory="both", ladder=True, base_rate=True),
    "SYS + model tool": dict(tools=True, validator=True, memory="both", ladder=True, model_tool=True),
    # Iter 23: execution agent of the daily sprint - SYS plus a note on this hour's checkpoint of the morning plan
    # (acceptance criterion, which parts failed, backtest record). Notes are filled into PLAN_NOTES by exec_agent.py.
    "SYS + sprint plan": dict(tools=True, validator=True, memory="both", ladder=True, plan_note=True),
    # Batch 27 Nov, A9: same system, other seeds for the primary agent (seed 1 is "SYS")
    "SYS seed2": dict(tools=True, validator=True, memory="both", ladder=True, seed=2),
    "SYS seed3": dict(tools=True, validator=True, memory="both", ladder=True, seed=3),
    # Batch 27 Nov, A12: the probe readings, their reference values and the probe-path verdict are withheld
    "SYS - probes": dict(tools=True, validator=True, memory="both", ladder=True, hide_probes=True),
    # Block B5 (UI/UX for the agent): the two raw 3-hour tables are replaced by one line with the seven computed features
    "SYS compact": dict(tools=True, validator=True, memory="both", ladder=True, compact=True),
    # Block B7 (data layer): cross-team memory restricted to days before the case (fixes the Iter 29 protocol flaw)
    "SYS mem datefilter": dict(tools=True, validator=True, memory="both", ladder=True, mem_datefilter=True),
    # Block B7: larger retrieval from the own compartment only
    "SYS mem k16 self": dict(tools=True, validator=True, memory="self", ladder=True, mem_k=16),
}
# Experiment C3 (thesis core: is a disagreement informative only when the parties hold independent evidence?).
# One primary call, no memory, no validator, no ladder, so that each agent sees exactly one evidence view:
#   P  = substrate probes only        W = irrigation log, drain, hours since last shot only        PW = both
for _v in ("P", "W", "PW"):
    for _s in (1, 2):
        CONFIGS[f"VIEW {_v} seed{_s}"] = dict(tools=True, validator=False, memory=None, ladder=False, view=_v, seed=_s)
# Validation across models (pre-registered 27 Nov 2026): the PRIMARY agent alone (SYS package, no ladder) for each model.
PANEL = {"llama33": "or:meta-llama/llama-3.3-70b-instruct", "gemma27": "or:google/gemma-3-27b-it", "qwen": "or:qwen/qwen3-235b-a22b-2507",
         "gemini": "or:google/gemini-2.5-flash", "gpt41mini": "or:openai/gpt-4.1-mini", "mistral": PRIMARY}
for _t, _m in PANEL.items():
    for _s in (1, 2, 3):
        CONFIGS[f"PRIM {_t} seed{_s}"] = dict(tools=True, validator=True, memory="both", ladder=False, primary=_m, seed=_s)
    for _v in ("P", "W", "PW"):
        CONFIGS[f"VIEW {_v} {_t}"] = dict(tools=True, validator=False, memory=None, ladder=False, view=_v, seed=1, primary=_m)
# Pilot D16: the full SYS system with Gemini 2.5 Flash as primary agent (ladder = the two open-weight models)
# Pilot D17: the three probes are summarised (mean, lowest, highest) so that the answer cannot depend on probe order
for _s in (1, 2, 3):
    CONFIGS[f"SYS agg probes seed{_s}"] = dict(tools=True, validator=True, memory="both", ladder=True, agg_probes=True, seed=_s)
CONFIGS["SYS[gemini]"] = dict(tools=True, validator=True, memory="both", primary="or:google/gemini-2.5-flash",
                              ladder=["or:mistralai/mistral-small-3.2-24b-instruct", "or:qwen/qwen3-235b-a22b-2507"])
# Pilot D19: the same system on hours where a conflict between the two evidence paths was created by corrupting one
# path (created_conflicts.py). Separate names so that the cache keys differ from the clean runs.
for _k in ("probe", "log"):
    CONFIGS[f"SYS conflict {_k}"] = dict(tools=True, validator=True, memory="both", ladder=True)
# Pilot D22: SYS on a case table whose probe reference values come from PAST days only (past_refs.py).
CONFIGS["SYS past refs"] = dict(tools=True, validator=True, memory="both", ladder=True)
for _s in (2, 3):  # Pilot D26: clean baseline over seeds
    CONFIGS[f"SYS past refs seed{_s}"] = dict(tools=True, validator=True, memory="both", ladder=True, seed=_s)
# Pilot D27: what SYS takes from the site's own outcomes (past-only index). Tool verdicts use thresholds learned from
# the site's labels; the memory holds the site's past cases with their outcomes.
CONFIGS["SYS past refs no site labels"] = dict(tools=False, validator=True, memory=None, ladder=True)
for _s in (2, 3):  # Pilot D32: seeds of the label-free agent
    CONFIGS[f"SYS past refs no site labels seed{_s}"] = dict(tools=False, validator=True, memory=None, ladder=True, seed=_s)
CONFIGS["SYS past refs tools only"] = dict(tools=True, validator=True, memory=None, ladder=True)
# Pilot D42: SYS past refs re-run on a case table whose Trigger label uses another threshold tau (g); the tool
# thresholds, the memory outcomes and the base rates then all follow that label (tau_sys_rerun.py).
for _t in (15, 20, 22, 24, 26, 28, 30, 35):
    CONFIGS[f"SYS past refs tau{_t}"] = dict(tools=True, validator=True, memory="both", ladder=True)
CONFIGS["SYS past refs own memory only"] = dict(tools=False, validator=True, memory="self", ladder=True)
PLAN_NOTES = {}


def bacc(y, yh):
    y, yh = np.asarray(y), np.asarray(yh)
    return np.mean([(yh[y == 1] == 1).mean(), (yh[y == 0] == 0).mean()])


def build(ts_dir):
    rows = []
    for comp, cfg in COMPS.items():
        d = load(f"{ts_dir}/{comp}.csv", f"{ts_dir}/weather.csv")
        d["mass_f"] = d.mass.interpolate(limit=3)
        d = d.loc[(pd.Timestamp(cfg["start"]) - pd.Timedelta("1D")).strftime("%Y-%m-%d"): cfg["end"]]
        d["deficit"] = d.mass_f.rolling("24h").max() - d.mass_f
        pts = d[(d.index.minute == 0) & d.index.hour.isin(range(7, 18))].loc[cfg["start"]:cfg["end"]]
        pts = pts.dropna(subset=["mass_f", "p1", "p2", "p3", "deficit"])
        tau = cfg["tau"] if cfg["tau"] is not None else float(pts.deficit.quantile(0.64))
        refs = {}
        for t, row in pts.iterrows():
            day = t.date()
            if day not in refs:
                refs[day] = local_refs(d, day)
            win = d.loc[t - pd.Timedelta("3h"): t - pd.Timedelta("5min")]
            pm = win[["p1", "p2", "p3"]].mean(axis=1)
            rows.append({"comp": comp, "t": t, "day": day, "pid": f"{comp}-{t:%Y%m%d%H}", "row": row, "win": win,
                         "refs": refs[day], "hour": t.hour, "idx": probe_index(win, refs[day]), "h": row.h_since_irr,
                         "rad": row.rad_sum_today, "drain": win.drain_l_m2_today.iloc[-1], "irr": win.irr_min_today.iloc[-1],
                         "dprobe": pm.iloc[-1] - pm.iloc[0], "flags": validate(win),
                         "dry": int(row.deficit >= tau), "deficit": row.deficit, "tau": tau})
    C = pd.DataFrame(rows)
    C["idx"] = C.idx.fillna(C.idx.median())
    for f_ in FEATS:  # baselines need finite features; medians per compartment
        C[f_] = C[f_].astype(float)
        C[f_] = C.groupby("comp")[f_].transform(lambda v: v.fillna(v.median()))
    days = {c: sorted(C[C.comp == c].day.unique()) for c in COMPS}
    C["day_no"] = [days[c].index(dy) for c, dy in zip(C.comp, C.day)]
    C["scored"] = C.day_no >= WARMUP_DAYS
    # expanding-window thresholds for the two paths (own compartment, past days only)
    Wh, Pt = {}, {}
    for c in COMPS:
        for dy in days[c]:
            tr = C[(C.comp == c) & (C.day < dy)]
            if tr.day.nunique() < 3:
                continue
            Wh[(c, dy)] = max(((bacc(tr.dry, (tr.h >= H).astype(int)), H) for H in np.arange(0.5, 24, 0.5)))[1]
            Pt[(c, dy)] = max(((bacc(tr.dry, (tr.idx < th).astype(int)), th) for th in np.arange(-1.0, 2.0, 0.05)))[1]
    C["Wh"] = [Wh.get((c, dy), np.nan) for c, dy in zip(C.comp, C.day)]
    C["Pt"] = [Pt.get((c, dy), np.nan) for c, dy in zip(C.comp, C.day)]
    # online gradient-boosting probability (own compartment, past days only) -> offered to the agent as a tool
    from sklearn.ensemble import GradientBoostingClassifier  # noqa: PLC0415
    C["p_gb"] = np.nan
    for c in COMPS:
        for dy in days[c][3:]:
            tr = C[(C.comp == c) & (C.day < dy)]
            te = (C.comp == c) & (C.day == dy)
            if tr.dry.nunique() == 2:
                gb = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(tr[FEATS].values, tr.dry.values)
                C.loc[te, "p_gb"] = gb.predict_proba(C.loc[te, FEATS].values)[:, 1]
    C["pv"] = np.where(C.idx < C.Pt, "dry", "adequate")
    C["wv"] = np.where(C.h >= C.Wh, "dry", "adequate")
    return C


def memory_for(C, case, mode, k=8, datefilter=False):
    if mode is None:
        return None, None
    own = C[(C.comp == case.comp) & (C.day < case.day)]
    other = C[(C.comp != case.comp) & (C.day < case.day)] if datefilter else C[C.comp != case.comp]
    M = {"self": own, "other": other, "both": pd.concat([own, other])}[mode]
    if len(M) < 10 or not np.isfinite(case.Pt) or not np.isfinite(case.Wh):
        return None, None
    M = M.copy()
    # re-evaluate past cases with the CURRENT thresholds (the other team uses its own scale, so its own thresholds)
    own_mask = M.comp == case.comp
    M.loc[own_mask, "pv"] = np.where(M.loc[own_mask, "idx"] < case.Pt, "dry", "adequate")
    M.loc[own_mask, "wv"] = np.where(M.loc[own_mask, "h"] >= case.Wh, "dry", "adequate")
    Z = M[FEATS].astype(float)
    mu, sd = Z.mean(), Z.std().replace(0, 1)
    q = (pd.Series({f: getattr(case, f) for f in FEATS}).astype(float) - mu) / sd
    dist = (((Z - mu) / sd - q) ** 2).sum(axis=1)
    nn = M.loc[dist.nsmallest(k).index]
    same = M[(M.pv == case.pv) & (M.wv == case.wv)]
    stat = (len(same), float(same.dry.mean()) if len(same) else np.nan)
    return nn, stat


def memory_text(nn, stat, case):
    lines = ["Similar past cases from the record (outcome measured afterwards by the scale):",
             "team\tdate hour\tprobe_path\twater_path\thours_since_shot\tprobe_index\toutcome"]
    for r in nn.itertuples():
        lines.append(f"{'same team' if r.comp == case.comp else 'other team'}\t{r.t:%m-%d %Hh}\t{r.pv}\t{r.wv}\t{r.h:.1f}\t{r.idx:.2f}\t"
                     f"{'SHORT' if r.dry else 'adequate'}")
    n, s = stat
    lines.append(f"In the record, cases with probe path = {case.pv} and water path = {case.wv}: n = {n}, "
                 f"share short of water = {s:.2f}." if n else "No past cases with this probe/water pattern.")
    return "\n".join(lines)


SPEC_SYS = (
    "You are an irrigation advisor that must be right. Evidence: (1) probe path P and (2) water-balance path W are "
    "independent; the three probes count as ONE path. (3) A record of similar past cases with their measured outcome. "
    "Rules: assess P and W separately; if they agree, follow them unless the record clearly contradicts; if they disagree, "
    "use the record and the input checks to decide which path to trust and say why; if you still cannot tell, set "
    "escalate = true. Reply with one JSON object and nothing else: {\"path_P\": {\"assessment\": \"dry|adequate|unknown\", "
    "\"evidence\": \"...\"}, \"path_W\": {\"assessment\": \"dry|adequate|unknown\", \"evidence\": \"...\"}, \"conflict\": bool, "
    "\"memory_says\": \"short|adequate|unclear\", \"decision\": \"water_now|no_water_now\", \"p_dry\": number 0-1, "
    "\"suspect_sensors\": [], \"escalate\": bool}")


def prompt(cfg, C, case):
    wet, dry = case.refs
    win, row = case.win, case.row
    parts = [f"Context: {CONTEXT}", DEF, f"Time: {case.t:%Y-%m-%d %H:%M} local."]
    if cfg.get("view"):
        v = cfg["view"]
        if "P" in v:
            parts += ["Reference values from nearby days (median): " + "; ".join(
                          f"probe{i} ~{wet[f'p{i}']} soon after a midday watering, ~{dry[f'p{i}']} before the first shot of the morning"
                          for i in (1, 2, 3)) + ".",
                      "Substrate probes, last 3 hours (30-min means):\n" + table(
                          win, ["p1", "p2", "p3", "t1", "t2", "t3"],
                          ["probe1_perm_%", "probe2_perm_%", "probe3_perm_%", "probe1_temp_C", "probe2_temp_C", "probe3_temp_C"])]
        else:
            parts.append("You have no access to the substrate probes: set path_P to \"unknown\".")
        if "W" in v:
            parts += ["Irrigation and drain, last 3 hours (30-min means):\n" + table(
                          win, ["irr_min_today", "drain_l_m2_today"], ["irrigation_min_today", "drain_l_per_m2_today"]),
                      f"Hours since last irrigation shot: {case.h:.1f}."]
        else:
            parts.append("You have no access to the irrigation log or the drain measurement: set path_W to \"unknown\".")
        parts.append("Climate, last 3 hours (30-min means):\n" + table(win, ["t_air", "rad_out"], ["air_temp_C", "outside_radiation_W_m2"]) +
                     f"\nOutside radiation so far today: {row.rad_sum_today:.2f} MJ/m2.")
        tools = []
        if "P" in v:
            tools.append(f"probe path P = {case.pv.upper()} (wetness index {case.idx:.2f})")
        if "W" in v:
            tools.append(f"water-balance path W = {case.wv.upper()} ({case.h:.1f} h since last shot)")
        parts.append("Tool results (code, thresholds learned from past days): " + "; ".join(tools) + ".")
        parts.append("Decide: is the pot short of water now? Return the JSON only.")
        return SPEC_SYS, "\n\n".join(parts), None
    if cfg.get("hide_probes"):
        parts.append("The substrate probes are offline in this window: no probe readings are available.")
    elif cfg.get("agg_probes"):
        w2 = win.copy()
        pr = w2[["p1", "p2", "p3"]]
        w2["pm"], w2["plo"], w2["phi"], w2["tm"] = pr.mean(axis=1), pr.min(axis=1), pr.max(axis=1), w2[["t1", "t2", "t3"]].mean(axis=1)
        parts += [f"Reference values from nearby days (mean of the three probes): ~{np.mean([wet[f'p{i}'] for i in (1, 2, 3)]):.1f} soon after a midday "
                  f"watering, ~{np.mean([dry[f'p{i}'] for i in (1, 2, 3)]):.1f} before the first shot of the morning.",
                  "Substrate probes, last 3 hours (30-min means; the three probes are summarised, their order carries no meaning):\n" + table(
                      w2, ["pm", "plo", "phi", "tm"], ["probe_mean_perm_%", "lowest_probe_perm_%", "highest_probe_perm_%", "mean_probe_temp_C"])]
    else:
        parts += ["Reference values from nearby days (median): " + "; ".join(
                      f"probe{i} ~{wet[f'p{i}']} soon after a midday watering, ~{dry[f'p{i}']} before the first shot of the morning"
                      for i in (1, 2, 3)) + ".",
                  "Substrate probes, last 3 hours (30-min means):\n" + table(
                      win, ["p1", "p2", "p3", "t1", "t2", "t3"],
                      ["probe1_perm_%", "probe2_perm_%", "probe3_perm_%", "probe1_temp_C", "probe2_temp_C", "probe3_temp_C"])]
    parts += ["Irrigation and climate, last 3 hours (30-min means):\n" + table(
                 win, ["irr_min_today", "drain_l_m2_today", "t_air", "rad_out"],
                 ["irrigation_min_today", "drain_l_per_m2_today", "air_temp_C", "outside_radiation_W_m2"]),
             f"Hours since last irrigation shot: {case.h:.1f}. Outside radiation so far today: {row.rad_sum_today:.2f} MJ/m2."]
    if cfg.get("compact"):
        parts = parts[:3] + ["Readings now, computed by code from the last 3 hours: probe wetness index "
                             f"{case.idx:.2f} (0 = as dry as before the first shot of the morning on nearby days, 1 = as wet as soon "
                             f"after a midday watering); change of the mean probe reading over 3 h {case.dprobe:+.2f}; irrigation "
                             f"today {case.irr:.0f} min; drain today {case.drain:.2f} l/m2.", parts[-1]]
    if cfg["tools"] and cfg.get("hide_probes"):
        parts.append(f"Tool results (code, thresholds learned from past days): probe path P = UNAVAILABLE; "
                     f"water-balance path W = {case.wv.upper()} ({case.h:.1f} h since last shot).")
    elif cfg["tools"]:
        parts.append(f"Tool results (code, thresholds learned from past days): probe path P = {case.pv.upper()} "
                     f"(wetness index {case.idx:.2f}); water-balance path W = {case.wv.upper()} ({case.h:.1f} h since last shot).")
    if cfg.get("model_tool") and np.isfinite(case.p_gb):
        parts.append(f"Statistical model (gradient boosting trained on past days of this compartment): probability short of water = "
                     f"{case.p_gb:.2f}. It is usually right when below 0.35 or above 0.65 and unreliable in between.")
    if cfg.get("team_profile"):
        own = C[(C.comp == case.comp) & (C.day < case.day)]
        if len(own) >= 30 and own.dry.nunique() == 2:
            sh, ad = own[own.dry == 1], own[own.dry == 0]
            parts.append(
                "Profile of THIS compartment from its own past days (measured outcomes): "
                f"typical hours since the last shot at this time of day: {own[own.hour == case.hour].h.median():.1f} h. "
                f"Cases that turned out SHORT of water had median probe wetness index {sh.idx.median():.2f}, "
                f"{sh.h.median():.1f} h since the last shot and {sh.rad.median():.1f} MJ/m2 radiation so far; "
                f"cases that turned out ADEQUATE had index {ad.idx.median():.2f}, {ad.h.median():.1f} h and {ad.rad.median():.1f} MJ/m2. "
                "Each team runs its own irrigation strategy, so judge this case against this compartment's own pattern, "
                "not against a general expectation.")
    if cfg.get("base_rate"):
        own = C[(C.comp == case.comp) & (C.day < case.day)]
        hr = own[own.hour == case.hour]
        if len(own) >= 20 and len(hr) >= 3:
            parts.append(f"Base rates in this compartment so far (measured by the scale on past days): short of water in "
                         f"{own.dry.mean():.0%} of all decision hours; at {int(case.hour):02d}:00 in {hr.dry.mean():.0%} of {len(hr)} past days. "
                         "Your advice should not say 'water' much more often than these rates unless today's evidence clearly differs.")
    if cfg["validator"]:
        parts.append("Input checks: " + ("; ".join(case.flags) if case.flags else "no problems found") + ".")
    nn, stat = memory_for(C, case, cfg["memory"], k=cfg.get("mem_k", 8), datefilter=cfg.get("mem_datefilter", False))
    if nn is not None:
        parts.append(memory_text(nn, stat, case))
    if cfg.get("plan_note") and case.pid in PLAN_NOTES:
        parts.append(PLAN_NOTES[case.pid])
    parts.append("Decide: is the pot short of water now? Return the JSON only.")
    return SPEC_SYS, "\n\n".join(parts), stat


def decide(cfg_name, cfg, C, case, K):
    sys_, user, stat = prompt(cfg, C, case)
    base = f"{case.pid}|{cfg_name}"
    r = K.get(base + "|primary", cfg.get("primary", PRIMARY) + "#" + str(cfg.get("seed", 1)), sys_, user)
    cost, calls = r["cost"], 1
    o = parse_obj(r["raw"])
    if spec_violations(o, case.wv):
        r2 = K.get(base + "|revise", cfg.get("primary", PRIMARY) + "#" + str(cfg.get("seed", 1)), sys_, user + "\n\nYour previous answer:\n" + r["raw"][:1500] +
                   "\n\nIt is invalid or inconsistent (missing fields, conflict not flagged, or decision against two agreeing "
                   "paths). Return a corrected JSON.")
        cost += r2["cost"]; calls += 1
        o = parse_obj(r2["raw"])
        if spec_violations(o, case.wv):
            return "deferred", cost, calls
    dec = str(o.get("decision", "")).lower()
    try:
        pdry = float(o.get("p_dry", 0.5))
    except Exception:  # noqa: BLE001
        pdry = 0.5
    conflict = bool(o.get("conflict")) or (cfg["tools"] and case.pv != case.wv)
    trigger = conflict or abs(pdry - 0.5) < 0.25 or (cfg["validator"] and bool(case.flags)) or bool(o.get("escalate"))
    votes = [int(dec == "water_now")]
    if trigger and cfg["ladder"]:
        for i, m in enumerate(cfg["ladder"] if isinstance(cfg["ladder"], list) else XPROV):
            rm = K.get(base + f"|ladder{i}", m, sys_, user)
            cost += rm["cost"]; calls += 1
            om = parse_obj(rm["raw"])
            dm = str((om or {}).get("decision", "")).lower()
            if dm in ("water_now", "no_water_now"):
                votes.append(int(dm == "water_now"))
    mem_clear = stat is not None and stat[0] >= 5 and abs(stat[1] - 0.5) >= 0.15
    if conflict and len(set(votes)) > 1 and not mem_clear:
        return "deferred", cost, calls
    if not cfg["ladder"] and bool(o.get("escalate")) and not mem_clear:
        return "deferred", cost, calls
    return int(np.mean(votes) > 0.5), cost, calls


def baselines(C):
    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
    out = []
    for case in C[C.scored].itertuples():
        own = C[(C.comp == case.comp) & (C.day < case.day)]
        b = {"pid": case.pid, "comp": case.comp, "dry": case.dry, "deficit": case.deficit, "tau": case.tau, "cost": 0.0, "calls": 0}
        both = None if case.pv != case.wv else int(case.pv == "dry")
        out.append({**b, "config": "RULE two paths, defer if disagree", "outcome": "deferred" if both is None else both})
        same = own[(own.pv == case.pv) & (own.wv == case.wv)]
        if both is None:
            res = int(same.dry.mean() >= 0.5) if len(same) >= 5 and abs(same.dry.mean() - 0.5) >= 0.15 else "deferred"
        else:
            res = both
        out.append({**b, "config": "RULE two paths + memory resolves conflicts (no LLM)", "outcome": res})
        out.append({**b, "config": "RULE water balance only", "outcome": int(case.wv == "dry")})
        Z = own[FEATS].astype(float); mu, sd = Z.mean(), Z.std().replace(0, 1)
        q = (pd.Series({f: getattr(case, f) for f in FEATS}).astype(float) - mu) / sd
        nn = own.loc[(((Z - mu) / sd - q) ** 2).sum(axis=1).nsmallest(8).index]
        out.append({**b, "config": "kNN (k=8, own past days)", "outcome": int(nn.dry.mean() >= 0.5)})
        X = ((Z - mu) / sd).values
        if own.dry.nunique() == 2:
            lr = LogisticRegression(max_iter=500).fit(X, own.dry.values)
            out.append({**b, "config": "Logistic regression (own past days)", "outcome": int(lr.predict(q.values.reshape(1, -1))[0])})
    return pd.DataFrame(out)


def subset(S):
    import os
    if os.environ.get("ONLY_COMP"):          # pilots on one compartment (D16: Trigger, whose label is valid)
        S = S[S.comp == os.environ["ONLY_COMP"]]
    """dev = even day numbers, holdout = odd day numbers (set with --subset=dev|holdout|all)."""
    sel = [x for x in ARGV if x.startswith("--subset=")]
    which = sel[0].split("=", 1)[1] if sel else "all"
    if which == "dev":
        return S[S.day_no % 2 == 0]
    if which == "holdout":
        return S[S.day_no % 2 == 1]
    return S


def main():
    a = ARGV
    ts_dir, spec_yaml, out, mode = a[1], a[2], Path(a[3]), a[4]
    out.mkdir(parents=True, exist_ok=True)
    C = build(ts_dir)
    print("cases", len(C), "scored", int(C.scored.sum()), flush=True)
    K = Caller(out / "calls.jsonl")
    sel = [x for x in a if x.startswith("--configs=")]
    names = sel[0].split("=", 1)[1].split(",") if sel else ["SYS"]
    if mode == "run":
        S = subset(C[C.scored])
        jobs = [(n, row) for n in names for row in S.itertuples()]
        res = []
        with ThreadPoolExecutor(24) as ex:
            for (n, case), (outc, cost, calls) in zip(jobs, ex.map(lambda j: decide(j[0], CONFIGS[j[0]], C, j[1], K), jobs)):
                res.append({"config": n, "pid": case.pid, "comp": case.comp, "dry": case.dry, "deficit": case.deficit,
                            "tau": case.tau, "outcome": outc, "cost": cost, "calls": calls})
        prev = out / "outcomes.csv"
        R = pd.DataFrame(res)
        if prev.exists():
            old = pd.read_csv(prev)
            R = pd.concat([old[~old.config.isin(names)], R])
        R.to_csv(prev, index=False)
        print("calls cached:", len(K.cache), "USD total:", round(sum(r["cost"] for r in K.cache.values()), 3), flush=True)
        return
    R = pd.concat([pd.read_csv(out / "outcomes.csv"), baselines(C)])
    R = R[R.pid.isin(set(subset(C[C.scored]).pid))]
    R["deferred"] = R.outcome.astype(str) == "deferred"
    R["dec"] = pd.to_numeric(R.outcome, errors="coerce")
    R["clear"] = (R.deficit - R.tau).abs() >= 0.2 * R.tau

    def summ(g):
        cov = 1 - g.deferred.mean()
        c = g[~g.deferred]
        err = (c.dec != c.dry).sum() / len(g)
        return pd.Series({"n": len(g), "coverage": cov, "bal. acc (decided)": bacc(c.dry, c.dec),
                          "missed dry": 1 - (c[c.dry == 1].dec == 1).mean(), "error rate (all)": err,
                          "cost d=0.1": (1 - cov) * 0.1 + err, "cost d=0.2": (1 - cov) * 0.2 + err,
                          "cost d=0.35": (1 - cov) * 0.35 + err, "LLM calls": g.calls.mean(), "USD/decision": g.cost.mean()})
    blocks = []
    for label, sub in [("All scored real cases", R), ("Clear cases (deficit not within ±20% of the threshold)", R[R.clear])]:
        S = pd.concat([sub.groupby(["config", "comp"]).apply(summ).reset_index(),
                       sub.groupby("config").apply(summ).reset_index().assign(comp="both")]).sort_values(["comp", "cost d=0.2"])
        for col in S.columns:
            if S[col].dtype.kind == "f":
                S[col] = S[col].map(lambda x: f"{x:.5f}" if col == "USD/decision" else f"{x:.3f}")
        blocks.append(f"## {label}\n\n" + S.to_markdown(index=False))
    txt = ["# Online evaluation on real AGC cases: SYSTEM with memory vs baselines — NOT complete\n",
           f"Time-ordered: thresholds, memory and baselines use only past days (own compartment; cross-team memory uses the "
           f"other compartment's season). First {WARMUP_DAYS} days per compartment are warm-up. Trigger label: deficit >= 25 g; "
           "Agrifusion (scale in kg): above its 64th percentile. Primary Mistral Small 3.2 24B; ladder Qwen3-235B + Gemini 2.5 "
           "Flash (OpenRouter, ZDR). Expected cost = (1 - coverage)·d + errors / n.\n"] + blocks + [
           f"\nLLM calls cached: {len(K.cache)}; USD {sum(r['cost'] for r in K.cache.values()):.3f}."]
    Path(a[5]).write_text("\n\n".join(txt))
    print("\n\n".join(txt))


if __name__ == "__main__":
    main()
