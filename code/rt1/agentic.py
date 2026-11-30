"""Iter 17: AGENTIC — per-case agent that calls tools on demand instead of receiving one fixed prompt.

SYS (Iters 1-13) pushes everything into one prompt: tool verdicts, input checks, memory. Here the agent
starts from the raw readings only and decides what to look up, as a developer would with a debugger:
  query_record   filter this compartment's past cases with its own condition -> n, share short, examples
  similar_cases  the k most similar past cases with their measured outcome
  model          probability from the gradient-boosting model tool
  path_verdicts  verdicts of the probe path and the water-balance path (thresholds learned on past days)
  input_checks   validator flags on the last 3 hours
  hour_profile   what this hour usually looks like in this compartment
At most MAX_TOOLS tool calls, then a final JSON answer. One LLM call per step; the transcript is replayed.

Online protocol: every tool uses this compartment's days before the case's day only.
Outputs preds_<tag>_<comp>.csv with p_policy = the agent's final p_dry, so policy_ci.report scores it
exactly like Iters 13-16 (online calibration, ask band tuned online, dev subset only).

Usage: python agentic.py <timeseries_dir> <out_dir> [model]
"""
import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ARGS = list(sys.argv)
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import policy_ci as PC  # noqa: E402
import system as SY  # noqa: E402
from agc_cases import table  # noqa: E402
from agc_cases_v2 import CONTEXT, DEF  # noqa: E402
from pipeline import PRIMARY  # noqa: E402

FEATS = SY.FEATS
MAX_TOOLS = 4
PC.BUDGET_USD = 2.8

SYS_PROMPT = (
    "You are an irrigation advisor that must be right. You see the raw readings of one decision hour and can look things up "
    "before you answer. Work like an engineer debugging: form a hypothesis from the readings, then call the tool that would "
    "confirm or refute it. Evidence from the probes and evidence from the irrigation log / drain are independent paths; the "
    "three probes count as one path.\n\n"
    "Tools (reply with ONE JSON object per step and nothing else):\n"
    "{\"tool\": \"query_record\", \"condition\": \"<expression>\"}  past cases of this compartment matching your condition: "
    "how many, share that were short of water, a few examples. The condition is a Python-style expression over hour, idx, h, "
    "rad, drain, irr, dprobe (see feature list), e.g. \"h > 3 and idx < 0.4 and hour >= 12\".\n"
    "{\"tool\": \"similar_cases\"}  the 8 most similar past cases with their measured outcome.\n"
    "{\"tool\": \"model\"}  probability short of water from a statistical model trained on past days.\n"
    "{\"tool\": \"path_verdicts\"}  verdicts of the probe path and the water-balance path, with their learned thresholds.\n"
    "{\"tool\": \"input_checks\"}  automatic checks on the sensor inputs of the last 3 hours.\n"
    "{\"tool\": \"hour_profile\"}  what this hour of the day usually looks like in this compartment.\n"
    f"You may call at most {MAX_TOOLS} tools, one per step; call only what you need. Then give the final answer:\n"
    "{\"final\": {\"decision\": \"water_now|no_water_now\", \"p_dry\": <number 0-1>, \"escalate\": true|false, "
    "\"reason\": \"<one sentence naming the evidence you trust>\"}}\n"
    "p_dry is your probability that the pot is short of water now; set escalate = true if the evidence cannot settle it.")


def first_prompt(case):
    wet, dry = case.refs
    win, row = case.win, case.row
    return "\n\n".join([
        f"Context: {CONTEXT}", DEF, "Features of this case (also the names usable in query_record):\n" + PC.FEATURE_DOC,
        f"Time: {case.t:%Y-%m-%d %H:%M} local.",
        "Reference values from nearby days (median): " + "; ".join(
            f"probe{i} ~{wet[f'p{i}']} soon after a midday watering, ~{dry[f'p{i}']} before the first shot of the morning"
            for i in (1, 2, 3)) + ".",
        "Substrate probes, last 3 hours (30-min means):\n" + table(
            win, ["p1", "p2", "p3", "t1", "t2", "t3"],
            ["probe1_perm_%", "probe2_perm_%", "probe3_perm_%", "probe1_temp_C", "probe2_temp_C", "probe3_temp_C"]),
        "Irrigation and climate, last 3 hours (30-min means):\n" + table(
            win, ["irr_min_today", "drain_l_m2_today", "t_air", "rad_out"],
            ["irrigation_min_today", "drain_l_per_m2_today", "air_temp_C", "outside_radiation_W_m2"]),
        "This case: " + ", ".join(f"{f} = {getattr(case, f):.2f}" for f in FEATS) + ".",
        "Step 1: call a tool or give the final answer."])


def run_tool(o, C, case):
    own = C[(C.comp == case.comp) & (C.day < case.day)]
    name = str(o.get("tool", ""))
    if name == "query_record":
        try:
            code = PC.compile_condition(o.get("condition"))
        except ValueError as e:
            return f"query_record failed: {e}"
        keep = []
        for r in own[FEATS].astype(float).itertuples(index=False):
            try:
                keep.append(bool(eval(code, {"__builtins__": {}}, {**PC.ALLOWED_FUNCS, **dict(zip(FEATS, r))})))  # noqa: S307
            except ZeroDivisionError:
                keep.append(False)
        M = own[np.array(keep, bool)] if len(own) else own
        if len(M) == 0:
            return f"query_record[{o.get('condition')}]: no past case matches ({len(own)} past cases in the record)."
        return (f"query_record[{o.get('condition')}]: {len(M)} of {len(own)} past cases match; {M.dry.mean():.0%} of them were SHORT "
                f"of water (all past cases: {own.dry.mean():.0%}). Most recent matches:\n" + PC.case_rows(M.tail(6)))
    if name == "similar_cases":
        nn, stat = SY.memory_for(C, case, "self")
        return SY.memory_text(nn, stat, case) if nn is not None else "similar_cases: not enough past cases yet."
    if name == "model":
        return (f"model: probability short of water = {case.p_gb:.2f} (gradient boosting on past days; usually right below 0.35 "
                "or above 0.65, unreliable in between)." if np.isfinite(case.p_gb) else "model: not available yet.")
    if name == "path_verdicts":
        return (f"path_verdicts: probe path P = {case.pv.upper()} (wetness index {case.idx:.2f}, dry below {case.Pt:.2f}); "
                f"water-balance path W = {case.wv.upper()} ({case.h:.1f} h since last shot, dry from {case.Wh:.1f} h). "
                "Both thresholds were learned on past days of this compartment.")
    if name == "input_checks":
        return "input_checks: " + ("; ".join(case.flags) if case.flags else "no problems found") + "."
    if name == "hour_profile":
        hr = own[own.hour == case.hour]
        if len(hr) < 3:
            return "hour_profile: not enough past days yet."
        return (f"hour_profile: at {int(case.hour):02d}:00 on {len(hr)} past days, {hr.dry.mean():.0%} were SHORT; typical values then: "
                f"idx {hr.idx.median():.2f}, h {hr.h.median():.1f}, rad {hr.rad.median():.1f}, irr {hr.irr.median():.0f}, "
                f"drain {hr.drain.median():.2f}. SHORT cases at this hour: idx {hr[hr.dry == 1].idx.median():.2f}, h {hr[hr.dry == 1].h.median():.1f}; "
                f"adequate: idx {hr[hr.dry == 0].idx.median():.2f}, h {hr[hr.dry == 0].h.median():.1f}.")
    return f"unknown tool '{name}'. Use one of: query_record, similar_cases, model, path_verdicts, input_checks, hour_profile."


def decide(C, case, K, model, tag):
    convo, cost, calls, tools = first_prompt(case), 0.0, 0, []
    for step in range(MAX_TOOLS + 2):
        r = K.get(f"{tag}|{case.pid}|s{step}", model, SYS_PROMPT, convo)
        cost += r["cost"]; calls += 1
        o = PC.parse_json(r["raw"]) or {}
        fin = o.get("final") if isinstance(o.get("final"), dict) else (o if "decision" in o else None)
        if fin is not None:
            dec = str(fin.get("decision", "")).lower()
            try:
                p = min(max(float(fin.get("p_dry")), 0.0), 1.0)
            except (TypeError, ValueError):
                p = np.nan
            if dec in ("water_now", "no_water_now"):
                if not np.isfinite(p):
                    p = 0.75 if dec == "water_now" else 0.25
                return {"p": p, "dec": int(dec == "water_now"), "esc": bool(fin.get("escalate")), "tools": tools, "cost": cost, "calls": calls}
        if r.get("error"):
            break
        if "tool" in o and len(tools) < MAX_TOOLS:
            res = run_tool(o, C, case)
            tools.append(str(o.get("tool")))
            left = MAX_TOOLS - len(tools)
            nxt = (f"Step {len(tools) + 1}: call another tool ({left} left) or give the final answer." if left
                   else "No tool calls left. Give the final answer now.")
        else:
            res, nxt = "Your reply was not a valid step.", "Give the final answer now as {\"final\": {...}}."
        convo += f"\n\nYour step:\n{r['raw'][:600]}\n\nResult:\n{res}\n\n{nxt}"
    return {"p": 0.5, "dec": np.nan, "esc": True, "tools": tools, "cost": cost, "calls": calls}


def main():
    ts, out = ARGS[1], Path(ARGS[2])
    model = ARGS[3] if len(ARGS) > 3 else PRIMARY + "#1"
    tag = model.split("/")[-1].split("@")[0].split("#")[0]
    out.mkdir(parents=True, exist_ok=True)
    C = SY.build(ts)
    S = C[C.scored]
    # dev days first, so a budget stop still leaves the scored subset complete; odd days are calibrator history only
    S = pd.concat([S[S.day_no % 2 == 0], S[S.day_no % 2 == 1]])
    K = PC.Cache(out / "calls.jsonl")
    cases = list(S.itertuples())
    with ThreadPoolExecutor(24) as ex:
        res = list(ex.map(lambda c: decide(C, c, K, model, tag), cases))
    R = pd.DataFrame([{"model": tag, "pid": c.pid, "comp": c.comp, "p_policy": r["p"], "dec": r["dec"], "esc": r["esc"],
                       "n_tools": len(r["tools"]), "tools": "|".join(r["tools"]), "calls": r["calls"], "cost": r["cost"]}
                      for c, r in zip(cases, res)])
    for comp, g in R.groupby("comp"):
        g.to_csv(out / f"preds_{tag}_{comp}.csv", index=False)
        pd.DataFrame([{"model": tag, "comp": comp, "day": "", "status": "n/a", "version": 0, "calls": g.calls.sum(),
                       "cost": g.cost.sum(), "policy": ""}]).to_csv(out / f"releases_{tag}_{comp}.csv", index=False)
    print("USD this run:", round(PC.SPENT[0], 3), "| cases", len(R), "| failed", int(R.dec.isna().sum()), flush=True)
    print("tool calls per case:", R.n_tools.value_counts().sort_index().to_dict(), "| LLM calls per case", round(R.calls.mean(), 2))
    print("tool use (share of cases):", {t: round(R.tools.str.contains(t).mean(), 2) for t in
                                        ["query_record", "similar_cases", "model", "path_verdicts", "input_checks", "hour_profile"]})
    D = R.merge(C[["pid", "dry", "day_no"]], on="pid")
    D = D[D.day_no % 2 == 0]
    ok = D[D.dec.notna()]
    print(f"raw agent on dev (n={len(D)}): error {(ok.dec != ok.dry).mean():.3f}, says water {ok.dec.mean():.2f}, escalates {D.esc.mean():.2f}")
    PC.report(out)


if __name__ == "__main__":
    main()
