"""Full-quality advisory pipeline + ablation (RT1 / RQ2), AGC 2024 pilot cases.

Components of the FULL pipeline (each can be switched off for the ablation):
  validator  code checks on the input: stuck probe, probe far from its peers, irrigation log that contradicts
             drain and probes (wetting without a logged shot)
  tools      code computes the verdict of each evidence path: P (probes vs local reference values,
             dry if wetness index < 0.45) and W (dry if >= 14 h since the last logged shot);
             both thresholds learned on the 10 non-pilot days
  spec       structured spec prompt and structured JSON (one assessment per path, conflict, escalate)
  outcheck   spec checks on the answer; one revision if violated
  ladder     if paths disagree, the validator flags something or the agent is unsure: two more agents, majority
  xprov      ladder agents come from other providers (Qwen3-235B, Gemini 2.5 Flash) instead of Mistral reruns
Primary agent: Mistral Small 3.2 24B (OpenRouter, ZDR). Final outcome per case: a decision, or 'deferred'
(sent to a person) when conflict remains or checks still fail.

Faults (agents' view only; scale label unchanged): clean, shared_heat (probes), log_gap (the irrigation
shots in the 3 h window are missing from the log, so 'hours since last shot' is wrong).

Usage: python pipeline.py <trigger.csv> <weather.csv> <pilot_pids.csv> <spec.yaml> <out_dir> run|report [report.md]
"""
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from agc_cases import load, table  # noqa: E402
from agc_cases_v2 import CONTEXT, DEF, inject_v2  # noqa: E402
from llm_runner import call  # noqa: E402
from spec_cases import W_HOURS, local_refs  # noqa: E402

P_THRESH = 0.45
PRIMARY = "or:mistralai/mistral-small-3.2-24b-instruct"
XPROV = ["or:qwen/qwen3-235b-a22b-2507", "or:google/gemini-2.5-flash"]
FAULTS = ["clean", "shared_heat", "log_gap"]
COMPONENTS = ["validator", "tools", "spec", "outcheck", "ladder", "xprov"]
CONFIGS = {"FULL": {c: True for c in COMPONENTS}}
for c in COMPONENTS:
    CONFIGS[f"FULL - {c}"] = {k: (k != c) for k in COMPONENTS}
CONFIGS["FULL - ladder"]["xprov"] = False
CONFIGS["BARE (single agent, no harness)"] = {c: False for c in COMPONENTS}
REPS = [1, 2]
LOCK = threading.Lock()


def corrupt_log(d, win, row):
    """Remove irrigation shots inside the window from the log; hours since last shot then counts from the
    last shot BEFORE the window (as a log with missing entries would report)."""
    w = win.copy()
    shot = w.dflow > 0
    if not shot.any():
        return w, row.h_since_irr, False
    w["irr_min_today"] = w.irr_min_today.iloc[0]
    prev = d.loc[:w.index[0] - pd.Timedelta("5min")]
    prev_shots = prev.index[prev.dflow > 0]
    h = (row.name - prev_shots[-1]).total_seconds() / 3600 if len(prev_shots) else 24.0
    return w, h, True


def probe_index(win, refs):
    wet, dry = refs
    last = win.iloc[-1]
    return float(np.nanmean([(last[p] - dry[p]) / max(wet[p] - dry[p], 1e-6) for p in ["p1", "p2", "p3"]]))


def validate(win):
    flags = []
    pr = win[["p1", "p2", "p3"]]
    for p in pr:
        if pr[p].diff().abs().sum() < 1e-6:
            flags.append(f"{p}_stuck")
    med = pr.iloc[-1].median()
    for p in pr:
        if abs(pr[p].iloc[-1] - med) > 2.5:
            flags.append(f"{p}_far_from_peers")
    wetting = (pr.mean(axis=1).iloc[-1] - pr.mean(axis=1).min()) > 0.4
    drain_up = (win.drain_l_m2_today.iloc[-1] - win.drain_l_m2_today.iloc[0]) > 0.01
    no_shot = (win.irr_min_today.max() - win.irr_min_today.min()) < 0.01
    if no_shot and (wetting or drain_up):
        flags.append("irrigation_log_inconsistent: probes wet up or drain rises but no shot is logged")
    return flags


def prompt(cfg, win, row, refs, h_since, flags, pv, wv, spec_text):
    wet, dry = refs
    ref = "Reference values from nearby days (median): " + "; ".join(
        f"probe{i} ~{wet[f'p{i}']} soon after a midday watering, ~{dry[f'p{i}']} just before the first shot of the morning"
        for i in (1, 2, 3)) + "."
    data = "\n\n".join([
        f"Time: {row.name:%Y-%m-%d %H:%M} local.", ref,
        "Substrate probes, last 3 hours (30-min means):\n" + table(
            win, ["p1", "p2", "p3", "t1", "t2", "t3"],
            ["probe1_perm_%", "probe2_perm_%", "probe3_perm_%", "probe1_temp_C", "probe2_temp_C", "probe3_temp_C"]),
        "Irrigation and climate, last 3 hours (30-min means):\n" + table(
            win, ["irr_min_today", "drain_l_m2_today", "t_air", "rad_out"],
            ["irrigation_min_today", "drain_l_per_m2_today", "air_temp_C", "outside_radiation_W_m2"]),
        f"Hours since last irrigation shot (from the log): {h_since:.1f}. Outside radiation so far today: {row.rad_sum_today:.2f} MJ/m2."])
    extra = []
    if cfg["tools"]:
        extra.append(f"Tool results (computed by code): probe path P says {pv.upper()} (wetness index vs references); "
                     f"water-balance path W says {wv.upper()} (hours since last logged shot).")
    if cfg["validator"]:
        extra.append("Input checks: " + ("; ".join(flags) if flags else "no problems found") + ".")
    extra = "\n\n".join(extra)
    if cfg["spec"]:
        sys_ = ("You assess the water status of greenhouse pots by following the SPEC below exactly. Use only the data "
                "given. Reply with one JSON object and nothing else, with exactly the fields in spec.output.fields.\n\nSPEC:\n" + spec_text)
        user = f"Context: {CONTEXT}\n\n{data}\n\n{extra}\n\nApply the SPEC and return the JSON with all spec.output.fields."
    else:
        sys_ = ("You assess the water status of greenhouse pots from sensor data. Use only the data given. Reply with one "
                "JSON object and nothing else: {\"decision\": \"water_now\" or \"no_water_now\", \"p_dry\": probability (0-1) "
                "that the pot is short of water, \"conflict\": true if the evidence disagrees, \"suspect_sensors\": list, "
                "\"evidence\": up to 3 short phrases}")
        user = f"Context: {CONTEXT}\n\n{DEF}\n\n{data}\n\n{extra}\n\nIs the pot short of water (water_now) or adequately supplied (no_water_now)? JSON only."
    return sys_, user


def parse_obj(t):
    m = re.search(r"\{.*\}", t or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except Exception:  # noqa: BLE001
        return None


def spec_violations(o, wv_effective):
    if not isinstance(o, dict):
        return ["schema"]
    pP, pW = o.get("path_P") or {}, o.get("path_W") or {}
    aP = str(pP.get("assessment", "")).lower() if isinstance(pP, dict) else ""
    aW = str(pW.get("assessment", "")).lower() if isinstance(pW, dict) else ""
    dec = str(o.get("decision", "")).lower()
    if aP not in ("dry", "adequate", "unknown") or aW not in ("dry", "adequate", "unknown") or dec not in ("water_now", "no_water_now"):
        return ["schema"]
    v = []
    if "unknown" not in (aP, aW) and aP != aW and not o.get("conflict"):
        v.append("conflict_flag")
    if aP == aW == "dry" and dec != "water_now":
        v.append("consistency")
    if aP == aW == "adequate" and dec != "no_water_now":
        v.append("consistency")
    return v


class Caller:
    def __init__(self, path):
        self.path = Path(path)
        self.cache = {}
        if self.path.exists():
            for l in open(self.path):
                r = json.loads(l); self.cache[r["key"]] = r
        self.fh = open(self.path, "a")

    def get(self, key, model, sys_, user):
        if key in self.cache:
            return self.cache[key]
        j = call(model, sys_, user)
        import datetime
        r = {"key": key, "raw": (j.get("result") or "")[:2500], "cost": j.get("total_cost_usd", 0.0) or 0.0,
             "error": j.get("error"), "model": model, "ts": datetime.datetime.now().isoformat(timespec="seconds")}
        with LOCK:
            self.cache[key] = r
            self.fh.write(json.dumps(r) + "\n"); self.fh.flush()
            # full prompt of every new call, for traceability (side file next to the call log)
            with open(str(self.path) + ".prompts.jsonl", "a") as pf:
                pf.write(json.dumps({"key": key, "model": model, "ts": r["ts"], "system": sys_, "user": user}) + "\n")
        return r


def decide_one(cfg, case, rep, C, spec_text):
    win, row, refs, h_since, flags, pv, wv = case["win"], case["row"], case["refs"], case["h"], case["flags"], case["pv"], case["wv"]
    sys_, user = prompt(cfg, win, row, refs, h_since, flags, pv, wv, spec_text)
    tag = "|".join(f"{k}={int(v)}" for k, v in cfg.items())
    base = f"{case['pid']}|{case['fault']}|{tag}|rep{rep}"
    r = C.get(base + "|primary", f"{PRIMARY}#{rep}", sys_, user)
    cost, calls = r["cost"], 1
    o = parse_obj(r["raw"])
    if cfg["spec"] and cfg["outcheck"]:
        v = spec_violations(o, wv)
        if v:
            r2 = C.get(base + "|revise", f"{PRIMARY}#{rep}", sys_,
                       user + "\n\nYour previous answer:\n" + r["raw"][:1500] + "\n\nThe checker found: " + ", ".join(v) +
                       ". Return a corrected JSON that satisfies the SPEC.")
            cost += r2["cost"]; calls += 1
            o2 = parse_obj(r2["raw"])
            if not spec_violations(o2, wv):
                o = o2
            else:
                return {"outcome": "deferred", "cost": cost, "calls": calls}
    dec = str((o or {}).get("decision", "")).lower()
    if dec not in ("water_now", "no_water_now"):
        return {"outcome": "deferred", "cost": cost, "calls": calls}
    try:
        pdry = float(o.get("p_dry", 0.5))
    except Exception:  # noqa: BLE001
        pdry = 0.5
    conflict = bool(o.get("conflict")) or (cfg["tools"] and pv != wv)
    unsure = abs(pdry - 0.5) < 0.25
    flagged = cfg["validator"] and bool(flags)
    trigger = conflict or unsure or flagged
    votes = [int(dec == "water_now")]
    if trigger and cfg["ladder"]:
        members = XPROV if cfg["xprov"] else [f"{PRIMARY}#{rep + 10}", f"{PRIMARY}#{rep + 20}"]
        for i, m in enumerate(members):
            rm = C.get(base + f"|ladder{i}", m if cfg["xprov"] else m, sys_, user)
            cost += rm["cost"]; calls += 1
            om = parse_obj(rm["raw"])
            dm = str((om or {}).get("decision", "")).lower()
            if dm in ("water_now", "no_water_now"):
                votes.append(int(dm == "water_now"))
        if len(votes) == 3 and len(set(votes)) > 1 and conflict:
            return {"outcome": "deferred", "cost": cost, "calls": calls}
        return {"outcome": int(np.mean(votes) > 0.5), "cost": cost, "calls": calls}
    if trigger and cfg["spec"] and bool((o or {}).get("escalate")):
        return {"outcome": "deferred", "cost": cost, "calls": calls}
    return {"outcome": votes[0], "cost": cost, "calls": calls}


def build_cases(trigger_csv, weather_csv, pids_csv):
    d = load(trigger_csv, weather_csv).loc["2024-09-24":"2024-10-30"]
    pids = set(pd.read_csv(pids_csv, dtype=str).iloc[:, 0])
    pts = d[(d.index.minute == 0) & d.index.hour.isin(range(7, 18))]
    pts = pts[pts.index.strftime("%Y%m%d%H").isin(pids)]
    cases = []
    for t, row in pts.iterrows():
        refs = local_refs(d, t.date())
        win0 = d.loc[t - pd.Timedelta("3h"): t - pd.Timedelta("5min")]
        for fault in FAULTS:
            if fault == "log_gap":
                win, h, changed = corrupt_log(d, win0, row)
            else:
                win, h, changed = inject_v2(win0, fault), row.h_since_irr, True
            pv = "dry" if probe_index(win, refs) < P_THRESH else "adequate"
            wv = "dry" if h >= W_HOURS else "adequate"
            cases.append({"pid": t.strftime("%Y%m%d%H"), "fault": fault, "row": row, "win": win, "refs": refs,
                          "h": h, "flags": validate(win), "pv": pv, "wv": wv, "dry": int(row.deficit_g >= 25.0),
                          "log_changed": changed})
    return cases


def main():
    a = sys.argv
    trig, wea, pids, spec_yaml, out = a[1], a[2], a[3], a[4], Path(a[5])
    out.mkdir(parents=True, exist_ok=True)
    spec_text = Path(spec_yaml).read_text()
    cases = build_cases(trig, wea, pids)
    C = Caller(out / "calls.jsonl")
    if a[6] == "run":
        jobs = [(n, cfg, c, rep) for n, cfg in CONFIGS.items() for c in cases for rep in REPS]
        res = []
        with ThreadPoolExecutor(24) as ex:
            for (n, cfg, c, rep), r in zip(jobs, ex.map(lambda j: decide_one(j[1], j[2], j[3], C, spec_text), jobs)):
                res.append({"config": n, "pid": c["pid"], "fault": c["fault"], "rep": rep, "dry": c["dry"], **r})
        pd.DataFrame(res).to_csv(out / "outcomes.csv", index=False)
        print("calls cached:", len(C.cache), "USD:", round(sum(r["cost"] for r in C.cache.values()), 3))
        return
    R = pd.read_csv(out / "outcomes.csv", dtype={"pid": str})
    rule = []
    for c in cases:
        for name, v in [("RULE: water balance only", c["wv"]), ("RULE: probes only", c["pv"])]:
            rule.append({"config": name, "pid": c["pid"], "fault": c["fault"], "rep": 1, "dry": c["dry"],
                         "outcome": int(v == "dry"), "cost": 0.0, "calls": 0})
        both = "dry" if (c["pv"] == c["wv"] == "dry") else ("adequate" if c["pv"] == c["wv"] else None)
        rule.append({"config": "RULE: both paths, defer if they disagree", "pid": c["pid"], "fault": c["fault"], "rep": 1,
                     "dry": c["dry"], "outcome": "deferred" if both is None else int(both == "dry"), "cost": 0.0, "calls": 0})
    R = pd.concat([R, pd.DataFrame(rule)])
    R["deferred"] = R.outcome.astype(str) == "deferred"
    R["dec"] = pd.to_numeric(R.outcome, errors="coerce")

    def summ(g):
        cov = 1 - g.deferred.mean()
        c = g[~g.deferred]
        bal = np.nanmean([(c[c.dry == 1].dec == 1).mean() if (c.dry == 1).any() else np.nan,
                          (c[c.dry == 0].dec == 0).mean() if (c.dry == 0).any() else np.nan])
        err = (c.dec != c.dry).sum() / len(g)
        return pd.Series({"coverage": cov, "bal. acc (decided)": bal,
                          "missed dry (decided)": 1 - (c[c.dry == 1].dec == 1).mean() if (c.dry == 1).any() else np.nan,
                          "cost d=0.2": (1 - cov) * 0.2 + err, "cost d=0.35": (1 - cov) * 0.35 + err,
                          "LLM calls": g.calls.mean(), "USD/decision": g.cost.mean()})
    S = R.groupby(["config", "fault"]).apply(summ).reset_index()
    P = S.pivot_table(index="config", columns="fault", values="cost d=0.2")
    P["mean cost d=0.2"] = P.mean(axis=1)
    order = P.sort_values("mean cost d=0.2").index.tolist()
    full = P.loc["FULL", "mean cost d=0.2"]
    abl = P.copy()
    abl["change vs FULL"] = abl["mean cost d=0.2"] - full
    fmt = lambda df: df.apply(lambda col: col.map(lambda x: f"{x:.3f}" if isinstance(x, float) else x))  # noqa: E731
    txt = ["# Full pipeline and ablation (RT1 / RQ2) — pilot, NOT complete\n",
           "24 AGC pilot cases x faults {clean, shared heat on probes, log gap: shots missing from the irrigation log} x 2 "
           "repetitions. Primary agent Mistral Small 3.2 24B; ladder adds Qwen3-235B + Gemini 2.5 Flash (or Mistral reruns "
           "without xprov). All via OpenRouter (ZDR). 'Deferred' = sent to a person. Expected cost per decision = "
           "(1 - coverage) x d + errors / n, error = 1, asking a person = d. Lower is better. Thresholds learned on 10 "
           "non-pilot days.\n",
           "## Ablation summary (expected cost at d = 0.2; lower is better)\n",
           fmt(abl.loc[order].reset_index()).to_markdown(index=False),
           "\nPositive 'change vs FULL' means removing that component made things worse, i.e. the component adds value.\n",
           "## Detail by fault\n", fmt(S.set_index(["config", "fault"]).loc[[o for o in order]].reset_index()).to_markdown(index=False),
           f"\nTotal LLM calls cached: {len(C.cache)}; USD {sum(r['cost'] for r in C.cache.values()):.3f}."]
    Path(a[7]).write_text("\n".join(txt))
    print("\n".join(txt))


if __name__ == "__main__":
    main()
