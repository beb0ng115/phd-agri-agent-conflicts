"""Agentic studio pilot (RT1 / RQ2): 20 predefined roles, a recruiter, and a signal-driven ladder.

Same 24 AGC pilot cases x {clean, shared_heat} as the spec pilot, one model for every role
(Mistral Small 3.2 24B via OpenRouter, ZDR). Each role answers each case once; conditions reuse
those answers, and each condition is charged only for the calls it uses.

  A  single generalist agent
  B  fixed team of 3 (probe synthesiser / water-balance analyst / generalist), majority vote
  C  all 20 roles, majority vote
  D  recruiter LLM picks how many roles and which ones; majority vote of the picked roles
  E  ladder: generalist first; if it is unsure (|p_dry - 0.5| < 0.25) or disagrees with the water-balance
     rule computed from the irrigation log, recruit 5 specialists; majority of the 6
  Rule  water-balance rule alone (dry if >= 14 h since the last shot; learned on non-pilot days)

Usage: python studio.py <trigger.csv> <weather.csv> <pilot_pids.csv> <out_dir> [run|report] [report.md]
"""
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from agc_cases import load, table  # noqa: E402
from agc_cases_v2 import CONTEXT, DEF, inject_v2  # noqa: E402
from llm_runner import call, parse  # noqa: E402
from spec_cases import W_HOURS, local_refs  # noqa: E402

MODEL = "or:mistralai/mistral-small-3.2-24b-instruct"
FAULTS = ["clean", "shared_heat"]
OUT_FMT = ('Reply with one JSON object and nothing else: {"decision": "water_now" or "no_water_now", "p_dry": '
           'probability (0-1) that the pot is short of water, "suspect_sensors": list, "evidence": up to 3 short phrases}')

ROLES = {  # name: (view, focus)
    "probe1_reader": ("probes", "Read probe 1 only, against its own reference values."),
    "probe2_reader": ("probes", "Read probe 2 only, against its own reference values."),
    "probe3_reader": ("probes", "Read probe 3 only, against its own reference values."),
    "probe_synthesiser": ("probes", "Combine the three probes; remember they are one evidence path."),
    "water_balance_analyst": ("wb", "Judge water status from hours since the last shot, irrigation minutes, drain and radiation."),
    "drainage_analyst": ("wb", "Judge from drainage: drain only appears once the substrate is saturated."),
    "weather_analyst": ("wb", "Judge from radiation and air temperature how much water the plants have used."),
    "irrigation_log_auditor": ("wb", "Check the irrigation log for gaps or odd timing before judging."),
    "sensor_health_auditor": ("probes", "Look for drift, offsets, stuck values or implausible changes in the probes."),
    "heat_artefact_detector": ("all", "Check whether probe rises follow substrate temperature rather than irrigation."),
    "agronomist": ("all", "Judge as an agronomist for actively growing dwarf tomato."),
    "drought_safety_officer": ("all", "Your priority is to avoid water stress; say water_now when in doubt."),
    "water_saving_officer": ("all", "Your priority is to avoid unnecessary watering; say no_water_now when in doubt."),
    "devils_advocate": ("all", "Argue against the most obvious reading of the data, then decide."),
    "evidence_reconciler": ("all", "Compare the probe path with the water-balance path and resolve disagreement."),
    "confidence_calibrator": ("all", "Give a well-calibrated probability; avoid overconfidence."),
    "spec_checker": ("all", "Treat probes as one path and the irrigation log as a second independent path; decide only when they agree, otherwise be cautious."),
    "trend_analyst": ("all", "Focus on the direction of change over the 3 hours."),
    "reference_comparer": ("probes", "Compare every probe value with its two reference values and state which it is closer to."),
    "generalist": ("all", "Use all the data."),
}
TEAM_B = ["probe_synthesiser", "water_balance_analyst", "generalist"]
LADDER_E = ["probe_synthesiser", "water_balance_analyst", "sensor_health_auditor", "evidence_reconciler", "devils_advocate"]
LOCK = threading.Lock()


def blocks(win, row, refs):
    wet, dry = refs
    ref = "Reference values from nearby days (median): " + "; ".join(
        f"probe{i} ~{wet[f'p{i}']} soon after a midday watering, ~{dry[f'p{i}']} just before the first shot of the morning"
        for i in (1, 2, 3)) + "."
    pr = "Substrate probes, last 3 hours (30-min means):\n" + table(
        win, ["p1", "p2", "p3", "t1", "t2", "t3"],
        ["probe1_perm_%", "probe2_perm_%", "probe3_perm_%", "probe1_temp_C", "probe2_temp_C", "probe3_temp_C"])
    wb = ("Irrigation and climate, last 3 hours (30-min means):\n" + table(
        win, ["irr_min_today", "drain_l_m2_today", "t_air", "rad_out"],
        ["irrigation_min_today", "drain_l_per_m2_today", "air_temp_C", "outside_radiation_W_m2"]) +
          f"\nHours since last irrigation shot: {row.h_since_irr:.1f}. Outside radiation so far today: {row.rad_sum_today:.2f} MJ/m2.")
    head = f"Context: {CONTEXT}\n\n{DEF}\n\nTime: {row.name:%Y-%m-%d %H:%M} local."
    return {"all": f"{head}\n\n{ref}\n\n{pr}\n\n{wb}", "probes": f"{head}\n\n{ref}\n\n{pr}", "wb": f"{head}\n\n{wb}"}


def recruiter_prompt(all_block):
    cat = "\n".join(f"- {k}: {v[1]}" for k, v in ROLES.items())
    sys_ = ("You are the recruiter of an agent studio. For the irrigation decision below, choose which specialist agents "
            "to provision (between 1 and 20) so that the team decides accurately at low cost. Reply with one JSON object "
            "and nothing else: {\"roles\": [role names from the catalogue], \"reason\": short text}.\n\nCatalogue:\n" + cat)
    return sys_, all_block + "\n\nWhich agents should work on this decision? JSON only."


def run(trigger_csv, weather_csv, pids_csv, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    d = load(trigger_csv, weather_csv).loc["2024-09-24":"2024-10-30"]
    pids = set(pd.read_csv(pids_csv, dtype=str).iloc[:, 0])
    pts = d[(d.index.minute == 0) & d.index.hour.isin(range(7, 18))]
    pts = pts[pts.index.strftime("%Y%m%d%H").isin(pids)]
    res_path = out / "results.jsonl"
    done = set()
    if res_path.exists():
        done = {json.loads(l)["key"] for l in open(res_path)}
    jobs, facts = [], []
    for t, row in pts.iterrows():
        pid = t.strftime("%Y%m%d%H")
        refs = local_refs(d, t.date())
        win0 = d.loc[t - pd.Timedelta("3h"): t - pd.Timedelta("5min")]
        for fault in FAULTS:
            b = blocks(inject_v2(win0, fault), row, refs)
            facts.append({"pid": pid, "fault": fault, "dry": int(row.deficit_g >= 25.0),
                          "W_rule": int(row.h_since_irr >= W_HOURS)})
            for role, (view, focus) in ROLES.items():
                key = f"{pid}|{fault}|{role}"
                if key not in done:
                    sys_ = f"You are the '{role}' agent in an irrigation advisory studio. {focus} Use only the data given. {OUT_FMT}"
                    jobs.append((key, sys_, b[view] + "\n\nIs the pot short of water (water_now) or adequately supplied (no_water_now)? JSON only."))
            key = f"{pid}|{fault}|RECRUITER"
            if key not in done:
                s_, u_ = recruiter_prompt(b["all"])
                jobs.append((key, s_, u_))
    pd.DataFrame(facts).to_csv(out / "facts.csv", index=False)
    print("jobs:", len(jobs), flush=True)
    fh = open(res_path, "a")

    def work(job):
        key, s_, u_ = job
        j = call(MODEL + "#1", s_, u_)
        rec = {"key": key, "cost": j.get("total_cost_usd", 0.0), "tokens": j.get("tokens"),
               "raw": (j.get("result") or "")[:2000], "error": j.get("error")}
        with LOCK:
            fh.write(json.dumps(rec) + "\n"); fh.flush()

    with ThreadPoolExecutor(24) as ex:
        list(ex.map(work, jobs))
    print("done", flush=True)


def report(out_dir, md):
    out = Path(out_dir)
    F = pd.read_csv(out / "facts.csv", dtype={"pid": str})
    R = {}
    for l in open(out / "results.jsonl"):
        r = json.loads(l); R[r["key"]] = r
    rows, recruited = [], []
    for f in F.itertuples():
        def ans(role):
            r = R.get(f"{f.pid}|{f.fault}|{role}")
            p = parse(r["raw"]) if r else None
            ok = p is not None and p["decision"] in ("water_now", "no_water_now")
            return (int(p["decision"] == "water_now") if ok else None, p["p_dry"] if ok else None, r["cost"] if r else 0.0)

        def vote(roles):
            a = [ans(x) for x in roles]
            w = [x[0] for x in a if x[0] is not None]
            pdry = [x[1] for x in a if x[1] is not None]
            cost = sum(x[2] for x in a)
            if not w:
                return None, cost
            m = np.mean(w)
            dec = int(m > 0.5) if m != 0.5 else int(np.mean(pdry) >= 0.5)
            return dec, cost
        out_rows = {}
        out_rows["A single"] = vote(["generalist"])
        out_rows["B fixed 3"] = vote(TEAM_B)
        out_rows["C all 20"] = vote(list(ROLES))
        rr = R.get(f"{f.pid}|{f.fault}|RECRUITER")
        rec = []
        try:
            import re
            rec = [x for x in json.loads(re.search(r"\{.*\}", rr["raw"], re.S).group(0)).get("roles", []) if x in ROLES]
        except Exception:  # noqa: BLE001
            rec = []
        rec = rec or ["generalist"]
        dD, cD = vote(rec)
        out_rows["D recruiter"] = (dD, cD + (rr["cost"] if rr else 0.0))
        recruited.append({"pid": f.pid, "fault": f.fault, "n": len(rec), "roles": rec})
        g = ans("generalist")
        unsure = g[1] is None or abs(g[1] - 0.5) < 0.25 or g[0] != f.W_rule
        if unsure:
            dE, cE = vote(["generalist"] + LADDER_E)
        else:
            dE, cE = g[0], g[2]
        out_rows["E ladder"] = (dE, cE)
        out_rows["Rule (water balance)"] = (f.W_rule, 0.0)
        for k, (dec, cost) in out_rows.items():
            rows.append({"cond": k, "fault": f.fault, "dry": f.dry, "dec": dec, "cost": cost,
                         "escalated": unsure if k == "E ladder" else np.nan})
    T = pd.DataFrame(rows)
    T["correct"] = (T.dec == T.dry).astype(float)

    def bal(g):
        return np.mean([(g[g.dry == 1].dec == 1).mean(), (g[g.dry == 0].dec == 0).mean()])
    S = T.groupby(["cond", "fault"]).apply(lambda g: pd.Series({
        "n": len(g), "balanced acc": bal(g), "missed dry": 1 - (g[g.dry == 1].dec == 1).mean(),
        "USD per decision": g.cost.mean(), "calls per decision": np.nan})).reset_index()
    RC = pd.DataFrame(recruited)
    RC = RC.merge(T[T.cond == "A single"][["fault", "correct"]].reset_index(drop=True), left_index=True, right_index=True)
    calls = {"A single": 1, "B fixed 3": 3, "C all 20": 20, "Rule (water balance)": 0}
    S["calls per decision"] = S.cond.map(calls)
    S.loc[S.cond == "D recruiter", "calls per decision"] = S[S.cond == "D recruiter"].fault.map(RC.groupby("fault_x").n.mean() + 1)
    E = T[T.cond == "E ladder"]
    S.loc[S.cond == "E ladder", "calls per decision"] = S[S.cond == "E ladder"].fault.map(1 + 5 * E.groupby("fault").escalated.mean())
    fmt = S.copy()
    for col in ["balanced acc", "missed dry", "calls per decision"]:
        fmt[col] = fmt[col].map(lambda x: f"{x:.2f}")
    fmt["USD per decision"] = fmt["USD per decision"].map(lambda x: f"{x:.5f}")
    top = pd.Series([r for rs in RC.roles for r in rs]).value_counts().head(8)
    # does the recruiter hire more on cases the single agent gets wrong?
    n_wrong, n_right = RC[RC.correct == 0].n.mean(), RC[RC.correct == 1].n.mean()
    txt = ["# Agentic studio pilot (RT1 / RQ2) — NOT complete\n",
           "24 AGC pilot cases x {clean, shared heat fault}; every role is Mistral Small 3.2 24B (OpenRouter, ZDR), one answer "
           "per role per case; conditions reuse those answers and are charged only for the calls they use. Rule = water-balance "
           "rule learned on non-pilot days. Majority vote; ties broken by mean p_dry.\n",
           fmt.to_markdown(index=False), "",
           f"Recruiter: mean team size {RC.n.mean():.1f} (min {RC.n.min()}, max {RC.n.max()}). "
           f"Team size when the single agent was wrong: {n_wrong:.1f}; when right: {n_right:.1f}.",
           "Most recruited roles: " + ", ".join(f"{k} ({v})" for k, v in top.items()),
           f"Ladder E escalated on {E.escalated.mean():.0%} of cases."]
    Path(md).write_text("\n".join(txt))
    print("\n".join(txt))


if __name__ == "__main__":
    a = sys.argv
    if a[5] == "run":
        run(a[1], a[2], a[3], a[4])
    else:
        report(a[4], a[6])
