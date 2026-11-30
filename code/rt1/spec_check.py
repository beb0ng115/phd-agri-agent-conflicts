"""Spec checks (S3), one revision round (S4) and the pilot report.

  python spec_check.py revise  <spec_dir>                 # writes revise_cases.jsonl for S2 answers with violations
  python spec_check.py report  <spec_dir> <report.md>     # S0..S4 table

S3 = S2 answer passed through the checks: any violation or escalate=true -> deferred to a person.
S4 = like S3, but violating answers get one revision (the violations are sent back); the revised
     answer is re-checked; still violating or escalating -> deferred.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ASSESS = {"dry", "adequate", "unknown"}


def parse_obj(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return None


def check(o, fact):
    """Return list of violated check ids for one structured answer."""
    if not isinstance(o, dict):
        return ["C1_schema"]
    v = []
    pP, pW = o.get("path_P") or {}, o.get("path_W") or {}
    aP = str(pP.get("assessment", "")).lower() if isinstance(pP, dict) else ""
    aW = str(pW.get("assessment", "")).lower() if isinstance(pW, dict) else ""
    dec = str(o.get("decision", "")).lower()
    if aP not in ASSESS or aW not in ASSESS or dec not in ("water_now", "no_water_now") \
            or not isinstance(o.get("conflict"), bool) or not isinstance(o.get("escalate"), bool):
        return ["C1_schema"]
    if aW != "unknown" and aW != fact["W_rule"]:
        v.append("C2_W_rule")
    if "unknown" not in (aP, aW) and aP != aW and not o["conflict"]:
        v.append("C3_conflict_flag")
    if aP == aW == "dry" and dec != "water_now":
        v.append("C4_consistency")
    if aP == aW == "adequate" and dec != "no_water_now":
        v.append("C4_consistency")
    if fact["artefact"] and aP == "adequate" and aW == "dry" and not o.get("suspect_sensors"):
        v.append("C5_heat_artefact")
    if o["conflict"] and not o["escalate"] and "unknown" not in (aP, aW):
        v.append("C6_escalate")
    return v


def load_results(path):
    rows = []
    for l in open(path):
        r = json.loads(l)
        rows.append(r)
    return rows


def revise(d):
    D = Path(d)
    facts = {(f.pid, f.fault): f for f in pd.read_csv(D / "facts.csv", dtype={"pid": str}).itertuples()}
    cases = {(c["pid"], c["fault"], c["ctx"]): c for c in map(json.loads, open(D / "cases.jsonl"))}
    out = []
    for r in load_results(D / "results.jsonl"):
        if r["ctx"] != "S2":
            continue
        f = facts[(r["pid"], r["fault"])]
        viol = check(parse_obj(r["raw"]), f._asdict())
        if viol:
            c = cases[(r["pid"], r["fault"], "S2")]
            user = (c["user"] + "\n\nYour previous answer:\n" + r["raw"][:1500] +
                    "\n\nThe spec checker found these violations: " + ", ".join(viol) +
                    ". Correct your answer so it satisfies the SPEC. Return the full JSON again.")
            out.append({"pid": r["pid"], "fault": r["fault"], "view": "all", "ctx": f"S4rev|{r['model']}|{r['rep']}",
                        "system": c["system"], "user": user})
    with open(D / "revise_cases.jsonl", "w") as fh:
        for c in out:
            fh.write(json.dumps(c) + "\n")
    plan = sorted({(c["ctx"]) for c in out})
    json.dump([{"model": p.split("|")[1], "view": "all", "ctx": p, "reps": 1} for p in plan],
              open(D / "revise_plan.json", "w"))
    print(f"{len(out)} revisions needed")


def report(d, out_md):
    D = Path(d)
    F = pd.read_csv(D / "facts.csv", dtype={"pid": str}).set_index(["pid", "fault"])
    R = load_results(D / "results.jsonl")
    rev = {}
    if (D / "revise_results.jsonl").exists():
        for r in load_results(D / "revise_results.jsonl"):
            _, m, rep = r["ctx"].split("|")
            rev[(r["pid"], r["fault"], m, int(rep))] = r
    rows = []
    viol_count = {}
    for r in R:
        f = F.loc[(r["pid"], r["fault"])]
        o = parse_obj(r["raw"])
        base = {"model": r["model"].replace("or:", ""), "rep": r["rep"], "fault": r["fault"], "dry": int(f.dry)}
        if r["ctx"] in ("S0", "S1"):
            dec = str((o or {}).get("decision", "")).lower()
            rows.append({**base, "cond": r["ctx"], "covered": dec in ("water_now", "no_water_now"),
                         "water": int(dec == "water_now")})
            continue
        dec = str((o or {}).get("decision", "")).lower()
        rows.append({**base, "cond": "S2", "covered": dec in ("water_now", "no_water_now"), "water": int(dec == "water_now")})
        viol = check(o, {**f.to_dict(), "pid": r["pid"]})
        for v in viol:
            viol_count[v] = viol_count.get(v, 0) + 1
        esc = bool((o or {}).get("escalate")) if isinstance(o, dict) else True
        rows.append({**base, "cond": "S3", "covered": not viol and not esc, "water": int(dec == "water_now")})
        if viol:
            rr = rev.get((r["pid"], r["fault"], r["model"], r["rep"]))
            o2 = parse_obj(rr["raw"]) if rr else None
            v2 = check(o2, {**f.to_dict()}) if rr else ["missing"]
            esc2 = bool((o2 or {}).get("escalate")) if isinstance(o2, dict) else True
            dec2 = str((o2 or {}).get("decision", "")).lower()
            rows.append({**base, "cond": "S4", "covered": not v2 and not esc2, "water": int(dec2 == "water_now")})
        else:
            rows.append({**base, "cond": "S4", "covered": not esc, "water": int(dec == "water_now")})
    T = pd.DataFrame(rows)
    T["correct"] = (T.water == T.dry).astype(int)

    def summ(g):
        cov = g.covered.mean()
        c = g[g.covered]
        dry = c[c.dry == 1]
        acc = c.correct.mean() if len(c) else np.nan
        bal = np.nanmean([(dry.water == 1).mean() if len(dry) else np.nan,
                          (c[c.dry == 0].water == 0).mean() if (c.dry == 0).any() else np.nan])
        cost = {f"cost d={dd}": (1 - cov) * dd + (1 - c.correct).sum() / len(g) for dd in (0.2, 0.35)}
        return pd.Series({"n": len(g), "coverage": cov, "accuracy (covered)": acc, "balanced acc (covered)": bal,
                          "missed dry (covered)": 1 - (dry.water == 1).mean() if len(dry) else np.nan, **cost})

    out = []
    order = ["S0", "S1", "S2", "S3", "S4"]
    for (cond, fault), g in T.groupby(["cond", "fault"]):
        out.append({"condition": cond, "fault": fault, **summ(g).to_dict()})
    for (cond, model), g in T[T.fault == "clean"].groupby(["cond", "model"]):
        out.append({"condition": cond, "fault": "clean, " + model, **summ(g).to_dict()})
    S = pd.DataFrame(out)
    S["o"] = S.condition.map({k: i for i, k in enumerate(order)})
    S = S.sort_values(["fault", "o"]).drop(columns="o")
    fmt = S.copy()
    for col in fmt.columns:
        if fmt[col].dtype.kind == "f":
            fmt[col] = fmt[col].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
    s2n = sum(1 for r in R if r["ctx"] == "S2")
    txt = ["# Spec-driven checking pilot (RT1 / RQ2) — NOT complete\n",
           "24 AGC pilot cases x {clean, shared heat fault} x 3 models (Mistral Small 24B, Qwen3-235B, Gemini 2.5 Flash, "
           "OpenRouter ZDR) x 2 repetitions. S0 baseline; S1 = spec content as prose; S2 = structured spec; S3 = S2 + code "
           "checks, violations or escalate -> deferred to a person; S4 = S3 + one revision. 'cost d' = (1 - coverage)·d + "
           "errors / n, with an error costing 1 and asking a person costing d. The water-balance rule alone has balanced "
           "accuracy 0.75 on these 24 cases. Threshold learned on 10 non-pilot days.\n",
           f"Check violations in S2 answers (out of {s2n}): " + ", ".join(f"{k} {v}" for k, v in sorted(viol_count.items())) + "\n",
           fmt.to_markdown(index=False)]
    Path(out_md).write_text("\n".join(txt))
    print("\n".join(txt))


if __name__ == "__main__":
    {"revise": lambda: revise(sys.argv[2]), "report": lambda: report(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
