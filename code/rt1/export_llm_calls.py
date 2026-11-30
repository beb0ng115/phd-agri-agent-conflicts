"""Export every LLM call of RT1 as one row, with its experiment, model, cost, full reply, parsed decision, the full
prompt where it was stored, and the case data of the decision hour.

Outputs (results/rt1/llm_calls/):
  rt1-llm-calls.xlsx    sheets "Read me", "Columns", "Calls" (one row per call; Excel cell limit 32,767 characters)
  rt1-llm-calls.csv.gz  the same table, untruncated
Sources: data/agc2024/**/calls*.jsonl and results.jsonl (one line per call) and, where present, the matching
<file>.prompts.jsonl (full system and user prompt; stored for calls made from the evening of 27 Nov 2026 on).
Case data: data/agc2024/rt1_opt/calibration_iter6.csv (Trigger and Agrifusion decision hours, original probe index).
Usage: python export_llm_calls.py [--agc-only] [--out DIR]   (--agc-only leaves out the TTU round-1 rows, for the public copy)
"""
import collections
import csv
import gzip
import json
import re
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill

sys.path.insert(0, str(Path(__file__).parent))
import build_experiment_workbook as VI  # noqa: E402
from build_experiment_workbook_en import CFG, OWNER  # noqa: E402

DATA = VI.DATA
AGC_ONLY = "--agc-only" in sys.argv
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else VI.ROOT / "results" / "rt1" / "llm_calls"
PARTS = {"primary", "ladder0", "ladder1", "revise", "validator", "review", "reviewer", "plan", "retro"}
CASE = pd.read_csv(DATA / "rt1_opt" / "calibration_iter6.csv")
CASE = CASE.set_index("pid")[["comp", "t", "hour", "idx", "h", "rad", "drain", "irr", "dprobe", "deficit", "tau", "dry", "day_no"]]
CASE = CASE[~CASE.index.duplicated()]
COLS = [
    ("call_no", "Running number of the call in this table"),
    ("dataset", "AGC 2024 (public greenhouse data) or TTU round 1 (Tan Tao University melon net-house pilot)"),
    ("experiment", "Experiment of the run log the call belongs to (same IDs as rt1-experiments-en.xlsx)"),
    ("log_file", "Log file under data/"),
    ("line_in_file", "Line number in that log file (1-based)"),
    ("key", "Key written by the runner: usually case | configuration | part of the system"),
    ("configuration", "Named configuration (see code/rt1/system.py and the experiment scripts)"),
    ("part", "Which call inside one decision: primary, ladder0/ladder1 (second and third model), revise (after the validator)"),
    ("case_id", "Decision hour: compartment-YYYYMMDDHH (bare YYYYMMDDHH in the first pilots)"),
    ("model", "Model as logged; empty when the log did not record it (the script of the experiment fixes it)"),
    ("time_utc_or_local", "Time of the call when logged"),
    ("cost_usd", "Cost reported by the provider"),
    ("error", "Error text when the call failed"),
    ("decision", "Decision parsed from the reply: water_now / no_water_now / wait (empty if the reply is not a decision)"),
    ("p_dry", "Probability of being short of water stated by the model in the reply"),
    ("escalate", "Whether the model asked to escalate, when the reply has that field"),
    ("reply", "Full raw reply of the model"),
    ("prompt_stored", "yes = full prompt below; no = calls made before 27 Nov 2026 evening, prompt rebuilt by the code at the logged commit"),
    ("system_prompt", "Full system prompt (when stored)"),
    ("user_prompt", "Full user prompt with the evidence package (when stored)"),
    ("compartment", "AGC 2024 compartment of the case"),
    ("case_time", "Local time of the decision hour"),
    ("hour", "Hour of day"),
    ("probe_index", "Probe wetness index (original construction; later runs use the past-only index)"),
    ("hours_since_shot", "Hours since the last counted irrigation shot"),
    ("radiation_today_MJ_m2", "Outside radiation summed since midnight"),
    ("drain_l_m2_today", "Drainage since midnight"),
    ("irrigation_min_today", "Counted irrigation minutes since the counter reset"),
    ("probe_change_3h", "Change of the mean probe reading over the last 3 hours"),
    ("scale_deficit_g", "Scale weight below its 24-hour maximum, measured afterwards"),
    ("threshold_g", "Threshold of the label"),
    ("label_short", "1 = short of water (deficit >= threshold), 0 = not; the reference the call was scored against"),
    ("day_no", "Day number of the compartment; even = development days, odd = validation days"),
    ("split", "development / validation"),
]


def parse_reply(raw):
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return "", "", ""
    try:
        o = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return "", "", ""
    if not isinstance(o, dict):
        return "", "", ""
    d = str(o.get("decision", "") or "")
    p = o.get("p_dry", "")
    e = o.get("escalate", "")
    return d, p if isinstance(p, (int, float)) else "", e if isinstance(e, bool) else ""


TTU = [VI.ROOT / "data" / "round1" / "rt1_llm" / "results.jsonl", VI.ROOT / "data" / "round1" / "rt1_llm_v2" / "results.jsonl"]


def rows():
    n = 0
    for f in sorted(DATA.rglob("*.jsonl")) + ([] if AGC_ONLY else TTU):
        ttu = f in TTU
        rel = str(f.relative_to(VI.ROOT / "data")) if ttu else str(f.relative_to(DATA))
        if "prompts" in rel or rel.startswith("raw/") or rel.endswith("cases.jsonl"):
            continue
        prompts = collections.defaultdict(collections.deque)
        pf = Path(str(f) + ".prompts.jsonl")
        if pf.exists():
            for line in open(pf):
                try:
                    q = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                prompts[q.get("key")].append(q)
        per_case_keys = any(s in rel for s in ("agentic", "fault_injection", "metamorphic"))
        for ln, line in enumerate(open(f), 1):
            try:
                r = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            n += 1
            key = str(r.get("key", ""))
            k = key.split("|")
            cfg_vi = "(theo từng ca)" if per_case_keys else (k[1] if len(k) >= 3 else (k[0] if len(k) > 1 else "(không có khoá)"))
            exp = ("TTU round 1 pilot (" + f.parent.name + ")") if ttu else VI.owner(rel, cfg_vi)
            m = re.search(r"(trigger|agrifusion)-(\d{10})", key)
            case = m.group(0) if m else (str(r.get("pid")) if r.get("pid") else (k[0] if re.fullmatch(r"\d{10}", k[0]) else ""))
            part = k[-1] if k[-1] in PARTS else ""
            q = prompts[key].popleft() if prompts.get(key) else None
            raw = str(r.get("raw") or "")
            dec, p, esc = parse_reply(raw)
            c = CASE.loc[case] if case in CASE.index else None
            err = r.get("error")
            yield {
                "call_no": n, "dataset": "TTU round 1" if ttu else "AGC 2024", "experiment": OWNER.get(exp, exp), "log_file": ("" if ttu else "agc2024/") + rel, "line_in_file": ln, "key": key, "configuration": CFG.get(cfg_vi, cfg_vi), "part": part,
                "case_id": case, "model": str(r.get("model_id") or r.get("model") or (q or {}).get("model") or "").replace("or:", ""),
                "time_utc_or_local": r.get("ts") or (q or {}).get("ts") or "", "cost_usd": float(r.get("cost") or 0),
                "error": "" if err in (None, False, "None", "False") else str(err), "decision": dec, "p_dry": p, "escalate": esc, "reply": raw,
                "prompt_stored": "yes" if q else "no", "system_prompt": (q or {}).get("system", ""), "user_prompt": (q or {}).get("user", ""),
                "compartment": c.comp if c is not None else "", "case_time": str(c.t) if c is not None else "", "hour": c.hour if c is not None else "",
                "probe_index": round(float(c.idx), 3) if c is not None else "", "hours_since_shot": round(float(c.h), 2) if c is not None else "",
                "radiation_today_MJ_m2": round(float(c.rad), 3) if c is not None else "", "drain_l_m2_today": round(float(c.drain), 3) if c is not None else "",
                "irrigation_min_today": round(float(c.irr), 2) if c is not None else "", "probe_change_3h": round(float(c.dprobe), 3) if c is not None else "",
                "scale_deficit_g": round(float(c.deficit), 1) if c is not None else "", "threshold_g": round(float(c.tau), 1) if c is not None else "",
                "label_short": int(c.dry) if c is not None else "", "day_no": int(c.day_no) if c is not None else "",
                "split": ("development" if int(c.day_no) % 2 == 0 else "validation") if c is not None else ""}


def clean(v, cap=32000):
    if isinstance(v, str):
        v = ILLEGAL_CHARACTERS_RE.sub("", v)
        return v if len(v) <= cap else v[:cap] + " …[truncated; full text in the .csv.gz]"
    return v


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = [c for c, _ in COLS]
    wb = Workbook(write_only=True)
    rd = wb.create_sheet("Read me")
    for t in ["RT1 – every LLM call, one row per call (AGC 2024 experiments and the TTU round-1 pilot, 25–30 Nov 2026)",
              ("Built by code/rt1/export_llm_calls.py --agc-only from the raw call logs under data/agc2024/. This public copy leaves out the 2,030 calls of the TTU round-1 pilot (private field data). Experiment IDs match results/rt1/rt1-experiments-en.xlsx." if AGC_ONLY else "Built by code/rt1/export_llm_calls.py from the raw call logs under data/agc2024/ and data/round1/. Experiment IDs match results/rt1/rt1-experiments-en.xlsx; TTU rows are the round-1 pilot on the Tan Tao University net-house data (no case data joined)."),
              "Full prompts were stored only for calls made from the evening of 27 Nov 2026 on (column prompt_stored). Earlier prompts are rebuilt by the code at the logged commit; named configurations never change behaviour.",
              "Case data come from the decision-hour table (calibration_iter6.csv); the probe index there is the original construction. Cases of the first pilots (bare YYYYMMDDHH) and of agentic runs may have no case data.",
              "label_short is the reference the calls were scored against: the scale deficit below its 24-hour maximum, threshold 25 g on Trigger. It is our label, not the challenge's ground truth.",
              "Cells are capped at 32,000 characters (Excel limit); the .csv.gz next to this file has every field untruncated.",
              "No personal data: the prompts describe greenhouse measurements only."]:
        rd.append([t])
    cs = wb.create_sheet("Columns")
    cs.append(["Column", "Meaning"])
    for c, m in COLS:
        cs.append([c, m])
    ws = wb.create_sheet("Calls")
    ws.freeze_panes = "C2"
    ws.append(names)
    cnt = collections.Counter()
    with gzip.open(OUT / "rt1-llm-calls.csv.gz", "wt", newline="", encoding="utf-8") as g:
        w = csv.DictWriter(g, fieldnames=names)
        w.writeheader()
        for r in rows():
            w.writerow(r)
            ws.append([clean(r[c]) for c in names])
            cnt["calls"] += 1
            cnt["with prompt"] += r["prompt_stored"] == "yes"
            cnt["with case data"] += r["compartment"] != ""
            cnt["with decision"] += r["decision"] != ""
            cnt["usd"] += r["cost_usd"]
    wb.save(OUT / "rt1-llm-calls.xlsx")
    print(dict(cnt))


if __name__ == "__main__":
    main()
