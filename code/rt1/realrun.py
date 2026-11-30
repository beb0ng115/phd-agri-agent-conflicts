"""Real cases, no injected faults: does the agent pipeline beat the rules on every AGC hour with a scale?

Compartments with a scale: Trigger (pot mass in g, label: deficit >= 25 g) and Agrifusion (mass logged in kg,
probably a gutter; label: deficit above its own 64th percentile so that the share of 'short of water' matches
Trigger). Days right after plant spacing are excluded. All rule and tool thresholds are learned
LEAVE-ONE-DAY-OUT within each compartment, so no rule sees the day it is scored on.

Conditions: FULL harness, FULL minus tools, BARE agent (from pipeline.py), and three rules.
Scoring: expected cost (error = 1, asking a person = d), coverage, balanced accuracy on decided cases,
missed-dry rate; also with a band around the label threshold removed (|deficit - threshold| < 20% of threshold).

Usage: python realrun.py <timeseries_dir> <spec.yaml> <out_dir> run|report [report.md]
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.argv_saved = list(sys.argv)
from agc_cases import load  # noqa: E402
from pipeline import CONFIGS, Caller, decide_one, probe_index, validate  # noqa: E402
from spec_cases import local_refs  # noqa: E402

COMPS = {"trigger": {"start": "2024-09-26", "end": "2024-11-20", "tau": 25.0},
         "agrifusion": {"start": "2024-10-04", "end": "2024-11-19", "tau": None}}
RUN = ["FULL", "FULL - tools", "BARE (single agent, no harness)"]


def bacc(y, yh):
    y, yh = np.asarray(y), np.asarray(yh)
    return np.mean([(yh[y == 1] == 1).mean(), (yh[y == 0] == 0).mean()])


def build(ts_dir):
    cases = []
    for comp, cfg in COMPS.items():
        d = load(f"{ts_dir}/{comp}.csv", f"{ts_dir}/weather.csv")
        d["mass_f"] = d.mass.interpolate(limit=3)
        d = d.loc[(pd.Timestamp(cfg["start"]) - pd.Timedelta("1D")).strftime("%Y-%m-%d"): cfg["end"]]
        d["deficit"] = d.mass_f.rolling("24h").max() - d.mass_f
        pts = d[(d.index.minute == 0) & d.index.hour.isin(range(7, 18))].loc[cfg["start"]:cfg["end"]]
        pts = pts.dropna(subset=["mass_f", "p1", "p2", "p3", "deficit"])
        tau = cfg["tau"] if cfg["tau"] is not None else float(pts.deficit.quantile(0.64))
        refs_cache, rows = {}, []
        for t, row in pts.iterrows():
            day = t.date()
            if day not in refs_cache:
                refs_cache[day] = local_refs(d, day)
            win = d.loc[t - pd.Timedelta("3h"): t - pd.Timedelta("5min")]
            rows.append({"t": t, "day": day, "row": row, "win": win, "refs": refs_cache[day],
                         "idx": probe_index(win, refs_cache[day]), "h": row.h_since_irr,
                         "dry": int(row.deficit >= tau), "deficit": row.deficit, "tau": tau})
        R = pd.DataFrame([{k: r[k] for k in ("day", "idx", "h", "dry")} for r in rows])
        thr = {}
        for day in R.day.unique():
            tr = R[(R.day != day) & R.idx.notna()]
            Wh = max(((bacc(tr.dry, (tr.h >= H).astype(int)), H) for H in np.arange(0.5, 24, 0.5)))[1]
            Pt = max(((bacc(tr.dry, (tr.idx < th).astype(int)), th) for th in np.arange(-1.0, 2.0, 0.05)))[1]
            thr[day] = (Wh, Pt)
        for r in rows:
            Wh, Pt = thr[r["day"]]
            r["row"] = r["row"].copy()
            r["row"]["deficit_g"] = r["deficit"]
            cases.append({"pid": f"{comp}-{r['t']:%Y%m%d%H}", "comp": comp, "fault": "real", "row": r["row"],
                          "win": r["win"], "refs": r["refs"], "h": r["h"], "flags": validate(r["win"]),
                          "pv": "dry" if (np.isfinite(r["idx"]) and r["idx"] < Pt) else "adequate",
                          "wv": "dry" if r["h"] >= Wh else "adequate", "dry": r["dry"],
                          "deficit": r["deficit"], "tau": r["tau"]})
        print(comp, "cases", len(rows), "tau", round(tau, 3), "dry share", round(np.mean([r["dry"] for r in rows]), 2), flush=True)
    return cases


def main():
    a = sys.argv_saved
    ts_dir, spec_yaml, out = a[1], a[2], Path(a[3])
    out.mkdir(parents=True, exist_ok=True)
    spec_text = Path(spec_yaml).read_text()
    cases = build(ts_dir)
    C = Caller(out / "calls.jsonl")
    if a[4] == "run":
        jobs = [(n, c) for n in RUN for c in cases]
        res = []
        with ThreadPoolExecutor(24) as ex:
            for (n, c), r in zip(jobs, ex.map(lambda j: decide_one(CONFIGS[j[0]], j[1], 1, C, spec_text), jobs)):
                res.append({"config": n, "pid": c["pid"], "comp": c["comp"], "dry": c["dry"],
                            "deficit": c["deficit"], "tau": c["tau"], **r})
        pd.DataFrame(res).to_csv(out / "outcomes.csv", index=False)
        print("calls:", len(C.cache), "USD:", round(sum(r["cost"] for r in C.cache.values()), 3))
        return
    R = pd.read_csv(out / "outcomes.csv")
    rules = []
    for c in cases:
        base = {"pid": c["pid"], "comp": c["comp"], "dry": c["dry"], "deficit": c["deficit"], "tau": c["tau"], "cost": 0.0, "calls": 0}
        rules.append({**base, "config": "RULE water balance only", "outcome": int(c["wv"] == "dry")})
        rules.append({**base, "config": "RULE probes only", "outcome": int(c["pv"] == "dry")})
        both = None if c["pv"] != c["wv"] else int(c["pv"] == "dry")
        rules.append({**base, "config": "RULE two paths, defer if disagree", "outcome": "deferred" if both is None else both})
    R = pd.concat([R, pd.DataFrame(rules)])
    R["deferred"] = R.outcome.astype(str) == "deferred"
    R["dec"] = pd.to_numeric(R.outcome, errors="coerce")
    R["clear"] = (R.deficit - R.tau).abs() >= 0.2 * R.tau

    def summ(g, d=0.2):
        cov = 1 - g.deferred.mean()
        c = g[~g.deferred]
        err = (c.dec != c.dry).sum() / len(g)
        return pd.Series({"n": len(g), "coverage": cov, "bal. acc (decided)": bacc(c.dry, c.dec),
                          "missed dry": 1 - (c[c.dry == 1].dec == 1).mean(),
                          "cost d=0.1": (1 - cov) * 0.1 + err, "cost d=0.2": (1 - cov) * 0.2 + err,
                          "cost d=0.35": (1 - cov) * 0.35 + err, "LLM calls": g.calls.mean(), "USD/decision": g.cost.mean()})
    blocks = []
    for label, sub in [("All real cases", R), ("Clear cases only (deficit not within ±20% of the threshold)", R[R.clear])]:
        S = sub.groupby(["config", "comp"]).apply(summ).reset_index()
        Sall = sub.groupby("config").apply(summ).reset_index().assign(comp="both")
        S = pd.concat([S, Sall]).sort_values(["comp", "cost d=0.2"])
        for col in S.columns:
            if S[col].dtype.kind == "f":
                S[col] = S[col].map(lambda x: f"{x:.5f}" if col == "USD/decision" else f"{x:.3f}")
        blocks.append(f"## {label}\n\n" + S.to_markdown(index=False))
    txt = ["# Real AGC cases, no injected faults: agent pipeline vs rules — NOT complete\n",
           "Every scheduled hour (07–17 h) with a scale reading: Trigger 26 Sep–20 Nov 2024 (pot, label deficit >= 25 g) and "
           "Agrifusion 4 Oct–19 Nov 2024 (scale in kg, label above its 64th percentile). Rule and tool thresholds learned "
           "leave-one-day-out per compartment. Primary agent Mistral Small 3.2 24B; ladder Qwen3-235B + Gemini 2.5 Flash "
           "(OpenRouter, ZDR); one run per case. Expected cost = (1 - coverage)·d + errors / n.\n"] + blocks + [
           f"\nLLM calls: {len(C.cache)}; USD {sum(r['cost'] for r in C.cache.values()):.3f}."]
    Path(a[5]).write_text("\n\n".join(txt))
    print("\n\n".join(txt))


if __name__ == "__main__":
    main()
