"""Stage S0: model screening table (AGC pilot points, clean + shared_heat, phrasings A/B).

Per model: valid-JSON rate; balanced accuracy and missed-dry on clean data; water rate;
run-to-run agreement (3 reps, temperature 1); A/B phrasing agreement; temperature 0 vs 1
agreement; accuracy under the shared heat fault; mean cost, output tokens, provider(s).
Applies the pre-set selection rules from writing/rt1-experiment-design.md (A7).

Usage: python screen_analyze.py <agc_v2_dir> <out.md>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OPEN = ("meta-llama/", "qwen/", "google/gemma", "mistralai/", "openai/gpt-oss", "ds:")
REASONING = ("qwen/qwen3-14b", "openai/gpt-oss", "google/gemini-2.5-flash", "ds:", "opus", "sonnet")


def load(path):
    rows = []
    for l in open(path):
        r = json.loads(l)
        p = r.get("parsed")
        rows.append({"pid": r["pid"], "fault": r["fault"], "view": r["view"], "ctx": r["ctx"], "model": r["model"],
                     "rep": r["rep"], "cost": r.get("cost") or 0.0, "provider": (r.get("model_id") or "").split("|")[-1],
                     "out_tok": (r.get("tokens") or {}).get("completion_tokens"),
                     "ok": bool(p) and p.get("decision") in ("water_now", "no_water_now"),
                     "water": None if not p else int(p.get("decision") == "water_now")})
    return pd.DataFrame(rows)


def bal_acc(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    tpr = (yhat[y == 1] == 1).mean() if (y == 1).any() else np.nan
    tnr = (yhat[y == 0] == 0).mean() if (y == 0).any() else np.nan
    return np.nanmean([tpr, tnr]), 1 - tpr


def main(d, out):
    D = Path(d)
    P = pd.read_csv(D / "points.csv", dtype={"pid": str})[["pid", "fault", "dry"]]
    R = pd.concat([load(D / "results_screen.jsonl"), load(D / "results.jsonl")])
    R = R[(R.view == "all") & R.ctx.isin(["A", "B"]) & R.fault.isin(["clean", "shared_heat"])]
    R["base"] = R.model.str.replace("@t0", "", regex=False).str.replace("or:", "", regex=False)
    R["t0"] = R.model.str.contains("@t0")
    R = R.merge(P, on=["pid", "fault"])
    rows = []
    for base, g in R.groupby("base"):
        t1 = g[~g.t0]
        ok_rate = g.ok.mean()
        v = t1[t1.ok]
        c = v[(v.fault == "clean") & (v.rep == 0)]
        ba, miss = bal_acc(c.dry, c.water) if len(c) else (np.nan, np.nan)
        h = v[(v.fault == "shared_heat") & (v.rep == 0)]
        bah, _ = bal_acc(h.dry, h.water) if len(h) else (np.nan, np.nan)
        reps = v.pivot_table(index=["pid", "fault", "ctx"], columns="rep", values="water")
        rr = (reps.nunique(axis=1) == 1).mean() if reps.shape[1] >= 2 else np.nan
        ab = v[v.rep == 0].pivot_table(index=["pid", "fault"], columns="ctx", values="water")
        abag = (ab["A"] == ab["B"]).mean() if {"A", "B"} <= set(ab.columns) else np.nan
        z = g[g.t0 & g.ok]
        if len(z):
            m0 = z.set_index(["pid", "fault", "ctx"]).water
            m1 = v[v.rep == 0].set_index(["pid", "fault", "ctx"]).water
            j = pd.concat([m0, m1], axis=1, keys=["t0", "t1"]).dropna()
            t01 = (j.t0 == j.t1).mean()
        else:
            t01 = np.nan
        rows.append({"model": base, "open weights": "yes" if base.startswith(OPEN) else "no",
                     "reasoning": "yes" if base.startswith(REASONING) or base in ("sonnet", "opus") else "no",
                     "provider(s)": ",".join(sorted(set(g.provider) - {""}))[:40],
                     "n calls": len(g), "valid JSON": ok_rate, "bal. acc. clean": ba, "missed dry clean": miss,
                     "water rate": v.water.mean(), "bal. acc. heat fault": bah, "rep agreement": rr,
                     "A/B agreement": abag, "T0 vs T1 agreement": t01,
                     "USD per call": g.cost.mean(), "output tokens": t1.out_tok.astype(float).mean()})
    T = pd.DataFrame(rows).sort_values("bal. acc. clean", ascending=False)
    T["pass rules"] = (T["valid JSON"] >= 0.98) & (T["bal. acc. clean"] > 0.5)
    fmt = T.copy()
    for col in fmt.columns:
        if fmt[col].dtype.kind == "f":
            fmt[col] = fmt[col].map(lambda x: "" if pd.isna(x) else (f"{x:.5f}" if col == "USD per call" else
                                                                      (f"{x:.0f}" if col == "output tokens" else f"{x:.2f}")))
    txt = ["# Stage S0 — model screening (AGC pilot points; NOT complete)\n",
           f"24 decision points (12 short of water, 12 not) x faults {{clean, shared heat}} x phrasings {{A, B}}; "
           "3 repetitions at temperature 1 (seeds 1-3) + 1 at temperature 0 for OpenRouter models. Claude Haiku/Sonnet/Opus "
           "(CLI, no temperature control) and DeepSeek (direct API) come from the pilot v2 runs. Balanced accuracy uses repetition 0. "
           "With 24 points per condition, differences below ~0.15 are within noise.\n",
           "Selection rules (design A7): valid JSON >= 0.98 and balanced accuracy on clean data > 0.5.\n",
           fmt.to_markdown(index=False)]
    Path(out).write_text("\n".join(txt))
    T.to_csv(D / "screen_table.csv", index=False)
    print("\n".join(txt))


if __name__ == "__main__":
    main(*sys.argv[1:3])
