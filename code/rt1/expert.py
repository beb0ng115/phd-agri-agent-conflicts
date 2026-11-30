"""Iter 2: 'AI expert feedback' instead of asking a person.

Hybrid: gradient boosting (online, own past days) decides when confident (p outside 0.35-0.65); cases inside
the band go to a stronger expert model with full context, spec, memory and the GB probability. The expert may
still escalate to a person. Dev subset only.

Break-even: with asking a person costing d and a person assumed always right, the expert must have an error
rate below d on the cases it takes over.

Usage: python expert.py <timeseries_dir> <out_dir> <expert_model>   e.g. or:anthropic/claude-opus-5.5
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ARGS = list(sys.argv)
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402

import system as SY  # noqa: E402
from pipeline import Caller, parse_obj  # noqa: E402

EXPERT_SYS = (
    "You are a senior irrigation and sensing expert reviewing a case that an automatic system could not settle. "
    "You get the full context: sensor data, the verdicts of two independent evidence paths (probes P, water balance W), "
    "input checks, a statistical model's probability, and similar past cases with their measured outcome. Weigh the "
    "evidence; say which source you trust and why. If the evidence truly cannot settle it, set escalate = true so a "
    "person checks the pot. Reply with one JSON object and nothing else: {\"decision\": \"water_now|no_water_now\", "
    "\"p_dry\": number 0-1, \"trusted_source\": \"P|W|memory|model|none\", \"reason\": \"one sentence\", \"escalate\": bool}")


def main():
    ts, out, model = ARGS[1], Path(ARGS[2]), ARGS[3]
    out.mkdir(parents=True, exist_ok=True)
    C = SY.build(ts)
    dev = C[C.scored & (C.day_no % 2 == 0)]
    K = Caller(out / "calls.jsonl")
    rows = []
    for case in dev.itertuples():
        own = C[(C.comp == case.comp) & (C.day < case.day)]
        gb = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(
            own[SY.FEATS].astype(float).values, own.dry.values)
        p = gb.predict_proba(np.array([[getattr(case, f) for f in SY.FEATS]], float))[0, 1]
        rows.append((case, p))
    band = [(c, p) for c, p in rows if 0.35 < p < 0.65]
    print("dev", len(rows), "band", len(band), flush=True)

    def ask(cp):
        case, p = cp
        _, user, _ = SY.prompt(SY.CONFIGS["SYS"], C, case)
        user = user.replace("Decide: is the pot short of water now? Return the JSON only.",
                            f"Statistical model (gradient boosting on past days of this compartment): probability short of water = {p:.2f} "
                            "(it is unsure).\n\nGive your expert decision. Return the JSON only.")
        r = K.get(f"{case.pid}|expert|{model}", model, EXPERT_SYS, user)
        o = parse_obj(r["raw"]) or {}
        return case.pid, str(o.get("decision", "")).lower(), bool(o.get("escalate")), o.get("trusted_source"), r["cost"]
    with ThreadPoolExecutor(8) as ex:
        ans = {a[0]: a for a in ex.map(ask, band)}
    res = []
    for case, p in rows:
        b = {"pid": case.pid, "comp": case.comp, "dry": case.dry, "deficit": case.deficit, "tau": case.tau, "p_gb": p}
        if case.pid in ans:
            _, dec, esc, src, cost = ans[case.pid]
            valid = dec in ("water_now", "no_water_now")
            res.append({**b, "band": True, "expert_dec": int(dec == "water_now") if valid else np.nan, "expert_esc": esc or not valid,
                        "src": src, "cost": cost})
        else:
            res.append({**b, "band": False, "expert_dec": np.nan, "expert_esc": False, "src": None, "cost": 0.0})
    R = pd.DataFrame(res)
    R["gb_dec"] = (R.p_gb >= 0.5).astype(int)
    R.to_csv(out / f"expert_{model.split('/')[-1]}.csv", index=False)
    B = R[R.band]
    n = len(R)
    gb_err = (R[~R.band].gb_dec != R[~R.band].dry).sum()

    def cost(d, mode):
        if mode == "defer":       # GB + ask a person in the band
            return (len(B) * d + gb_err) / n
        if mode == "expert":      # expert always decides
            return (gb_err + (B.expert_dec.fillna(B.gb_dec) != B.dry).sum()) / n
        take = B[~B.expert_esc]   # expert decides unless it escalates
        return (gb_err + (take.expert_dec != take.dry).sum() + B.expert_esc.sum() * d) / n
    print(f"band cases {len(B)} ({len(B) / n:.0%}); expert error rate in band {(B.expert_dec.fillna(B.gb_dec) != B.dry).mean():.3f}; "
          f"GB error in band {(B.gb_dec != B.dry).mean():.3f}; expert escalates {B.expert_esc.mean():.2f}; "
          f"error when expert does not escalate {(B[~B.expert_esc].expert_dec != B[~B.expert_esc].dry).mean():.3f}")
    print("near-threshold share in band", round(((B.deficit - B.tau).abs() < 0.2 * B.tau).mean(), 2),
          "| expert error on clear band cases", round((B[(B.deficit - B.tau).abs() >= 0.2 * B.tau].expert_dec != B[(B.deficit - B.tau).abs() >= 0.2 * B.tau].dry).mean(), 3))
    for d in (0.1, 0.2, 0.35, 0.5):
        print(f"d={d}: GB+person {cost(d, 'defer'):.3f} | GB+expert always {cost(d, 'expert'):.3f} | GB+expert, expert may escalate {cost(d, 'esc'):.3f}")
    print("trusted source:", B.src.value_counts().to_dict(), "| USD", round(R.cost.sum(), 2), "| missed dry (GB+expert):",
          round(1 - (pd.concat([R[~R.band].assign(dec=R.gb_dec), B.assign(dec=B.expert_dec.fillna(B.gb_dec))]).query('dry==1').dec == 1).mean(), 2))


if __name__ == "__main__":
    main()
