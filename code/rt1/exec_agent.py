"""Iter 23: EXECUTION AGENT of the daily sprint — it knows the plan and which acceptance criterion failed.

Config 'SYS + sprint plan' (system.py): the SYS evidence package plus a note on this hour's checkpoint of
the morning plan (Iter 20 solo planner, Mistral): the criterion, each part of it true/false now, the
planned decision, its backtest record on past days at this hour, and whether it passed the definition-of-
done gate (Iter 22: >= 3 past hits, >= 85% right). Same primary model, harness and ladder as SYS, so the
only difference from SYS is the note.
Run on all scored cases (odd days are calibrator history only); scored on dev.

Usage: python exec_agent.py <timeseries_dir> <rt1_opt_dir>
"""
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

import morning_plan as MP  # noqa: E402
import policy_ci as PC  # noqa: E402
import system as SY  # noqa: E402
from pipeline import Caller, parse_obj  # noqa: E402

FEATS, CFG, X_GATE, N_MIN = SY.FEATS, "SYS + sprint plan", 0.85, 3


def ev(code, row):
    try:
        return bool(eval(code, {"__builtins__": {}}, {**PC.ALLOWED_FUNCS, **dict(zip(FEATS, row))}))  # noqa: S307
    except ZeroDivisionError:
        return False


def notes(C, A):
    X = {c: g for c, g in C.groupby("comp")}
    out, rel = {}, {}
    for r in A.merge(C[["pid", "comp", "day", "hour"] + FEATS], on="pid").itertuples():
        if not isinstance(r.ac, str) or not r.ac or not np.isfinite(r.plan_dec):
            out[r.pid] = "Sprint plan: the morning plan has no checkpoint for this hour."
            rel[r.pid] = False
            continue
        g = X[r.comp]
        g = g[(g.day < r.day) & (g.hour == r.hour)]
        code = PC.compile_condition(r.ac)
        m = np.array([ev(code, row) for row in g[FEATS].astype(float).itertuples(index=False)], bool) if len(g) else np.array([], bool)
        right = float((g.dry.values[m] == r.plan_dec).mean()) if m.any() else np.nan
        now = [float(getattr(r, f)) for f in FEATS]
        parts = ""
        if " or " not in r.ac and "(" not in r.ac and " and " in r.ac:
            parts = " Parts: " + "; ".join(f"[{c.strip()}] {'holds' if ev(PC.compile_condition(c.strip()), now) else 'FAILS'}" for c in r.ac.split(" and ")) + "."
        passed = bool(m.sum() >= N_MIN and np.isfinite(right) and right >= X_GATE)
        rel[r.pid] = bool(passed and r.met == 1)
        dec = "the pot is SHORT of water (water_now)" if r.plan_dec == 1 else "the pot is adequately supplied (no_water_now)"
        out[r.pid] = (
            "Sprint plan for this hour (written this morning by the planning agent, before today's readings): acceptance "
            f"criterion [{r.ac}]; if it holds, the plan says {dec}, probability short {r.plan_p:.2f}. "
            f"Status now: the criterion is {'MET' if r.met == 1 else 'NOT MET'}.{parts} "
            + (f"Track record on past days at this hour: met on {int(m.sum())} of {len(g)} days; when met, the planned decision was right "
               f"{right:.0%} of the time. " if m.any() else f"Track record: never met on the {len(g)} past days at this hour. ")
            + ("It passed the release gate, so the plan is considered reliable when the criterion holds. " if passed else
               "It did NOT pass the release gate (needs at least 3 past hits and 85% right), so treat the plan as a weak prior. ")
            + "Use this as one more piece of evidence: a failed part tells you in which respect today differs from the day the planner expected.")
    return out, rel


def main():
    ts, root = ARGS[1], Path(ARGS[2])
    out = root / "exec_agent"
    out.mkdir(parents=True, exist_ok=True)
    C = SY.build(ts)
    A = pd.read_csv(root / "plan_exec" / "exec_mistral.csv").rename(columns=lambda c: c.replace("mistral_", ""))
    N, rel = notes(C, A)
    SY.PLAN_NOTES.update(N)
    S = C[C.scored]
    S = pd.concat([S[S.day_no % 2 == 0], S[S.day_no % 2 == 1]])
    cases = list(S.itertuples())
    K = Caller(out / "calls.jsonl")
    with ThreadPoolExecutor(24) as ex:
        res = list(ex.map(lambda c: SY.decide(CFG, SY.CONFIGS[CFG], C, c, K), cases))
    R = pd.DataFrame([{"pid": c.pid, "outcome": r[0], "cost": r[1], "calls": r[2]} for c, r in zip(cases, res)])

    def get(pid, part):
        o = parse_obj(K.cache.get(f"{pid}|{CFG}|{part}", {}).get("raw", "")) or {}
        d = str(o.get("decision", "")).lower()
        try:
            p = float(o.get("p_dry"))
        except Exception:  # noqa: BLE001
            p = np.nan
        return (1.0 if d == "water_now" else 0.0 if d == "no_water_now" else np.nan), p
    rows = []
    for c in cases:
        d0, p0 = get(c.pid, "revise") if f"{c.pid}|{CFG}|revise" in K.cache else get(c.pid, "primary")
        d1, p1 = get(c.pid, "ladder0")
        d2, p2 = get(c.pid, "ladder1")
        ps = [x for x in (p0, p1, p2) if np.isfinite(x)]
        ds = [x for x in (d0, d1, d2) if np.isfinite(x)]
        rows.append({"pid": c.pid, "n_p0": p0 if np.isfinite(p0) else 0.5, "n_pmean": np.mean(ps) if ps else 0.5,
                     "n_vote": np.mean(ds) if ds else 0.5, "released": rel.get(c.pid, False)})
    R = R.merge(pd.DataFrame(rows), on="pid").merge(A[["pid", "met", "plan_dec"]], on="pid", how="left")
    R.to_csv(out / "outcomes.csv", index=False)
    print(f"USD {R.cost.sum():.3f}; calls per case {R.calls.mean():.2f}; cases {len(R)}", flush=True)
    F = pd.read_csv(root / "calibration_iter6.csv").merge(R, on="pid")
    F["day"] = F["day"].astype(str)
    dev = F[F.day_no % 2 == 0].dropna(subset=["p_gb"])
    old, new, gb = (dev.a_vote > 0.5).astype(float), (dev.n_vote > 0.5).astype(float), (dev.p_gb >= 0.5).astype(float)
    dfr = dev.outcome.astype(str) == "deferred"
    print(f"\nDev n = {len(dev)}. Majority decision error on all hours: SYS {(old != dev.dry).mean():.3f} | SYS + sprint plan {(new != dev.dry).mean():.3f} | model tool {(gb != dev.dry).mean():.3f}")
    print(f"SYS + sprint plan with its own deferral: asks a person {dfr.mean():.2f}; cost d=0.2 = "
          f"{(dfr * 0.2 + (~dfr) * (pd.to_numeric(dev.outcome, errors='coerce') != dev.dry)).mean():.3f} (raw SYS on dev: 0.309-0.312)")
    for name, m in (("AC met", dev.met == 1), ("AC not met", dev.met != 1), ("released by gate", dev.released), ("not released", ~dev.released)):
        g = dev[m]
        print(f"  {name}: n = {len(g)}; error SYS {(old[m] != g.dry).mean():.3f} | SYS + sprint plan {(new[m] != g.dry).mean():.3f} | "
              f"plan decision {(g.plan_dec != g.dry).mean():.3f} | model tool {(gb[m] != g.dry).mean():.3f}")
    rng = np.random.default_rng(0)
    cl = (dev.comp + "|" + dev.day).values
    u = np.unique(cl)
    for name, a, b in (("SYS + sprint plan vs SYS", new != dev.dry, old != dev.dry),
                       ("sprint flow (plan if released, else execution agent) vs SYS", np.where(dev.released, dev.plan_dec != dev.dry, new != dev.dry), old != dev.dry),
                       ("sprint flow vs model tool", np.where(dev.released, dev.plan_dec != dev.dry, new != dev.dry), gb != dev.dry)):
        diff = np.asarray(a, float) - np.asarray(b, float)
        bs = [np.concatenate([diff[cl == k] for k in rng.choice(u, len(u))]).mean() for _ in range(2000)]
        print(f"  {name}: {np.asarray(a, float).mean():.3f} vs {np.asarray(b, float).mean():.3f}; diff {diff.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
    agent, nag = ["a_p0", "a_pmean", "a_vote"], ["n_p0", "n_pmean", "n_vote"]
    sets = {"model tool only (no agent)": ["p_gb"], "per-case agent + model tool (Iter 13 best)": agent + ["p_gb"],
            "SYS agent only": agent, "execution agent (SYS + sprint plan) only": nag,
            "execution agent + model tool": nag + ["p_gb"], "execution agent + SYS agent + model tool": nag + agent + ["p_gb"]}
    keep = ["pid", "comp", "day", "day_no", "dry"] + sorted({c for v in sets.values() for c in v})
    T = MP.score_sets(F[keep], sets)
    T.to_csv(out / "iter23_exec_agent_dev.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.to_string(index=False))


if __name__ == "__main__":
    main()
