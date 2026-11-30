"""Iter 26: AUDIT OF THE DEFINITION-OF-DONE GATE with checks borrowed from software testing.

No LLM calls. Stress tests of the Iter 24 backlog flow (they can only weaken or confirm earlier claims):
  base rate     share of past days at this hour on which the planned decision would have been right anyway
                (the analogue of a weak test suite that bad code also passes: EvalPlus, UTBoost)
  placebo       the same gate with outcome labels shuffled across days within (compartment, hour) when
                building track records: what a criterion 'earns' by chance
  vacuity       share of past days at this hour on which the criterion holds (near-always-true criteria)
  mutation      change each numeric constant of a released criterion by -20% / +20%; a mutant 'survives'
                if it selects exactly the same past days (the constant does no work)
  stricter gates  G1: precision at least base rate + 0.10; G2: Wilson 95% lower bound of precision above the
                base rate; G3: original gate but criterion must not hold on more than 90% of past days
Primary gate as fixed in Iter 24: right >= 85% with >= 5 hits. Dev subset; unsettled hours go to SYS.

Usage: python criteria_audit.py <timeseries_dir> <rt1_opt_dir>
"""
import re
import sys
import warnings
from pathlib import Path

ARGS = list(sys.argv)
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import policy_ci as PC  # noqa: E402
import system as SY  # noqa: E402

FEATS, X, NMIN = SY.FEATS, 0.85, 5
POOLS = {"Mistral solo planner": [("plan_exec", "mistral")], "Qwen solo planner": [("plan_exec", "qwen3")]}
NUM = re.compile(r"(?<![\w.])(\d+\.?\d*)")


def wilson_lb(k, n, z=1.96):
    if n == 0:
        return 0.0
    p = k / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def hits(ac, rows):
    code = PC.compile_condition(ac)
    out = np.zeros(len(rows), bool)
    for j, env in enumerate(rows):
        try:
            out[j] = bool(eval(code, {"__builtins__": {}}, {**PC.ALLOWED_FUNCS, **env}))  # noqa: S307
        except ZeroDivisionError:
            pass
    return out


def mutants(ac):
    out = []
    for m in NUM.finditer(ac):
        v = float(m.group(1))
        if v == 0:
            continue
        for f in (0.8, 1.2):
            out.append(ac[:m.start(1)] + f"{v * f:.4g}" + ac[m.end(1):])
    return out


def main():
    ts, root = ARGS[1], Path(ARGS[2])
    C = SY.build(ts).sort_values("t").reset_index(drop=True)
    F = pd.read_csv(root / "calibration_iter6.csv")
    F["sys_dec"], F["gb_dec"] = (F.a_vote > 0.5).astype(float), (F.p_gb >= 0.5).astype(float)
    D = F[(F.day_no % 2 == 0)].dropna(subset=["p_gb"]).copy()
    rng = np.random.default_rng(0)
    cl = (D.comp + "|" + D.day.astype(str)).values
    u = np.unique(cl)

    def ci(diff):
        bs = [np.concatenate([diff[cl == k] for k in rng.choice(u, len(u))]).mean() for _ in range(2000)]
        return f"{diff.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"
    e_sys = (D.sys_dec != D.dry).values.astype(float)
    out, audit = [], []
    for pool, src in POOLS.items():
        L = []
        for d, tag in src:
            A = pd.read_csv(root / d / f"exec_{tag}.csv").rename(columns=lambda c: c.replace(tag + "_", ""))
            L.append(A.merge(C[["pid", "comp", "day", "hour"]], on="pid")[["comp", "day", "hour", "ac", "plan_dec"]])
        L = pd.concat(L).dropna(subset=["ac", "plan_dec"])
        L = L[L.ac != ""]
        res = {}
        for (comp, hour), G in C.groupby(["comp", "hour"]):
            G = G.sort_values("day")
            B = L[(L.comp == comp) & (L.hour == hour)].sort_values("day").drop_duplicates(["ac", "plan_dec"])
            if B.empty:
                continue
            rows = [dict(zip(FEATS, r)) for r in G[FEATS].astype(float).itertuples(index=False)]
            M = np.array([hits(ac, rows) for ac in B.ac])
            y, days, bdays, bdec, bac = G.dry.values, G.day.values, B.day.values, B.plan_dec.values, B.ac.values
            ysh = rng.permutation(y)                      # placebo labels: same base rate, no link to the day
            mut_cache = {}
            for j, pid in enumerate(G.pid.values):
                past, avail = days < days[j], bdays <= days[j]
                best = {g: None for g in ("G0", "G1", "G2", "G3", "placebo")}
                for i in np.where(avail & M[:, j])[0]:
                    m = M[i] & past
                    n = int(m.sum())
                    if n < NMIN:
                        continue
                    k = int((y[m] == bdec[i]).sum())
                    r = k / n
                    base = float((y[past] == bdec[i]).mean()) if past.any() else np.nan
                    hold = float(M[i][past].mean())
                    cand = (r, n, bdec[i], base, hold, i)
                    if r >= X:
                        for g, ok in (("G0", True), ("G1", r >= base + 0.10), ("G2", wilson_lb(k, n) > base), ("G3", hold <= 0.9)):
                            if ok and (best[g] is None or cand[:2] > best[g][:2]):
                                best[g] = cand
                    rs = float((ysh[m] == bdec[i]).mean())
                    if rs >= X and (best["placebo"] is None or (rs, n) > best["placebo"][:2]):
                        best["placebo"] = (rs, n, bdec[i], base, hold, i)
                res[pid] = best
                b0 = best["G0"]
                if b0 is not None:
                    i = b0[5]
                    if i not in mut_cache:
                        ms = mutants(bac[i])
                        surv = np.mean([np.array_equal(hits(mm, rows), M[i]) for mm in ms]) if ms else np.nan
                        mut_cache[i] = (len(ms), surv)
                    audit.append({"pool": pool, "pid": pid, "precision": b0[0], "hits": b0[1], "base_rate": b0[3], "hold_share": b0[4],
                                  "n_mutants": mut_cache[i][0], "mutant_survival": mut_cache[i][1], "dec": b0[2], "ac": bac[i]})
        for g, name in (("G0", "G0 original gate (>=85%, >=5 hits)"), ("placebo", "PLACEBO: same gate, shuffled outcome labels"),
                        ("G1", "G1 precision >= base rate + 0.10"), ("G2", "G2 Wilson lower bound > base rate"),
                        ("G3", "G3 original, criterion holds on <= 90% of past days")):
            dec = np.array([(res.get(p, {}).get(g) or (0, 0, np.nan))[2] for p in D.pid], float)
            rel = np.isfinite(dec)
            f = np.where(rel, dec != D.dry.values, e_sys).astype(float)
            out.append({"backlog": pool, "gate": name, "settled": round(rel.mean(), 2),
                        "error there": round((dec[rel] != D.dry.values[rel]).mean(), 3) if rel.any() else np.nan,
                        "SYS error there": round(e_sys[rel].mean(), 3) if rel.any() else np.nan,
                        "flow (else SYS)": round(f.mean(), 3), "vs SYS all hours": ci(f - e_sys)})
    T = pd.DataFrame(out)
    A = pd.DataFrame(audit)
    A = A[A.pid.isin(set(D.pid))]
    T.to_csv(root / "criteria_audit" / "iter26_gate_audit_dev.csv", index=False)
    A.to_csv(root / "criteria_audit" / "iter26_released_criteria_dev.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"SYS on all hours: {e_sys.mean():.3f} (n = {len(D)})")
    print(T.to_string(index=False))
    print("\nReleased criteria under the original gate, dev hours (one row per settled hour):")
    for pool, g in A.groupby("pool"):
        print(f"  {pool}: n = {len(g)}; precision median {g.precision.median():.2f}; hits median {g.hits.median():.0f}; "
              f"base rate median {g.base_rate.median():.2f}; share with base rate >= 0.85: {(g.base_rate >= 0.85).mean():.2f}; "
              f"precision - base rate median {(g.precision - g.base_rate).median():+.2f}; "
              f"holds on > 90% of past days: {(g.hold_share > 0.9).mean():.2f}; "
              f"mutant survival mean {g.mutant_survival.mean():.2f} (share of criteria where every mutant survives: {(g.mutant_survival == 1).mean():.2f})")


if __name__ == "__main__":
    main()
