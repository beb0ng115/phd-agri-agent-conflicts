"""Experiment A13: a SPEC layer above the daily sprint (spec-driven development carried to the farm).

Weekly, per compartment, the agent writes the compartment's irrigation SPEC from the record of past days:
numbered clauses "WHEN <machine-checkable condition> the pot is SHORT / ADEQUATE", plus notes on the routine.
Daily, the planner (Iter 20 prompt) writes the plan with the spec in front of it as the source of truth and
must cite the clause each checkpoint derives from.
Arms (same planner model, temperature 1, seed 1):
  no spec        plan_samples/exec_<tag>s1.csv (already run)
  spec           planner + the compartment's current spec, clause citation required
  placebo doc    planner + an irrelevant document of similar length (greenhouse hygiene procedure)
Scored like every plan since Iter 26: gates G0 and G1, walk-forward, unsettled hours to SYS, against the
no-agent hourly-majority control. Also: share of checkpoints citing an existing clause, and whether the
cited clause's decision matches the checkpoint's decision (traceability).
Usage: python spec_layer.py <timeseries_dir> <out_dir> <model> <tag>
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
import pandas as pd  # noqa: E402

import morning_plan as MP  # noqa: E402
import plan_exec as PE  # noqa: E402
import plan_team as PT  # noqa: E402
import policy_ci as PC  # noqa: E402
import system as SY  # noqa: E402

SPEC_SYS = (
    "You write the irrigation SPECIFICATION of one greenhouse compartment. It is the source of truth from which daily plans "
    "are derived, so it must state how THIS compartment behaves, in clauses that code can check. Read the record of past "
    "days (outcomes measured by a scale) and write at most 12 clauses. Each clause: an id (C1, C2, ...), a condition on the "
    "readings (only the names hour, idx, h, rad, drain, irr, dprobe with numbers, comparisons, and / or / not, + - * /, "
    "abs(), min(), max()), the state that holds when the condition is true (short or adequate), and one line of reason. "
    "Cover the whole day (morning before the first shot, midday, afternoon). Prefer clauses that describe this team's "
    "routine over clauses that single out a few hours.\n\nReply with ONE JSON object and nothing else:\n"
    "{\"routine\": \"<two sentences on how this team irrigates>\", \"clauses\": [{\"id\": \"C1\", \"when\": \"<condition>\", "
    "\"state\": \"short|adequate\", \"why\": \"<reason>\"}, ...]}")
PLACEBO = (
    "Compartment hygiene procedure (reference document). H1: Visitors disinfect hands and wear clean coats before entering. "
    "H2: Tools are disinfected between rows; knives are dipped for at least 30 seconds. H3: Plant waste is removed from the "
    "compartment the same day and never stored in the corridor. H4: Sticky traps are checked weekly and replaced when half "
    "covered. H5: Trolleys from other compartments are washed before entry. H6: Foot baths are refreshed every Monday. "
    "H7: Dripper lines are flushed at the end of each crop. H8: Any plant with virus symptoms is bagged before removal. "
    "H9: Screens and vents are inspected for damage every month. H10: Deliveries are received at the outer door only. "
    "H11: The floor is swept after every crop-handling task. H12: Records of all cleaning actions are kept in the logbook.")
CITE = (" Each checkpoint must also carry \"clause\": the id of the document clause it is derived from (for example \"C3\"), or "
        "\"none\" if no clause applies.")


def spec_text(o):
    lines = [f"Routine: {str(o.get('routine', ''))[:400]}"]
    for c in o.get("clauses", [])[:12]:
        lines.append(f"{c.get('id')}: WHEN {c.get('when')} THEN the pot is {str(c.get('state')).upper()} — {str(c.get('why', ''))[:120]}")
    return "\n".join(lines)


def main():
    ts, out, model, tag = ARGS[1], Path(ARGS[2]), ARGS[3], ARGS[4]
    out.mkdir(parents=True, exist_ok=True)
    PC.BUDGET_USD = 2.5
    C = SY.build(ts)
    K = PC.Cache(out / f"calls_{tag}.jsonl")
    jobs, specs, spec_rows = [], {}, []
    for comp in SY.COMPS:
        days = sorted(C[C.comp == comp].day.unique())
        cur = None
        for di, dy in enumerate(days[3:]):
            H = C[(C.comp == comp) & (C.day < dy)]
            if H.dry.nunique() < 2:
                continue
            if di % 7 == 0 or cur is None:
                recent = H[H.day >= sorted(H.day.unique())[-6:][0]]
                user = "\n\n".join(["Quantities:\n" + PC.FEATURE_DOC, PC.profile(H), "Each hour on past days:\n" + MP.hour_table(H),
                                    f"The last {recent.day.nunique()} days, hour by hour:\n" + PC.case_rows(recent), "Write the specification."])
                r = K.get(f"{tag}|{comp}|{dy}|spec", f"{model}@t0" if "gemini" in model else f"{model}#7", SPEC_SYS, user)  # Mistral at temperature 0 timed out on some spec prompts
                o = PC.parse_json(r["raw"]) or {}
                ok = {}
                for c in o.get("clauses", []) if isinstance(o.get("clauses"), list) else []:
                    try:
                        PC.compile_condition(str(c["when"]))
                        ok[str(c["id"])] = 1 if str(c["state"]).lower().startswith("short") else 0
                    except (KeyError, TypeError, ValueError):
                        continue
                if ok:
                    cur = (spec_text(o), ok)
                    spec_rows.append({"comp": comp, "day": str(dy), "n_clauses": len(ok), "spec": cur[0]})
            specs[(comp, dy)] = cur
            jobs.append((comp, dy))

    def run(arm, j):
        comp, dy = j
        H, T, base = PT.context(C, comp, dy)
        if arm == "spec":
            if specs[(comp, dy)] is None:
                return [], 0.0, []
            doc = "Specification of this compartment (source of truth; derive the plan from it):\n" + specs[(comp, dy)][0]
        else:
            doc = PLACEBO
        r = K.get(f"{tag}|{comp}|{dy}|plan-{arm}", f"{model}#1", PE.SYS_PROMPT + CITE, base + "\n\n" + doc + "\n\nWrite today's plan with acceptance criteria.")
        o = PC.parse_json(r["raw"]) or {}
        plan = PT.parse_plan(o)
        cites = []
        for e in o.get("checkpoints", []) if isinstance(o.get("checkpoints"), list) else []:
            if not isinstance(e, dict):
                continue
            cid = str(e.get("clause", "none"))
            dec = 1 if str(e.get("decision_if_met", "")).lower() == "water_now" else 0
            known = specs[(comp, dy)][1] if (arm == "spec" and specs[(comp, dy)]) else {}
            cites.append({"arm": arm, "comp": comp, "day": str(dy), "cited": cid, "exists": cid in known,
                          "consistent": (known.get(cid) == dec) if cid in known else None})
        return PT.rows_for(plan, T, f"{tag}{arm}"), r["cost"], cites

    allc = []
    for arm in ("spec", "placebo"):
        with ThreadPoolExecutor(16) as ex:
            res = list(ex.map(lambda j: run(arm, j), jobs))
        pd.DataFrame([r for rows, _, _ in res for r in rows]).to_csv(out / f"exec_{tag}{arm}.csv", index=False)
        allc += [c for _, _, cs in res for c in cs]
        print(f"{tag} {arm}: plans {sum(1 for r in res if r[0])}, USD so far {PC.SPENT[0]:.3f}", flush=True)
    pd.DataFrame(spec_rows).to_csv(out / f"specs_{tag}.csv", index=False)
    Cc = pd.DataFrame(allc)
    Cc.to_csv(out / f"citations_{tag}.csv", index=False)
    s = Cc[Cc.arm == "spec"]
    print(f"{tag}: specs written {len(spec_rows)}, mean clauses {pd.DataFrame(spec_rows).n_clauses.mean():.1f}; checkpoints citing an existing clause "
          f"{s.exists.mean():.2f}; of those, decision consistent with the clause {s[s.exists].consistent.mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
