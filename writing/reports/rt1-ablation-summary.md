# RT1 forward search on real AGC cases — summary of iterations 1–11 (dev subset) — NOT complete

Source: `writing/reports/rt1-optimization-log.md`. Dev subset = even day numbers of the two AGC 2024 compartments with a scale (Trigger, Agrifusion), online protocol (past days only), 459 cases (415 where a calibrator needs 4 past days). Cost = expected cost per decision with a wrong advice = 1 and asking a person = 0.2; lower is better. Holdout (odd days) has not been scored. One run per case; intervals are day-block bootstrap where given.

## What was added, and what it did

| Iter | Component added to the agent system | Parent | Dev cost (parent → new) | Effect | Verdict |
|---|---|---|---|---|---|
| — | Bare single agent (no harness) | — | 0.41* | — | reference |
| — | Harness: validator, two-path tools, spec, output check, ladder | bare agent | 0.41* → 0.34* | −0.07 | helps |
| 1 | Case memory (RAG: similar past cases with scale outcome, both teams) = `SYS` | harness | 0.34* → 0.312 | −0.03 | helps; missed dry 0.20, false water 0.45 |
| 2 | Stronger "AI expert" (Claude Opus 5.5) instead of a person on uncertain cases | GB + person 0.235 | → 0.280–0.290 | +0.05 | rejected: expert wrong on 44% of those cases |
| 3 | Learned model's probability shown to the agent as a tool | SYS 0.312 | → 0.328 | +0.016 | rejected: agent does not follow it |
| 4 | Orchestrator: model tool decides when confident, agent only in the band | SYS 0.312 | → 0.261 | −0.05, calls 2.9 → 1.1 | cost gain; missed dry 0.31 |
| 5 | Compartment base rates in the prompt | SYS 0.312 | → 0.329 | +0.017 | rejected: over-corrects Trigger |
| 6 | Calibration outside the LLM (online logistic on the agent's p_dry and votes) + deferral band | SYS 0.306 (415) | → 0.226; with model tool 0.213 | −0.08 to −0.09 | largest gain; asks a person on 25–30% |
| 7 | Check: bootstrap intervals and asymmetric costs (missed dry 1–3× false water) | — | — | calibrated agent, calibrated model and their mix are indistinguishable; raw SYS and "never ask" clearly worse at every ratio | confirms 6 |
| 8 | Extra observation: wait 15–30 min and read the same channels again | GB + person 0.235 | → 0.246–0.271 | +0.01 to +0.04 | rejected: adds noise |
| 9 | Simulated independent quick check (accuracy q, cost c) | never ask 0.285 | q 0.9, c 0.05 → 0.150 | −0.135 | pays if q ≥ ~0.8; target for RT2 |
| 10 | Per-team profile in the prompt (what short/adequate cases looked like in this compartment) | SYS 0.312 | → 0.297 | −0.015 [−0.048, +0.019] | small, not significant; fixes over-watering on Agrifusion |
| 11 | Team profile + calibration | CAL SYS + model 0.213 | → 0.221 | +0.008 | rejected: calibration already removes the same bias |

\* from the earlier run whose thresholds were learned leave-one-day-out (saw later days); not strictly comparable.

## Reference points on the same dev cases

| System | Cost d = 0.2 | Asks a person | Missed dry | False water |
|---|---|---|---|---|
| Rule: water balance only | 0.397 | 0% | 0.28 | 0.52 |
| Rule: two paths, ask a person if they disagree | 0.331 | 20% | 0.29 | 0.45 |
| Agent system `SYS` (raw) | 0.312 | 9% | 0.20 | 0.45 |
| Gradient boosting (7 features), never asks | 0.285 | 0% | 0.42 | 0.15 |
| Gradient boosting, person in band 0.35–0.65 | 0.235 | 23% | 0.40 | 0.10 |
| Calibrated model tool + person (415 cases) | 0.220 | 26% | 0.36 | 0.09 |
| **Calibrated agent + model tool + person (415 cases)** | **0.213** | 26% | 0.34 | 0.08 |

## Findings to carry into the paper (to confirm on holdout and TTU round 2)

1. **Harness and memory help a raw agent** (0.41 → 0.31), and it beats both hand rules.
2. **Calibration outside the LLM plus asking a person when unsure is the largest single gain** (0.31 → 0.21–0.23); prompt-level hints (model probability, base rates) do not calibrate the agent.
3. **Never asking a person is clearly worse** at every cost ratio tested.
4. **With the same evidence, the agent neither beats nor loses to a small learned model**; a stronger LLM, more reasoning, or waiting for more of the same data do not resolve the uncertain cases (≈ 40–44% error there for every reasoner).
5. **Only independent evidence helps**: a quick check that is right ≥ 80% of the time pays; at 90% accuracy and a quarter of the cost of a full decision it nearly halves the cost. This is the bridge to RT2 (operator check) and to the load cells at TTU.
6. Descriptive, team-specific memory moves the agent in the right direction; the gain disappears once the agent is calibrated.

## Limits

One greenhouse, two compartments, one season; label threshold provisional (25 g for Trigger, 64th percentile for Agrifusion); Agrifusion scale logged in kg (probably a gutter); one run per case; primary agent Mistral Small 3.2 24B with Qwen3-235B and Gemini 2.5 Flash in the ladder (OpenRouter, Zero Data Retention); asking cost d = 0.2 is assumed, not measured; holdout not yet scored.
