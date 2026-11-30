# RT1 experiment batch, 27 Nov 2026 — plan

Question: which software-engineering practices carry over to a farm advisory agent team, under what conditions,
against which baseline? Framework under test: one-day sprint (plan → acceptance criteria → definition-of-done
gate → backlog → execution agent → calibrator → ask a person).

## Ground rules (from the agentic-SE evaluation literature and our own Iter 26)

1. Everything in Phase A is EXPLORATORY: development days only (even day numbers), already looked at 26 times.
2. Every comparison carries three controls: hand rule, learned model (gradient boosting), and the no-agent
   "hourly majority with the same gate".
3. A gate must beat the base rate, not only reach a precision (Iter 26).
4. LLM configurations are run with at least three seeds; differences inside the seed spread are not reported as effects.
5. Team vs single agent is compared at equal LLM-call budget.
6. Cost is reported next to accuracy for every arm.
7. Phase B (confirmation) happens once, on days not used in Phase A, with the configuration frozen and the
   hypotheses written down first. It needs the user's go-ahead, because it uses up the only untouched days.

## Phase A — exploratory (running now)

No LLM calls:
- A1 No-agent control: hourly majority outcome as the only "criterion", same gates. Does the backlog beat it?
- A2 Walk-forward track record: a criterion earns hits only on days after it was written.
- A3 Rolling window (release/milestone idea): track record over the last 10 or 14 days instead of all past days.
- A4 Regression-aware release: count hours where two released criteria disagree; replay with and without a candidate.
- A5 Plan compliance: how often the execution agent's answer follows the plan when the criterion holds / fails (Iter 23 logs).
- A6 Cost–accuracy table for all systems.
- A7 Leak check: does any prompt contain the label or a quantity computed from the scale?
- A8 Ask-decision audit: precision/recall of "ask" against errors; value of asking with a noisy person (80%, 90% right).

LLM calls (background):
- A9 Seed spread: SYS with seeds 2 and 3 on development days (seed 1 exists).
- A10 Candidate sampling: the solo planner writes 6 plans per day (seeds 1–6, temperature 1), Mistral and Qwen;
  code selects. Compare backlog from 1, 3 and 6 samples; 3 samples vs the three-role team = equal budget.
- A11 A third planner family (Gemini 2.5 Flash, 3 samples) to see whether planner quality changes what the criteria add over the base rate.
- A12 Withheld evidence: SYS without the probe readings. Does it ask more, and does its confidence drop?
- A13 Spec layer (after the spec-driven-development literature search returns): spec inferred per team from data,
  criteria derived from it, cross-team transfer.

Budget for Phase A LLM runs: about 4 USD expected, stop at 10 USD.

## Phase B — confirmation (not started; needs go-ahead)

Days: odd day numbers of the two labelled AGC compartments. They were scored once, for the Iter 13 calibrated
systems only; no sprint-flow experiment has been scored on them. Hypotheses to be fixed in writing after Phase A,
at most five, each with its baseline and the difference that would count as support.
Better still: TTU round 2 data with load cells, when available.

## Where results go

`writing/reports/rt1-optimization-log.md` (one entry per experiment), tables under `data/agc2024/rt1_opt/`.

## Queue status (updated 27 Nov 2026, 16:40)

| # | Experiment | LLM? | Status | Log entry |
|---|---|---|---|---|
| A1 | No-agent control: hourly majority, same gate | no | done — control matches the agent-written backlog | Iter 27 |
| A2 | Walk-forward track record | no | done — gain shrinks, gone under the base-rate gate | Iter 27 |
| A3 | Rolling 10/14-day track record | no | done — not better | Iter 27 |
| A4 | Regression-aware release, overlap between released criteria | no | queued | — |
| A5 | Plan compliance of the execution agent (Iter 23 logs) | no | done — the note anchors the agent equally whether the plan is right or wrong | Iter 33 |
| A6 | Cost–accuracy table for all systems | no | queued | — |
| A7 | Leak check of every prompt | no | done — no label leak; cross-team memory not date-filtered (immaterial, to fix) | Iter 29 |
| A8 | Ask-decision audit; value of asking a noisy person | no | done — gain needs a person right >= 90% (d=0.2) or 95% (d=0.35) | Iter 29 |
| A9 | Seed spread: SYS seeds 2 and 3 | yes | done — cost spread 0.007 across seeds; 22% of cases change outcome | Iter 28 |
| A10 | 1 / 3 / 6 sampled plans, code selects; 3 samples vs three-role team at equal budget | yes | done — more samples do not help; never beats the no-agent control | Iter 28 |
| A11 | Third planner family (Gemini 2.5 Flash, 3 samples) | yes | done — same picture as the other planners | Iter 28 |
| A12 | Withheld evidence: SYS without probe readings | yes | done — asks less and is more confident | Iter 28 |
| A13 | Spec layer: (H1) plans with vs without a weekly spec, with an irrelevant-document control; (H2) clause citations | yes | Gemini done — spec no better than a placebo document; plans are traceable (91% cite a clause). Mistral arm running | Iter 37 |
| A14 | Minimal evidence package: smallest set of evidence that keeps the execution agent's accuracy | yes | queued | — |
| A15 | Spec inferred per team from data, cross-team transfer of criteria | yes | queued | — |

Earlier audit that triggered this batch: Iter 26 (gate audit: placebo, base rate, mutation).
Where the history lives: every experiment gets an entry in `writing/reports/rt1-optimization-log.md` (hypothesis, change,
result with intervals, spend, decision, caveat); tables under `data/agc2024/rt1_opt/<experiment>/`; every LLM call
(prompt key, raw answer, cost) in the `calls*.jsonl` file of that folder; code in `code/rt1/`.

## Phase A, second block — software-development practices and roles (user, 27 Nov 2026, +20 USD)

Rule for this block: a role or practice enters as a FUNCTION with a measurable output, not as a persona in a prompt
(Iter 21: personas loosened the criteria; Iters 26–28: agent-written criteria did not beat hourly statistics).
Every experiment keeps the controls of the ground rules above. Budget: stop at 15 USD for the block.

| # | Practice / role | Farm analogue under test | LLM? | Status |
|---|---|---|---|---|
| B1 | Kanban: WIP limit, pull | At most K open "ask the operator" work orders per day; which hours get them | no | done (Iter 30) — kept: cost vs daily ask capacity |
| B2 | Scrum: sprint length | Re-plan at midday with the morning's readings (two sprints a day) vs one morning plan | yes | done (Iter 31) — rejected: no better than the morning plan |
| B3 | Definition of Ready | A decision is taken only if the inputs pass validity checks; otherwise it is routed | no | done (Iter 30) — rejected: validator fires on 84% of hours; path conflict is the usable signal |
| B4 | QA: regression suite | Hard past cases as a regression suite; a new criterion must not break hours others got right (old A4) | no | done (Iter 31) — rejected: criteria conflict on only 1–5% of hours |
| B5 | UI/UX for the agent | Format and size of the evidence package for the execution agent (old A14) | yes | done (Iter 34) — rejected: compact package is worse |
| B6 | SA: architecture | Agent designs the structure (features, which evidence path to trust per compartment), code fits; control = random features | no | done (Iter 35) — rejected: agent features fall inside the range of random features |
| B7 | DB / BE: data layer | Retrieval design for the case memory (k, own vs both teams, date filter, similarity features), chosen by code on past days | yes | done (Iter 34) — about 0.01 better, not established; date filter adopted |
| B8 | PM / PO: priorities | Error budget: allowed stress hours per week turned into asymmetric thresholds by risk hour | no | done (Iter 31) — kept as a reporting view: 5% missed-dry budget needs "water" on ~90% of hours |
| B9 | EM: capacity and cost | Where to spend LLM calls and operator asks; cost–accuracy frontier of all systems (old A6) | no | done (Iter 31) — table in the log; cost per decision negligible for all arms |
| B10 | Whole team by function | Functions that passed B1–B9 combined, vs single agent, at equal call budget, three seeds | yes | queued |

Still queued from the first block: A5 (plan compliance), A13 and A15 (spec layer).

## Third block — new ideas (27 Nov 2026, user: keep it novel; all runs and the validation authorised)

| # | Idea | What is new | LLM? | Status |
|---|---|---|---|---|
| C1-lite | Merge two teams' records as one source of truth (pooling, standardising) | data-level spec conflict | no | done (Iter 32) — pooling makes the model worse |
| C1-full | Agent writes a translation between the two teams' regimes; code gates it on own past days | agent as integrator of sources of truth | yes | done (Iter 36) — rejected: no translation helps; pooling stays harmful |
| C2 | Crop-stage models (rolling window, crop age) — release / milestone layer | — | no | done (Iter 32) — better on one team only, not established |
| C3 | Single-evidence-view agents (P, W, PW); disagreement of independent evidence vs same-evidence seeds as error signal | direct test of the thesis's central idea | yes | done (Iter 34) — strong form not supported; split disagreement no better than the agent's own confidence |
| C4 | Work order: when views disagree, the cheapest observation that would settle it (which reading to re-check) | conflict → targeted work order | yes | queued (after C3) |

Decisions at freezing (27 Nov 2026, after Iter 37): A15 covered by Iters 32 and 36 (merging or translating the two teams' records does not help);
B10 = the calibrated system of the validation (no function beyond calibration, ask policy and the learned model passed its control);
C4 moved to RT2 (needs an operator to carry out the check). Validation hypotheses: `writing/reports/rt1-validation-prereg-2026-11.md`.
