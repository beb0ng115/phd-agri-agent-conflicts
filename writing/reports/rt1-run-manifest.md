# RT1 run manifest — where everything is recorded

Purpose: trace any number in the thesis back to the code, the run and the raw output. Updated 27 Nov 2026.

## Where things live

| What | Where | In git? |
|---|---|---|
| Narrative of every experiment (hypothesis, change, result with intervals, spend, decision, caveat) | `writing/reports/rt1-optimization-log.md` | yes |
| Experiment plans and queues | `writing/reports/rt1-experiment-batch-2026-11-27.md`, `writing/reports/rt1-discovery-backlog.md` | yes |
| Pre-registrations (frozen before the runs) | `writing/reports/rt1-validation-prereg-2026-11.md` (commit e8caa08), `writing/reports/rt1-validation-models-prereg-2026-11.md` (commit 9861719) | yes |
| Protocol of the supervisor | `code/rt1/OPTIMIZE.md` | yes |
| Code of every experiment | `code/rt1/*.py` | yes |
| Result tables (all CSV files below 3 MB) | working copy `data/agc2024/rt1_*/`; tracked copy `results/rt1/tables/` | copy: yes |
| Raw LLM answers with cost (one line per call: key, raw answer, cost; from 27 Nov evening also model and time) | `data/agc2024/rt1_*/**/calls*.jsonl`; compressed snapshot `results/rt1/llm_calls/llm_calls_snapshot_2026-11-27.tar.gz` | snapshot: yes |
| Full prompts of each call | for calls made after 27 Nov 2026 evening: `<calls file>.prompts.jsonl`; for earlier calls the prompt is rebuilt by the code at the commit named below (named configs never change behaviour, by rule) | new: local only (large) |
| Raw greenhouse data | `data/agc2024/raw/` (4TU, doi 10.4121/fa102772-32db-4b30-bace-12f2016722ce) | no (public source) |
| Literature searches | `literature/novelty-check-sprint-framework-2026-11-27.md`, `literature/agentic-se-search-2026-11-27.md`; PDFs in `literature/papers/` (not in git) | notes: yes |

Refreshing the tracked copies: `rsync` of the CSV files into `results/rt1/tables/` and a new `tar.gz` of the call
logs; done by the supervisor when it commits a log entry.

## Experiment → code → output

| Log entry | Script (in `code/rt1/`) | Output folder (under `data/agc2024/`) |
|---|---|---|
| Pilots before the loop (25–26 Nov) | `rq1_catalogue.py`, `agc_cases.py`, `agc_cases_v2.py`, `ttu_cases*.py`, `llm_runner.py`, `analyze.py`, `screen_analyze.py`, `spec_cases.py`, `spec_check.py`, `studio.py`, `pipeline.py`, `realrun.py` | `rt1/`, `rt1_v2/`, `rt1_spec/`, `rt1_studio/`, `rt1_pipeline/`, `rt1_real/`; `data/round1/` for TTU |
| Iter 1 (SYS with memory, baselines) | `system.py` | `rt1_system/` |
| Iter 2 (AI expert) | `expert.py` | `rt1_opt/expert_*.csv` |
| Iters 3, 5, 10 (prompt variants of SYS) | `system.py` configs `SYS + model tool`, `SYS + base rate`, `SYS + team profile` | `rt1_opt/outcomes.csv`, `rt1_opt/calls.jsonl` |
| Iters 4, 6, 7, 8, 9, 11, 13 (orchestrator, calibration, cost ratio, wait-and-look, value of a check, band tuning) | analysis run inline in the session, NOT saved as a script; the calibration and band-tuning logic is re-implemented in `ask_audit.py` and `validation.py` | `rt1_opt/calibration_iter6.csv`, `iter7_cost_ratio.csv`, `iter9_value_of_check.csv`, `iter13_band_tuning.csv` |
| Extended test (first holdout scoring) | `extended.py` | `rt1_ext/` |
| Iters 14–15 (policy as code, CI gate, reviewer) | `policy_ci.py` | `rt1_opt/policy_ci/`, `policy_ci_hb/`, `policy_ci_hbrev/` |
| Iter 16 (agent-designed features) | `feature_ci.py` | `rt1_opt/feature_ci/` |
| Iter 17 (tool-calling agent) | `agentic.py` | `rt1_opt/agentic/` |
| Iters 18–19 (morning plan, retrospective) | `morning_plan.py`, `morning_plan_retro.py` | `rt1_opt/morning_plan/`, `morning_plan_retro/` |
| Iters 20–21 (plan with acceptance criteria, team planning) | `plan_exec.py`, `plan_team.py` | `rt1_opt/plan_exec/`, `plan_team/` |
| Iter 22 (definition-of-done gate) | `dod_gate.py` | `rt1_opt/dod_gate/` |
| Iter 23 (execution agent with plan note) | `exec_agent.py`, config `SYS + sprint plan` | `rt1_opt/exec_agent/` |
| Iters 24–25 (criteria backlog) | `ac_backlog.py` | `rt1_opt/ac_backlog/` |
| Iter 26 (gate audit) | `criteria_audit.py` | `rt1_opt/criteria_audit/` |
| Iter 27 (no-agent control, walk-forward) | `gate_variants.py` | `rt1_opt/gate_variants/` |
| Iter 28 (seeds, sampled plans, third planner, withheld probes) | `system.py` configs `SYS seed2/3`, `SYS - probes`; `plan_sample.py` | `rt1_opt/outcomes.csv`, `plan_samples/`, `gate_variants/batch_a10_a11_dev.csv` |
| Iter 29 (ask audit, leak check) | `ask_audit.py` | `rt1_opt/ask_audit/` |
| Iter 30 (Kanban, definition of ready) | `kanban_wip.py` | `rt1_opt/kanban/` |
| Iter 31 (midday re-plan, criteria conflict, error budget, cost table) | `plan_midday.py`, `block_b.py` | `rt1_opt/plan_midday/`, `block_b/`, `gate_variants/b2_midday_dev.csv` |
| Iter 32 (merging two teams' records, crop-stage models) | `merge_sot.py` | `rt1_opt/merge_sot/` |
| Iter 33 (plan compliance) | analysis inline; table saved | `rt1_opt/exec_agent/a5_plan_compliance_dev.csv` |
| Iter 34 (compact evidence, memory retrieval, single-view agents) | `system.py` configs `SYS compact`, `SYS mem datefilter`, `SYS mem k16 self`, `VIEW *`; `views_analysis.py` | `rt1_opt/outcomes.csv`, `rt1_opt/views/` |
| Iter 35 (random-feature control) | `random_features.py` | `rt1_opt/random_features/` |
| Iter 36 (agent-written translation) | `translate_sot.py` | `rt1_opt/translate_sot/` |
| Iters 37, 37b (spec layer) | `spec_layer.py` | `rt1_opt/spec_layer/` |
| VALIDATION (odd days, 27 Nov) | `validation.py` | `rt1_opt/validation/` |
| Validation across models | `run_model_panel.sh`, `validation_models.py` | `rt1_opt/validation_models/` |
| Pilot D1 (metamorphic testing) | `metamorphic.py` | `rt1_opt/metamorphic/` |
| Pilot D13 (monotone learned model) | `monotone_model.py` | `rt1_opt/monotone/` |
| Pilot D7 (what to ask: value of each observation) | `what_to_ask.py` | `rt1_opt/what_to_ask/` |
| Pilot D10 (error correlation across models) | `error_correlation.py` | `rt1_opt/error_correlation/` |
| Pilot D9 (fault injection, status flag) | `fault_injection.py` | `rt1_opt/fault_injection/` |
| Pilot D8 (active testing) | `active_testing.py` | `rt1_opt/active_testing/` |
| Pilot D14 (construct validity of the label) | `label_validity.py` | `rt1_opt/label_validity/` |
| Pilot D15 (main comparisons per compartment) | `per_compartment.py` | `rt1_opt/per_compartment/` |
| Pilot D16 (Gemini agent on Trigger) | `system.py` configs `PRIM gemini seed*`, `SYS[gemini]` with `ONLY_COMP=trigger`; `trigger_gemini_score.py` | `rt1_opt/trigger_gemini/` |
| Pilot D17 (summarised probes on Trigger) | `system.py` configs `SYS agg probes seed1-3`, `SYS seed2`, `SYS seed3` with `ONLY_COMP=trigger`; `trigger_agg_score.py` | `rt1_opt/trigger_agg/` |
| Pilot D4 (ask when repeated runs split) | `ask_on_split.py` (existing calls of D17) | `rt1_opt/ask_on_split/` |
| Pilot D11 (change-point detection on daily streams) | `change_point.py` (no LLM) | `rt1_opt/change_point/` |
| Pilot D2 (decisions that flip under sensor noise) | `noise_flip.py` (no LLM) | `rt1_opt/noise_flip/` |
| Pilot D3 (burn-rate alerts on the ask band) | `burn_rate.py` (no LLM) | `rt1_opt/burn_rate/` |
| Pilot D12 (stage-wise attribution of errors) | `stage_attribution.py` (no LLM; calls of D17 and `rt1_system`) | `rt1_opt/stage_attribution/` |
| Pilot D6 (large misses as regression cases) | `regression_suite.py` (no LLM) | `rt1_opt/regression_suite/` |
| Pilot D18 (conflict between evidence paths resolved from history) | `conflict_resolver.py` (no LLM) | `rt1_opt/conflict_resolver/` |
| Pilot D19 (created conflicts on Trigger) | `system.py` configs `SYS conflict probe`, `SYS conflict log`; `created_conflicts.py` | `rt1_opt/created_conflicts/` |
| Pilot D20 (ask on a code-visible conflict) | `ask_on_conflict.py` (no LLM; cases of D19) | `rt1_opt/ask_on_conflict/` |
| Pilot D21 (calibrated band vs code rule under the fault) | `calibrated_under_fault.py`, `created_conflicts_lib.py` (no new calls; calls of D19) | `rt1_opt/calibrated_under_fault/` |
| Pilot D22 (look-ahead in probe references; health of the probe index) | `system.py` config `SYS past refs`; `past_refs.py`, `index_health.py` | `rt1_opt/past_refs/` |
| Pilot D23 (repair of the probe index) | `index_repair.py` (no LLM) | `rt1_opt/index_repair/` |
| Pilot D24 (acceptance of a probe on the first 5 days) | `sensor_acceptance.py` (no LLM) | `rt1_opt/sensor_acceptance/` |
| Pilot D25 (scale-free acceptance checks on five compartments) | `sensor_acceptance_all.py` (no LLM) | `rt1_opt/sensor_acceptance/` |
| Pilot D26 (clean baseline on Trigger, three seeds) | `system.py` configs `SYS past refs`, `SYS past refs seed2/3`; `clean_baseline.py` | `rt1_opt/past_refs/` |
| Pilot D27 (SYS without the site's own outcomes) | `system.py` configs `SYS past refs tools only / own memory only / no site labels`; `cold_start.py`, `refs_lib.py` | `rt1_opt/cold_start/` |
| Pilot D28 (nearest-neighbour control on the agent's memory) | `knn_control.py` (no LLM; calls of D22, D26, D27) | `rt1_opt/knn_control/` |
| Pilot D29 (label budget: weighed hours per day) | `label_budget.py` (no LLM) | `rt1_opt/label_budget/` |
| Pilot D30 (label-free agent as a prior for the thinned vote) | `prior_plus_labels.py` (no new calls; calls of D27) | `rt1_opt/prior_plus_labels/` |
| Pilot D31 (decision threshold of the vote and of the model) | `threshold_shift.py` (no LLM) | `rt1_opt/threshold_shift/` |
| Pilot D32 (label-free agent vs label-free code rules) | `system.py` configs `SYS past refs no site labels seed2/3`; `label_free.py` | `rt1_opt/cold_start/` |
| Pilot D33 (which hours to weigh under a label budget) | `which_hours_to_weigh.py` (no LLM) | `rt1_opt/which_hours_to_weigh/` |
| Pilot D34 (audit of the scale label after reading the AGC paper) | `label_audit.py` (no LLM; uses `explorer/data.json`) | `rt1_opt/label_audit/` |
| Pilot D35 (irrigation channel against the AGC paper) | `irrigation_channel_check.py` (no LLM) | `rt1_opt/label_audit/` |
| Pilot D36 (radiation-sum rule in the reference table) | `radiation_rule.py` (no LLM) | `rt1_opt/radiation_rule/` |
| Pilot D37 (warm-up curve of the framework) | `learning_curve.py` (no LLM) | `rt1_opt/learning_curve/` |
| Pilots D38–D39 (textbook aggregation and ask rules; An et al.'s conflict gate on Trigger) | `classical_baselines.py` (no LLM) | `rt1_opt/classical_baselines/` |
| Pilot D40 (FAO-56 water balance of the pot) | `fao56_balance.py` (no LLM) | `rt1_opt/fao56_balance/` |
| Pilot D41 (label threshold 15–35 g) | `label_threshold_sweep.py` (no LLM) | `rt1_opt/label_threshold_sweep/` |
| Pilot D42 (SYS re-run at each threshold; framework with / without SYS) | `tau_sys_rerun.py` (LLM, 2.40 USD), `label_threshold_sweep.py` | `rt1_opt/tau_sys_rerun/`, `rt1_opt/label_threshold_sweep/` |
| Pilot D43 (warm-up curve day by day, 1–21 days) | `learning_curve_daily.py` (no LLM) | `rt1_opt/learning_curve/` |
| Workbook of every experiment (practice → farm translation → control → result → LLM calls → spend) | `build_experiment_workbook.py`, `parse_log.py` | `results/rt1/rt1-experiments.xlsx` (tracked) |
| Certainty numbers compared: agent's stated probability vs calibration by code (table for the user, 29 Nov 2026; no log entry) | `confidence_compare.py` (no LLM) | `rt1_opt/confidence_compare/` |
| External benchmark E1 (An et al. 2026, frozen protocol, one test run) | `an2026_benchmark.py` (stages `val`, `test`); package in `data/external_candidates/an2026_conflict_gate/` (not in git) | `rt1_opt/an2026_benchmark/` |
| Classification metrics of every decider on the Trigger reference table (table for the user, 28 Nov 2026; no log entry) | `metrics_table.py` (no LLM; calls of D22, D26, D27, D32) | `rt1_opt/metrics_table/` |
| Explorer page: every Trigger development hour with what each decider computed, the prompts and the replies (for the user, 28 Nov 2026) | `export_explorer.py` → `code/rt1/explorer/data.json`, `data.js`; page `code/rt1/explorer/index.html` | `code/rt1/explorer/` (tracked) |
| Accuracy and kinds of error per decider (table for the user, 28 Nov 2026; no log entry) | `error_types.py` (no LLM) | `rt1_opt/error_types/` |

## Known gaps in the record (stated so they are not discovered later)

- Seven early analyses (Iters 4, 6, 7, 8, 9, 11, 13) and Iter 33 were run inline and exist as result tables and log
  entries, not as scripts. The full commands are in the session transcript on the author's machine, which is not in
  git because it contains personal details.
- Prompts of calls made before 27 Nov 2026 evening were not stored; they are reproducible from the code.
- DeepSeek calls in the early pilots have no cost recorded (the API did not report it).
- Spend figures before the loop (about 27 USD of Claude CLI pilots, a few USD of OpenRouter) are estimates.
- The first git commit of this work is 903f46a (27 Nov 2026): code changes of 25–27 Nov before it are not versioned
  step by step.
- Found 28 Nov 2026 (Pilot D22): the probe index of Agrifusion is degenerate in every run of this manifest, and the probe references use the 3 days after the decision day (no material effect on Trigger).
