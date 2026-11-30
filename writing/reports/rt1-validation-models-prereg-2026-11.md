# RT1 validation across models — pre-registration (FROZEN 27 Nov 2026, before any run)

Requested by the user after the validation of 27 Nov 2026: repeat the confirmation with other models.
This is a replication across models of the SAME hypotheses, not new tuning: no prompt, threshold, gate or code path
changes; the only thing that varies is which LLM plays the agent / planner. Scored on the ODD day numbers of AGC 2024.

## Models (the panel that passed the JSON-validity screen of 26 Nov, plus the two already used)

Mistral Small 3.2 24B (reference, done) · Qwen3-235B · Llama 3.3 70B · Gemma 3 27B · Gemini 2.5 Flash · GPT-4.1-mini.
Order of running: Llama 3.3 70B, Gemma 3 27B, Qwen3-235B, Gemini 2.5 Flash, GPT-4.1-mini. New spend is capped at 12 USD;
models not reached when the cap is hit are reported as "not run".

## System under test (same for every model)

To isolate the model, the agent is the PRIMARY agent alone: the SYS evidence package and harness, one call, no ladder
of other models. Its probability is calibrated outside the LLM (online logistic model per compartment on the agent's
probability, with or without the learned model's probability), ask band tuned online, as in Iters 6 and 13.
For Mistral and Qwen the primary answers already exist (they are the first call of SYS and SYS[qwen]).

## Hypotheses (per model; "holds" = same direction and interval criterion as in the first validation)

| # | Statement | Test |
|---|---|---|
| M1 | Calibration + online ask band lowers the cost of the raw agent | cost d=0.2: raw primary agent (its own escalate flag as "ask") vs calibrated agent + model tool; difference < 0, interval excludes 0 |
| M1b | The agent adds to the learned model | cost d=0.2: calibrated agent + model tool vs calibrated model tool alone; reported with interval; "adds" only if the interval is below 0 |
| M2 | Criteria written by this model as planner add nothing over the no-agent control | backlog (gate 85%, 5 hits) minus no-agent hourly majority, unsettled hours to the Mistral SYS agent as before; interval includes 0 or is above 0 |
| M3 | The gate's gain is a base-rate effect | backlog with real minus shuffled labels; interval includes 0 |
| M5 | Kanban, K = 2 | reserve vs never asking and vs random, both intervals below 0 |
| M6 | Single-view agents | accuracy of P, W, PW; error gap when P and W disagree (interval); split vs confidence as ask rule (interval includes 0) |
| M7 | Seed stability | raw cost d=0.2 of the primary agent, seeds 1–3, range |

Also reported per model: accuracy of the raw primary agent, AUROC of its probability, share of "water" answers, USD and
calls per decision. Summary statement to be made only as a count: on how many of the models each hypothesis holds.

## Runs per new model

Primary agent seed 1 on all 930 scored hours (history for the calibrator); seeds 2 and 3 on the odd days; single-view
agents P, W, PW (seed 1) on the odd days; one plan per compartment-day (Iter 20 planner prompt, temperature 1, seed 1).
