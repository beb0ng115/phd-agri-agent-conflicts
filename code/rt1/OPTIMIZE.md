# RT1 optimisation protocol (supervisor loop, every 30 min)

Goal: move FORWARD to the best advisory system on real AGC cases, logging every step, so that the paper's
ablation can later be read backwards from the log.

## One iteration

1. Read `writing/reports/rt1-optimization-log.md` (current best, what was tried, ideas queue).
2. Check running jobs; if an earlier evaluation is still running, wait for it instead of starting a new one.
3. Pick ONE hypothesis (from the queue or from an error analysis of the current best on the dev subset:
   where is it wrong — which hours, compartment, P/W pattern, near-threshold or clear cases?).
4. Implement it as a NEW named config/variant in `code/rt1/system.py` (never change the behaviour of an
   existing named config; cached calls must stay valid).
5. Evaluate on the DEV subset only:
   `python system.py <ts_dir> spec/agc_irrigation_spec_v0.yaml data/agc2024/rt1_opt run --configs=<name> --subset=dev`
   then `report ... --subset=dev`. Non-LLM ideas (rules, kNN, thresholds) can be evaluated without any LLM call.
6. Append an entry to the log (template below). Keep = better than current best on the primary metric by more than
   noise (>= 0.01) and not worse on missed-dry by more than 0.03. Otherwise reject, but still log it.
7. Update "Current best" and the ideas queue in the log.

## Rules

- **The agent is the centre of the system (user, 26 Nov 2026).** Learned models (gradient boosting, kNN), rules,
  memory, spec and checks are TOOLS or BASELINES around the agent. Every "current best" candidate must be an
  agent system: the agent makes or signs off the final decision and can use any tool. A pure non-LLM model is
  reported as a baseline only.

- **Dev = even day numbers, holdout = odd day numbers.** Never look at holdout during optimisation.
  Holdout is run only when the user asks, or once at a milestone, and logged as such.
- Online protocol stays: thresholds, memory and learned parts use past days only.
- Primary metric: expected cost at d = 0.2 on all scored dev cases (error = 1, asking a person = 0.2).
  Always also report: coverage, balanced accuracy on decided cases, missed-dry, cost on clear cases, LLM calls and USD per decision.
- Budget: at most 3 USD per iteration; stop and tell the user when cumulative spend in the log reaches 80 USD (hard cap 100).
- The Mac sleeps when idle and stalls runs: start every evaluation with `caffeinate -i <command>`.
- One change per iteration. Small runs; no full-data runs unless the user asks.
- Python: `python -I`
  (recreate the venv with pandas, numpy, scikit-learn, tabulate if it is gone).
  ts_dir: `data/agc2024/raw/ts/autonomous_greenhouse_challenge4_timeseries/timeseries`
- Do not commit, do not touch the proposal or slides. Only `code/rt1/`, `data/agc2024/rt1_opt/` and the log.

## Log entry template

```
### Iter N — YYYY-MM-DD HH:MM — <short name>
- Hypothesis:
- Change (config name, what differs from parent <parent config>):
- Dev result: cost d=0.2 = X (parent Y, best Z) · coverage · bal. acc · missed dry · clear-case cost · calls · USD/decision
- Spend this iteration: $ · cumulative: $
- Decision: KEEP / REJECT — why
- What this tells us (one line, for the paper):
- Next idea:
```

## Batch mode (user, 27 Nov 2026) — overrides "nothing left to do"

The user asked to keep running the experiment queue and, when the queue is done, to validate on a larger set,
with the supervisor deciding and handling it.

Each supervisor tick:
1. Read the queue in `writing/reports/rt1-experiment-batch-2026-11-27.md`. Score any finished background run first,
   log it, update the queue table. Then start the next queued item (several in parallel are fine).
2. Order of the remaining work: B5, B7 (score when the runs finish) → B6 (agent-designed features vs a
   random-feature control) → A5, A13, A15 (plan compliance, spec layer) → B10 (functions that passed, combined,
   vs single agent, equal budget, three seeds).
3. Then VALIDATION, in this order, each written down BEFORE it is run (hypotheses, baselines, what counts as support)
   in `writing/reports/rt1-validation-prereg-2026-11.md`:
   a. Phase B on the odd day numbers of AGC, once, frozen configuration, date-filtered memory, three controls
      (rule, learned model, no-agent hourly majority), three seeds for LLM arms. The user's go-ahead was given on
      27 Nov 2026 ("validation luôn"). After it, no further tuning on AGC.
   b. A larger set if one exists: the dataset search agent writes candidates to `data/external_candidates/`.
      A dataset qualifies only if it has an independent ground truth (scale / lysimeter) and at least one other
      sensor path. Finer time steps on AGC (e.g. every 10 minutes) are a robustness check, not new evidence:
      the unit of analysis stays the compartment-day.
4. Budget for the block: stop at 15 USD of new spend and tell the user; commit and push the log after each tick
   that adds an entry (the user asked for the history to be kept in git).
5. Report honestly: controls first, intervals, and say when a result is a null.

## Discovery loop (user, 27 Nov 2026, evening) — current mode

Goal set by the user: keep going until the money is used (about 18 USD from this point), to end with a good
framework; ablation comes later. Pilots are enough; no full runs needed. Supervisor tick every 30 minutes.

Each tick, in this order:
1. Score any finished background run, log it (entry "Pilot Dn" in the optimisation log), update the backlog table in
   `writing/reports/rt1-discovery-backlog.md`, commit and push.
2. Think: what did the last results say about where information or control is missing? Adjust the next pilot.
3. Take the next software-development practice from the backlog. Sources: papers of the LAST TWO YEARS only
   (2025–2026; CORE A* / Scimago Q1 preferred, give venue and rank). For each practice write, before running:
   the question ("can this optimise the farm advisory process?"), the farm analogue as a FUNCTION with a measurable
   output, the control that would make the result believable (no-agent control, placebo, random, seeds, equal budget),
   and the pilot size.
4. Run the pilot small: development days of AGC only, typically 150–250 cases or one planner pass, at most about
   1 USD per pilot. Several pilots in parallel are fine.
5. Stop conditions: new spend since this section was written reaches 18 USD (model-panel validation capped at 5 USD
   of that) → stop, report, and do not start further runs.

Rules that stay: every claim needs its control and an interval or a seed range (seed range on unseen days was 0.028);
AGC has no untouched days left, so everything in this loop is EXPLORATORY and must be labelled so; nothing here can
be called confirmed until it is run on new data. The agent stays the centre of the system. Roles and practices enter
as functions, not personas. Results that are nulls are logged as nulls.

## Record keeping (user, 27 Nov 2026: "log everything, we will trace it back and write the thesis from it")

After every tick that produced anything:
- Log entry in `writing/reports/rt1-optimization-log.md` (hypothesis, change, result with intervals or seed range,
  spend, decision, caveat, and the question the pilot answered).
- New script or new output folder → add a row to `writing/reports/rt1-run-manifest.md`. No inline one-off analyses:
  every analysis that produces a number in the log must be a saved script in `code/rt1/`.
- Refresh the tracked copies: CSV tables into `results/rt1/tables/` (rsync, files below 3 MB) and a new dated
  `results/rt1/llm_calls/llm_calls_snapshot_<date>.tar.gz` when new LLM calls were made (replace the same day's file).
- Literature found by a search agent → saved in `literature/` (venue, rank and how verified, month/year, URL, what was
  read: abstract or full text) before it is used to justify a pilot.
- Commit and push. Never commit the session transcript, `.env`, or personal details (operators are O1/O2).
