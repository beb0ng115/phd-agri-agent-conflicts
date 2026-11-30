# RT1 validation — pre-registration (FROZEN 27 Nov 2026)

Written 27 Nov 2026, before any confirmation run. Frozen and committed on 27 Nov 2026 after Iter 37; nothing below
changes after this commit. Phase A items still open at freezing (Mistral arm of A13) do not enter any hypothesis.
Queue items C4, A15 and B10 were not run as separate experiments: A15 (cross-team transfer of a spec) is covered by
Iters 32 and 36; B10 (combination of the functions that passed) is the calibrated system tested in H1 and H5; C4 (a
targeted work order when views disagree) cannot be scored on recorded data and moves to the work with operators.

## Data

AGC 2024, compartments Trigger and Agrifusion, decision hours 07–17, ODD day numbers only (about 470 scored hours
on about 46 compartment-days). These days were scored once before, for the calibrated systems of Iter 13
(extended test). No experiment of Iters 14–36 has been scored on them. Plans and criteria for these days already
exist (they were generated for every day), so no planner call is needed.

Unit of analysis: the compartment-day. All intervals: day-block bootstrap, 95%, 3,000 resamples.
After this run there is no further tuning on AGC.

## What is confirmed and what is not

Phase A (development days, 36 iterations) produced mostly nulls for the agent as planner, criteria author and
feature designer, and a few positive statements. The confirmation asks whether those statements hold on unseen days.
Each hypothesis names its baseline and what counts as support.

| # | Statement from Phase A | Test on odd days | Counts as support |
|---|---|---|---|
| H1 | Calibration outside the LLM plus an online ask band roughly halves the cost of the raw agent (seen once on these days in the extended test; repeated here as a check of the pipeline, not as new evidence) | cost d = 0.2: raw SYS (own deferral) vs calibrated agent + model tool, band tuned online | difference < 0, interval excludes 0 |
| H2 | Agent-written acceptance criteria add nothing over hour-of-day statistics | whole-flow raw error: Mistral solo backlog (gate 85%, 5 hits) vs no-agent hourly-majority control with the same gate, unsettled hours to SYS | interval of (backlog − control) includes 0 and its upper end is below +0.03 in favour of the control being no worse; the claim "criteria help" would need the interval below 0 |
| H3 | The gate's gain is a base-rate effect | Mistral solo backlog with real vs shuffled outcome labels in the track record | interval of (real − placebo) includes 0 |
| H4 | Under a gate that must beat the base rate by 0.10, the backlog flow does not beat the per-case agent | whole-flow error, gate G1, vs SYS on all hours | interval includes 0 |
| H5 | Kanban: a few well-chosen asks buy a measurable part of the gain | calibrated agent + model, K = 2 asks per compartment-day, reserve policy vs never asking and vs random asking, d = 0.2, person always right | reserve < never asking and reserve < random, both intervals exclude 0 |
| H6 | Disagreement between a probes-only and a water-balance-only agent marks harder hours, but is no better than the two-evidence agent's own confidence | error gap of the PW agent (disagree − agree); ask-policy cost, split signal vs confidence on the same number of hours, d = 0.2 | gap > 0 with interval excluding 0; interval of (split − confidence) includes 0 |
| H7 | The per-case agent's average is stable across seeds | cost d = 0.2 of SYS, seeds 1–3 | range ≤ 0.02 |

Reported next to every row, without a hypothesis attached: the hand rules (probe path, water-balance path, two-path
with deferral), the learned model, error on decided cases, share asked, missed-dry and false-water shares, LLM calls
and USD per decision hour.

## Runs needed

- SYS seeds 2 and 3 on odd days (seed 1 exists): about 1.3 USD.
- VIEW P, W, PW, seeds 1 and 2, on odd days: about 0.35 USD.
- No planner calls; no change to any prompt, threshold, gate or code path used in Phase A. Known flaw kept and
  stated: the cross-team memory of SYS is not date-filtered (Iter 29: immaterial); a date-filtered run of SYS on the
  odd days is added as a sensitivity row, not as a hypothesis.

## Not tested here (stated so that it is not claimed)

- Anything about people: the "ask" step uses a simulated person who is always right.
- Transfer to another site or crop: no public dataset with an independent ground truth and the same sensor paths
  was found (search of 27 Nov 2026; candidates in `data/external_candidates/`).
- The software-process framework as a whole: Phase A did not find a version of it that beats the controls, so there
  is no framework-level hypothesis to confirm. What is confirmed are the audit findings (H2–H4) and two reporting
  views (H5, H6).
