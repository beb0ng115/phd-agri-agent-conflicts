# Conflicts in human–AI agent systems for agri-food — RT1 pilot

PhD project, RMIT University. Research Theme 1: when sensors, computed tools, an LLM agent and a farmer disagree about irrigation, whom should the system trust, and when should it ask the person?

This repository holds only the code, the data products, the run log and the experiments of the RT1 pilot on public greenhouse data, so that supervisors and reviewers can check and re-run them. Documents and literature notes are kept elsewhere. **All results are exploratory unless marked pre-registered, and nothing here is peer-reviewed.**

## Start here

| If you want… | Open |
|---|---|
| Every experiment: question, control, result, decision | [`results/rt1/rt1-experiments-en.xlsx`](results/rt1/rt1-experiments-en.xlsx) (sheet "Experiment write-ups"; Vietnamese edition `rt1-experiments.xlsx`) |
| The full chronological log (hypothesis, change, result with intervals, spend, decision, caveat) | [`writing/reports/rt1-optimization-log.md`](writing/reports/rt1-optimization-log.md) |
| Where every number comes from (script → output folder) | [`writing/reports/rt1-run-manifest.md`](writing/reports/rt1-run-manifest.md) |
| Every LLM call (prompt where stored, reply, parsed decision, case data, label) | [`results/rt1/llm_calls/`](results/rt1/llm_calls/) — `rt1-llm-calls.xlsx` and `.csv.gz` |
| Each decision hour, interactively | [`code/rt1/explorer/index.html`](code/rt1/explorer/index.html) (download and open in a browser) |

## The idea in brief

An AI advisor on a farm is several parties that make claims — sensors, tools (rules, small models), an LLM agent, the operator — and none can check itself. We treat the advisor as software in production: each software-engineering practice is carried to the farm and tested against a control. What survived is one mechanism, the **Outcome Ledger**: every day a physical measurement (a scale under the pot) scores every party; each party's number is re-read through its track record (logistic calibration); the system acts when the combined probability is far from 0.5 and asks the person when d < p < 1 − d (Chow's rule; d = price of a question, set by the grower). The agent runs the loop but does not keep the score.

## Main results so far (AGC 2024, compartment Trigger)

- Asking by calibrated certainty: cost 0.335 → 0.168 on unseen days (**pre-registered**).
- The agent's own confidence does not tell its right from its wrong answers (AUROC 0.48); the calibrated probability does (0.75).
- The LLM agent decides no better than simple methods (error 0.23, same as a nearest-neighbour vote and a small model; hour-of-day guess 0.34).
- Warm-up: from day 3 of weighing the ledger beats a label-free rule on every day to day 21; from about day 6 it settles at 34–38% fewer errors.
- Label sensitivity: with the threshold fixed at 25 g and swept over 15–35 g, the framework's cost stays at 0.13–0.20, with or without the LLM agent.
- Against published work (An et al., 2026): their conflict gate on our data 0.186 vs our 0.154; our loop on their data loses (accuracy 0.58 vs 0.73).
- Agent design: memory of past cases with real outcomes helps; self-reported confidence, self-decided escalation, role teams and free tool calling harm.

Limits: one public compartment, a "short of water" label defined by us (scale deficit ≥ 25 g below its 24-hour maximum), no operator data yet. The label for the field study will be set with the agronomy supervisor.

## Repository layout

```
code/rt1/        every experiment script (one per log entry; see the manifest), system.py = the advisor and its named configurations
code/rt1/explorer/  static web page to inspect each decision hour
results/rt1/     result tables (CSV), experiment workbooks, per-call export of LLM calls
writing/reports/ run log, manifest, pre-registrations, pilot reports
```

## Re-running

1. Download the public dataset: Autonomous Greenhouse Challenge 2024, 4TU.ResearchData, doi [10.4121/fa102772-32db-4b30-bace-12f2016722ce](https://doi.org/10.4121/fa102772-32db-4b30-bace-12f2016722ce). Put the time series under `data/agc2024/raw/ts/autonomous_greenhouse_challenge4_timeseries/timeseries/`.
2. `pip install -r requirements.txt` (Python 3.12).
3. Each script states its usage in its first lines, e.g. `python code/rt1/learning_curve_daily.py <timeseries_dir> data/agc2024/rt1_opt`. Scripts marked "no LLM" run offline; scripts that call LLMs read API keys from a local `.env` (OpenRouter), which is not part of this repository. Raw call logs are not included; their content is in `results/rt1/llm_calls/`.

## What is not here, on purpose

- Field data from the Tan Tao University net-house pilot (private; its 2,030 LLM calls are left out of the per-call export).
- Draft milestone documents (confirmation of candidature) and slides.
- Documents, figures, literature notes and papers.

## Status and contact

Work in progress (November 2026). Questions and comments are welcome through GitHub issues. No licence has been chosen yet; please ask before reusing.
