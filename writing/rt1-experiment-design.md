# RT1 Experiment Design (draft v2, 26 Nov 2026)

Status: **draft for discussion with supervisors.** Built on pilot v1 and v2
(`writing/reports/rt1-pilot-2026-11-25.md`). Items marked *[decide]* must be fixed and registered (OSF)
before the confirmatory run.

Order of work: **Part A — finish RT1 on the public AGC 2024 data first. Part B — then our own TTU data:
what it lacks compared with AGC, and what to add.**

RT1 questions:

| RQ | Question | Primary outcome |
|---|---|---|
| RQ1 | Where do the data disagree, and which disagreements lead to wrong advice? | Rate of each disagreement type; error rate of advice with vs without each disagreement |
| RQ2 | Does multi-agent checking help when the error is in data all agents share; does input diversity help more than model diversity? | Balanced accuracy; missed-dry rate; share of cases where all members are wrong |
| RQ3 | Can the advisor tell in advance when its advice is unreliable? | AUROC of each signal for error; risk–coverage; expected cost over a range of asking costs *d* |

---

# Part A — AGC 2024 (public data), the whole dataset

## A1. What the dataset contains (inventory, 26 Nov 2026)

Source: 4th Autonomous Greenhouse Challenge, WUR Bleiswijk, Sep–Nov 2024, dwarf tomato, six compartments, 5-min data. CC BY 4.0, doi 10.4121/fa102772-32db-4b30-bace-12f2016722ce.

| Compartment (team) | Days | Scale (ground truth) | 3 substrate probes | Irrigation + drain log | Role in RT1 |
|---|---|---|---|---|---|
| 3.08 Trigger | 80 | **yes**, 70 days > 80% coverage | yes | yes | RQ1–RQ3, primary |
| 3.03 Agrifusion | 79 | **yes**, 71 days at ~50% coverage (logged every other step) | yes | yes; waters at night | RQ1–RQ3, replication with a different strategy |
| 3.07 IDEAS | 71 | no | yes | yes | RQ1; advice propagation (no accuracy) |
| 3.02 MuGrow | 70 | no | yes | yes | RQ1; advice propagation |
| 3.01 Tomatonuts | 80 | no | yes | yes | RQ1; advice propagation |
| 3.06 Reference | 74 | no | no | yes | climate reference only |
| Shared | — | — | — | outside weather; **weather forecast**; harvest records (destructive harvests 7 Oct, 22 Oct, 5 Nov; final harvest per compartment) | forecast–actual disagreement; crop stage context |

Events to handle: plant spacing (scale drops on 16 and 24 Sep in Trigger, 19 Sep in Agrifusion — days excluded from labels); clock change on 27 Oct (time stamps converted from UTC; alignment of scale and irrigation after the change to be checked *[decide]*).

Expected size: ≈ 57 usable days × 11 decision points in Trigger (≈ 630) and ≈ 60 × 11 in Agrifusion (≈ 660): **≈ 1,300 decision points with ground truth**, plus ≈ 2,400 without ground truth in the other three compartments.

## A2. Ground truth

- Water deficit = max(scale mass over the previous 24 h, same plant-spacing segment) − mass now.
- *Short of water* if deficit ≥ τ. τ is set **per compartment as a share of the typical daily water loss** (so Trigger and Agrifusion are comparable), with τ = 25 g in Trigger as the reference. Sensitivity at ±40%. *[decide with the agronomy supervisor]*
- Label hidden from all agents. The scale weighs one pot; probes may sit in other pots (limitation).

## A3. RQ1 on AGC

- Disagreement catalogue per compartment, with the three-level definition (difference → disagreement → conflict):
  probe vs probe (same type, three per compartment); probe path vs water-balance path; inside vs outside climate; **forecast vs actual** (AGC has forecasts issued at the time).
- Link to errors: error rate of advice at decision points with vs without each disagreement (Trigger, Agrifusion).
- Compare with TTU: AGC has three probes of one type in a heated Dutch greenhouse; TTU has two brands in a tropical net-house.

## A4. RQ2 on AGC

Factors:

| Factor | Levels |
|---|---|
| F1 Agent organisation | single agent; same model ×3 (self-consistency); three agents, majority vote |
| F2 Model diversity | same model ×3 vs three models from three providers |
| F3 Input diversity | all agents see all data vs split along the dependency map (probe path / water-balance path / all) |
| F4 Fault | clean; one probe offset; all probes offset; shared heat artefact; one probe stuck; slow drift on all probes |
| F5 Fault size | 1 and 2 within-window SD |
| F6 Context (ablation) | correct; none; wrong |
| F7 Phrasing (robustness) | A, B |
| F8 Decoding (robustness) | temperature 0 vs 1 where the API allows it |

Baselines without an LLM: always water; logistic rules on probes, on water balance, on both (leave-one-day-out, trained on clean data); a water-balance model (to build).

Lessons from the pilots built into the design: neutral two-option question with an explicit definition (v1 had a strong 'wait' bias); reference values from nearby days (±3 days), not the whole window (v2 showed a global median misleads agents after plant spacing); faults move a probe away from the others (v1 hid a real offset).

## A5. RQ3 on AGC

Signals: agent confidence; agent vote disagreement; probe-vs-probe spread; probe-path vs water-balance-path disagreement; forecast–actual disagreement. Metrics: AUROC for error; AURC; accuracy at 50% and 80% coverage; expected cost (1 − coverage)·d + error rate for d ∈ {0.05, 0.1, 0.2, 0.35, 0.5}.

## A6. Sample size and analysis

Pilot effect sizes: accuracy differences ≈ 0.10; discordant pairs ≈ 0.25. A paired McNemar test (α 0.05, power 0.8) needs ≈ 200 decision points per fault condition; Trigger alone (≈ 630) meets it and Agrifusion replicates it. Main model: mixed-effects logistic regression with a random effect for day (GEE as a check); day-block bootstrap intervals; Holm correction within each family of hypotheses.

## A7. Model panel

Selection criteria: (1) provider diversity (errors correlate within a developer; Kim et al., ICML 2025); (2) reproducibility: pinned or dated IDs, temperature and seed control, JSON mode; (3) **open weights** where possible; (4) valid JSON ≥ 98%, no refusals; (5) cost and latency; (6) reasoning vs non-reasoning recorded.

**Open-weight models are the backbone** for reproducibility: the exact weights can be re-run years later, by reviewers or on edge hardware (RT3). Closed models (Claude, GPT, Gemini) are included for comparison.

| Provider | Model | Open weights | Size | Run where | Reasoning |
|---|---|---|---|---|---|
| Meta | Llama 3.3 70B Instruct | yes | 70B | OpenRouter | no |
| Meta | Llama 3.1 8B Instruct | yes | 8B | **local** (48 GB Mac) or OpenRouter | no |
| Meta | Llama 4 Scout | yes | MoE, 17B active | OpenRouter | no |
| Alibaba | Qwen3-235B-A22B-2507 | yes | MoE, 22B active | OpenRouter | no |
| Alibaba | Qwen3-14B | yes | 14B | **local** or OpenRouter | yes |
| Google | Gemma 3 12B / 27B | yes | 12B / 27B | **local** or OpenRouter | no |
| Mistral | Mistral Small 3.2 24B | yes | 24B | **local** or OpenRouter | no |
| OpenAI | gpt-oss-120b / gpt-oss-20b | yes | 120B / 20B | OpenRouter / **local** | yes |
| DeepSeek | DeepSeek V4 Flash / Pro | yes (family) | large MoE | DeepSeek API | yes |
| Zhipu | GLM-4.7-Flash | yes (family) | — | OpenRouter | yes |
| Anthropic | Claude Haiku / Sonnet / Opus 5.5 | no | — | Claude CLI (no temperature control) | optional |
| OpenAI | GPT-4.1-mini | no | — | OpenRouter | no |
| Google | Gemini 2.5 Flash | no | — | OpenRouter | yes |

**Access status (26 Nov 2026):** Claude via CLI works; DeepSeek API works (deepseek-flash, deepseek-v4-pro); OpenRouter works **with Zero Data Retention (ZDR) enabled at account level** — before ZDR was enabled every request was refused ("Request path cannot be relayed"), probably because the workspace requires ZDR. All OpenRouter runs therefore use ZDR endpoints only; this restricts which providers serve each model (e.g. Claude via AWS, not first-party), so the provider is logged per call and pinned in the confirmatory run, and ZDR is reported in the methods and the data-management plan. The Anthropic SDK key and the OpenAI key return 401.

Hosted open-weight models through OpenRouter can be served by different providers with different quantisation; the provider is pinned per run and logged. Local runs (llama.cpp / MLX on the 48 GB machine) fix the exact weights and quantisation for models up to ~27–32B at 4-bit.

Screening stage S0 (on the pilot points; clean + one shared fault; phrasings A and B; 3 repetitions at temperature 1 and 1 at temperature 0): valid-JSON rate, balanced accuracy, missed-dry rate, share answering 'water', run-to-run agreement, A/B agreement, tokens, cost, latency. Pre-set selection rules: drop models with valid JSON < 98% or balanced accuracy ≤ 0.5 on clean data; keep ≥ 3 providers, ≥ 2 open-weight models, ≥ 1 reasoning and ≥ 1 non-reasoning model.

## A8. Stages for Part A

| Stage | What | Status |
|---|---|---|
| P1 | Pilot v1 (Claude CLI, 24 points) | done |
| P2 | Pilot v2: neutral prompts, references, A/B phrasing, DeepSeek | Claude part done; DeepSeek running |
| S0 | Model screening, open-weight and closed models | next |
| S1 | Build full AGC cases (Trigger + Agrifusion + 3 compartments without scale); fix references, faults, τ; register hypotheses | after S0 |
| S2 | Confirmatory run, all AGC decision points | after S1 |
| S3 | Write P1 (AGC part) | after S2 |

---

# Part B — Our TTU data: what it lacks and what to do

## B1. Comparison with AGC

| Needed for RT1 | AGC 2024 | TTU round 1 (now) | Gap |
|---|---|---|---|
| Ground truth for water | scale on one pot (5 min) | **none** | **critical** |
| Irrigation log (when, how long, how much) | logged shot duration, cumulative per day | **inferred** from moisture jumps; schedule from 7 Nov; no volumes | high |
| Drainage volume and EC | logged | none | medium |
| Several probes of the same type in one compartment | 3 per compartment | 2 RS485 + 3 Mi Flora, **each in a different pot** | high (cannot separate sensor from pot) |
| Two brands in the same pot | no | no | high (our unique angle needs it) |
| Independent substrate temperature | probe temperatures | only the probes' own temperatures | medium |
| Outside weather measured at the site | yes (station) | model only (Open-Meteo) | medium |
| Rain at the site | yes (rain state) | none | medium |
| Forecast stored as issued | yes | reconstructable from Open-Meteo previous runs (day-ahead) | low; log live from now on |
| Indoor air sensor shielded from sun | yes | Mijia unshielded (reads 44–54 °C) | medium |
| Crop records (sowing, transplant, spacing, harvest) | harvest sheets | sowing date only; shade-net change unknown | medium |
| Event / maintenance log (sensor swaps, outages) | partial | none (known: 31 Oct probe replaced, 1 Nov outage) | medium |
| Data dictionary (units, sampling) | `channel_info.json` | none | low, easy |
| Human operators' decisions | no | none yet (2 operators, RT2) | RT2 |
| What TTU has that AGC lacks | — | tropical heat (substrate > 40 °C), two sensor brands, real shared faults, derived channels (N, P, K, salinity = f(EC)), real outages | our contribution |

## B2. What to do (ordered by priority)

| # | Action | Fixes gap | Cost / effort | When |
|---|---|---|---|---|
| 1 | **Load cells** on 3 pots via RS485 weighing transmitters; drainage tray on each scale | ground truth | 3 load cells + transmitters | before next crop (≈ Jan 2027) |
| 2 | **Regroup sensors**: pots A and B each with one RS485 + one Mi Flora; pot C sealed, no plant, both brands (+1 RS485) | same-pot comparison; heat bias measured directly | 1 RS485 probe | at next sowing |
| 3 | **Irrigation log**: record each pulse (time, duration); measure drip flow per emitter once; ideally a flow meter | irrigation volumes | flow meter or one-off calibration | next crop |
| 4 | Independent substrate temperature probes (RS485 type, same bus) | temperature reference | 3 probes | next crop |
| 5 | Rain gauge (RS485 tipping bucket) and shield for the indoor air sensor | site weather, indoor air | small | next crop |
| 6 | Log weather **forecasts as issued** at each decision point; fix and document Open-Meteo coordinates | forecast–actual | software | now |
| 7 | **Event log**: sensor swaps, outages, shade net, fertigation changes, sowing/transplant/harvest dates | context, data cleaning | discipline, a shared sheet | now |
| 8 | Data dictionary (units, sampling, device IDs → pots) | reproducibility | software | now |
| 9 | Node health telemetry (battery, RSSI, uptime, reset reason, Modbus errors) | separate device faults from real change | firmware | next board version |
| 10 | Optional: one pot on a sparser schedule (with TTU's agreement) | enough 'short of water' cases | none | next crop |

## B3. TTU rounds

- **Round 1 (now, exploratory):** RQ1 catalogue (done); advice propagation pilots (done); no accuracy claims.
- **Round 2 (next crop, confirmatory for RT1):** actions 1–8 in place; the AGC-selected panel and prompts are re-run on TTU decision points with load-cell ground truth; hypotheses registered from Part A.
- **Round 3:** live advisory phase with the two operators (RT2, after ethics approval).

## B4. Threats to validity (both parts)

One scale per compartment and one pot weighed; label threshold chosen by the analyst; injected faults may differ from real ones (mitigated by using fault types seen at TTU); model versions change (IDs, dates and outputs logged; open-weight models re-runnable); prompt wording drives decisions (two phrasings and a context ablation); Claude via CLI has no temperature/seed control.
