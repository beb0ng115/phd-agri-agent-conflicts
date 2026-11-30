"""English edition of results/rt1/rt1-experiments.xlsx -> results/rt1/rt1-experiments-en.xlsx (for supervisors).

Same sources and the same layout as build_experiment_workbook.py (the Vietnamese edition); only the hand-written
summaries, sheet names, headers and labels are in English. The full-log sheet is the English log verbatim.
Usage: python build_experiment_workbook_en.py
"""
import collections
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

sys.path.insert(0, str(Path(__file__).parent))
import build_experiment_workbook as VI  # noqa: E402
import parse_log as PL  # noqa: E402
import writeups as WU  # noqa: E402

OUT = VI.ROOT / "results" / "rt1" / "rt1-experiments-en.xlsx"
G = {"A": "A. Baselines and deciders", "B": "B. Calibration and asking a person", "C": "C. Sprint process (plans, criteria, retrospectives, specs)",
     "D": "D. Testing and audits", "E": "E. Independence between parties", "F": "F. Data, sensors and labels", "G": "G. Sparse labels and retrieval", "H": "H. Against published work"}
X, PRE, FROZEN = "exploratory", "pre-registered", "frozen beforehand"
KEEP, CONF, PART, NOUP, REJ, CORR, LOST, BASE, ANA, NOTE = ("Keep", "Confirmed", "Partly kept", "Not promoted", "Rejected", "Conclusion corrected", "Lost",
                                                           "Baseline", "Analysis", "Record")
# id: (group, software practice, farm translation, control, main result, decision, note, kind of evidence)
CURATED = {
 "Iter 1": ("A", "Set baselines before optimising", "SYS agent against rules and small models on the same hours", "Two hand rules, logistic, k-NN, gradient boosting (GB)", "Cost d=0.2: GB + ask 0.235; GB 0.285; SYS 0.312", BASE, "SYS beats both rules, loses to the small model", X),
 "Iter 2": ("B", "Escalation to an expert", "A stronger LLM replaces the person on hard hours", "Ask a person (simulated, always right): 0.235", "AI expert wrong on 0.438 of hard hours (GB 0.419); cost 0.280–0.290", REJ, "", X),
 "Iter 3": ("A", "Tool use", "The agent sees the learned model's probability", "SYS 0.312", "0.328; missed dry 0.20 → 0.29", REJ, "", X),
 "Iter 4": ("A", "Orchestrator", "The model decides when sure; the agent handles the middle", "SYS 0.312", "0.261; missed dry 0.20 → 0.31", NOUP, "Better cost but over the missed-dry limit", X),
 "Iter 5": ("A", "Error analysis, then more context", "Base rates per compartment and per hour in the prompt", "SYS 0.312", "0.329; missed dry +0.12", REJ, "", X),
 "Iter 6": ("B", "Post-hoc calibration outside the model", "Online logistic regression on agent and model outputs", "Raw SYS 0.306; GB + ask 0.238", "Calibrated agent + model, with asking: 0.213", KEEP, "Best candidate; later confirmed", X),
 "Iter 7": ("D", "Statistical testing and sensitivity", "Day-block bootstrap; vary the cost ratio missed dry : false watering", "—", "Agent, model and their combination not separable; raw SYS worse at every cost ratio", ANA, "", X),
 "Iter 8": ("A", "Retry later", "Wait 15–30 minutes and look again on hard hours", "Decide now: 0.419 error on hard hours", "After 15 min 0.438; after 30 min 0.486; cost 0.246–0.271 vs 0.235", REJ, "", X),
 "Iter 9": ("B", "Value-of-information analysis", "How accurate must an independent quick check be to pay", "Never ask 0.285; the person decides 0.178", "Check at price 0.05: 90% right → 0.150; 70% right → 0.262", ANA, "", X),
 "Iter 10": ("A", "Per-unit configuration profile", "Each team's irrigation profile in the prompt", "SYS 0.312", "0.297; −0.015 [−0.048, +0.019]", NOUP, "Interval includes 0", X),
 "Iter 11": ("B", "Profile + calibration", "Team profile plus calibration outside the LLM", "Iter 6 (0.213)", "No better than Iter 6", REJ, "", X),
 "Iter 12": ("D", "Documentation (ablation table)", "Summary table of every component tried", "—", "No experiment run", NOTE, "", X),
 "Iter 13": ("B", "Online tuning of an operating parameter", "Width of the ask band re-chosen daily from the price of a question", "Fixed band 0.35–0.65: 0.216", "d=0.2: 0.169 (asks 55%); d=0.35: no gain", KEEP, "", X),
 "Extended test": ("B", "Test on held-out data", "First scoring on odd days, two main agents (Mistral, Qwen)", "Raw SYS 0.335 (Mistral), 0.374 (Qwen)", "Calibrated + ask: 0.168–0.184 (Mistral); 0.184–0.204 (Qwen)", CONF, "First scoring of odd days", X),
 "Iter 14": ("C", "Policy as code + CI", "The agent writes irrigation rules as code; automated tests gate the release", "Learned model: AUROC 0.794, cost 0.204", "Agent's rules: AUROC 0.735–0.736; cost 0.178–0.188", REJ, "Kept as a cheap, readable variant", X),
 "Iter 15": ("C", "Code review + held-out gate", "A second agent reviews the rules; the gate scores on days the author has not seen", "Iter 14", "AUROC 0.70–0.74 vs 0.79 for the model", REJ, "", X),
 "Iter 16": ("C", "Agent designs, code estimates (feature CI)", "The agent proposes features; code fits them; release gate", "Model without the agent's features", "Best 0.165; not separated from 0.169", NOUP, "Further downgraded by Iter 35", X),
 "Iter 17": ("C", "Full agentic loop (tool calls on demand)", "The agent queries data, runs rules and the model itself", "SYS: AUROC 0.774, cost 0.181", "AUROC 0.707; cost 0.206", REJ, "", X),
 "Iter 18": ("C", "Plan first", "Morning plan for every hour; check when reality departs from it", "Hourly median table, no agent: AUROC 0.766", "Agent's plan: AUROC 0.751–0.774", REJ, "", X),
 "Iter 19": ("C", "Daily retrospective kept as memory", "End-of-day lessons fed into the next day's plan", "Plan without retrospective: Brier 0.225", "Brier 0.224; −0.0008 [−0.0030, +0.0006]", REJ, "", X),
 "Iter 20": ("C", "Acceptance criteria + separate execution flow", "One code-checkable criterion per hour; pass → follow the plan, fail → call the agent", "SYS 0.325; statistical criteria without an agent 0.336", "The plan settles 30–41% of hours; whole flow 0.305–0.316", NOUP, "No interval", X),
 "Iter 21": ("C", "Team sprint planning", "Three agent roles (agronomist → engineer → QA) plan the day", "One planning agent: 0.235 error on settled hours", "Team settles 41–52% of hours but errs on 0.351; whole flow 0.355 vs 0.305", REJ, "", X),
 "Iter 22": ("C", "Definition of Done (release gate)", "A criterion is used only if it passed ≥ 3 times and was right ≥ 85% in the past", "No gate: 0.24–0.35 error on settled hours", "Gate: 0.13–0.23; coverage 30–52% → 12–16%", PART, "Iters 26–27 show the gain is a base-rate effect", X),
 "Iter 23": ("C", "Execution agent aware of the plan", "Plan note and failed criteria in each hourly prompt", "SYS 0.181; Iter 13: 0.169", "0.185; with the model 0.178 (+0.008 [−0.011, +0.026])", REJ, "", X),
 "Iter 24": ("C", "Sprint review in code: backlog with a track record", "Criteria accumulated over days with their hit record", "SYS on all hours 0.325", "Mistral 0.281; −0.044 [−0.071, −0.019]", CORR, "Kept at first; withdrawn after Iters 26–27", X),
 "Iter 25": ("C", "Backlog inside the calibrated system", "Backlog added to the main cost metric", "Iter 13: 0.169", "Adds nothing at d=0.2", NOUP, "", X),
 "Iter 26": ("D", "Placebo audit and mutation testing", "Shuffle labels in the criteria's track record; mutate constants in the criteria", "Original gate −0.044", "Shuffled labels: −0.033 [−0.048, −0.017]", CORR, "The gate's gain is mostly a base-rate effect", X),
 "Iter 27": ("D", "No-agent control; incremental evaluation", "Replace the agent's criteria by an hourly majority", "Agent's backlog 0.281", "No agent: 0.285", CORR, "Agent-written criteria add nothing", X),
 "Iter 28": ("D", "Seed stability; sample many, pick one", "SYS seeds 1–3; several plans; probes removed", "—", "Cost 0.312 / 0.318 / 0.311; 22% of cases change between seeds; without probes 0.339", ANA, "Sampling many plans: rejected", X),
 "Iter 29": ("D", "Prompt-leak check; audit of the ask decision", "Does the prompt leak the label; what if the person is right only q% of the time", "Never ask 0.290", "Person right 100%: 0.169; 90%: 0.236; 80%: 0.282. 42% of questions fall where the system would be wrong", KEEP, "Limit of the ask result", X),
 "Iter 30": ("B", "Kanban: work-in-progress limit", "The operator takes K questions a day; slots kept for the least certain hours", "K=2: first come 0.261; random 0.284; never ask 0.287", "K=2, reserved: 0.244", KEEP, "Confirmed as H5", X),
 "Iter 31": ("C", "Shorter sprint; error budget", "Re-plan at 12:00; threshold from a budget of missed dry hours", "Morning plan 0.327 (Mistral), 0.319 (Qwen); no agent 0.307", "Midday plan 0.323 (Mistral), 0.335 (Qwen)", REJ, "Error budget kept as a reporting device", X),
 "Iter 32": ("F", "Merging sources of truth", "Merge the two teams' records; models by crop stage", "Own data only: 0.286", "Raw merge 0.311 (+0.025 [−0.018, …])", REJ, "", X),
 "Iter 33": ("C", "Plan-compliance check", "Does the agent follow the plan note", "No note: agrees 68.4%", "With note: 77.2% (when the criterion passes)", ANA, "Explains the null result of Iter 23", X),
 "Iter 34": ("E", "Agent interface; retrieval design; single-evidence agents", "Compact evidence package; memory filtered by date or 16 cases; agent sees only one evidence path", "SYS three seeds 0.311–0.318", "Compact 0.342; memory 0.302–0.305", PART, "Compact: rejected; memory: not established", X),
 "Iter 35": ("D", "Random-feature control", "Replace the agent's features by random ones through the same gate", "Random: 0.261–0.298", "Agent's features: 0.279–0.290", CORR, "Downgrades Iter 16", X),
 "Iter 36": ("F", "Translating between sources of truth", "The agent writes a conversion between the two teams' irrigation", "Own data only", "Every translation +0.015 to +0.028 (worse)", REJ, "", X),
 "Iter 37": ("C", "Spec-driven development", "Season specification → daily plan (Gemini)", "No spec 0.288; dummy document 0.290; no agent 0.285", "With spec: 0.301", REJ, "", X),
 "VALIDATION": ("B", "Pre-register, score once", "Seven hypotheses H1–H7 on odd days", "Raw SYS 0.335", "H1: 0.168, −0.167 [−0.234, −0.103]. H2–H5 supported; H6 partly; H7 not supported", CONF, "Pools Agrifusion too", PRE),
 "Iter 37b": ("C", "Spec-driven development, Mistral arm", "As Iter 37, with Mistral", "No agent 0.285", "With spec: 0.279", REJ, "Fails the base-rate gate", X),
 "Pilot D1": ("D", "Metamorphic testing", "Change readings in a known direction; count the agent's violations", "Agent's stated confidence", "Violations 17% / 17% / 42%; do not predict errors", REJ, "", X),
 "Pilot D13": ("A", "Invariant constraints", "Force the model to be monotone as physics says", "Unconstrained model 0.279", "0.294–0.309", REJ, "", X),
 "Pilot D7": ("B", "Value of each extra input", "Which channel is worth asking for", "All three channels", "Probes only ≈ all three channels", REJ, "", X),
 "VALIDATION ACROSS MODELS": ("E", "Replication across vendors", "Six LLMs as main agent, odd days", "Learned model: accuracy 0.737", "Calibration helps 6/6; the agent adds to the model 0/6; raw accuracy 0.59–0.66", CONF, "Replication, not new data", PRE),
 "Pilot D10": ("E", "N-version diversity", "Do six LLMs err on the same hours", "If independent: 0.2%", "Wrong together 15.5%; P(wrong | another wrong) 0.75 vs base 0.35", KEEP, "Finding", X),
 "Pilot D9": ("D", "Fault injection; mandatory status flags", "Stuck and offset probes; stuck irrigation log", "Code checks: catch stuck faults 100%", "The agent notices 1–18%", KEEP, "Keep the code checks", X),
 "Pilot D8": ("D", "Active test selection", "Which hours to weigh to estimate the system's error", "Random: 40 weighings ≈ ±0.05", "Surrogate-guided selection: worse than random", REJ, "", X),
 "Pilot D14": ("F", "Validity of the oracle", "Can the label be learned beyond the hour of day", "Hour-of-day null", "Trigger: yes, at every threshold; Agrifusion: no", KEEP, "", X),
 "Pilot D15": ("F", "Results read per unit", "Main comparisons split by compartment", "Trigger: null 0.364 / 0.374; model 0.257 / 0.290", "Trigger: SYS 0.229 / 0.243", KEEP, "Corrects the pooled reading", X),
 "Pilot D16": ("A", "Change the main model", "Gemini as main agent on Trigger", "SYS (Mistral) 0.215", "0.219–0.233", REJ, "", X),
 "Pilot D17": ("A", "Input normalisation", "Three probes summarised as mean / low / high", "SYS three seeds 0.229", "0.244; +0.015 [−0.004, +0.032]", REJ, "", X),
 "Pilot D4": ("B", "Ask when samples disagree", "Ask a person when three runs disagree", "Random 0.222; calibrated 0.175; agent's stated probability 0.251", "0.188", PART, "Keep the finding, drop the mechanism (3× the calls)", X),
 "Pilot D11": ("D", "Degradation detection (change-point)", "Catch sensor drift from the reading series", "±3 sd band: catches 55% of 2-sd steps", "41%; 2–3 days late", REJ, "", X),
 "Pilot D2": ("D", "Flaky-test detection", "Does the decision flip under sensor noise", "Margin |p − 0.5|: 0.211", "0.213–0.230", REJ, "Kept as a robustness indicator", X),
 "Pilot D3": ("B", "Error budget with burn-rate alerts (SRE)", "Widen the ask band when recent days' error rises", "Fixed band: 0.1692", "0/18 configurations win; day-to-day error correlation −0.01", REJ, "", X),
 "Pilot D12": ("D", "Blame by stage", "Is an error due to evidence, conflict handling or the decider", "\"Always blame the sensor\"", "63–70% of agent errors on hours where both paths are wrong; agent errs on 0.06 when both are right", KEEP, "Diagnostic table", X),
 "Pilot D6": ("D", "Postmortem → regression test", "Large errors become cases that must pass", "Random weights 0.235; daily release 0.285", "Error-case weights 0.231; release gate 0.301", REJ, "", X),
 "Pilot D18": ("E", "Resolve conflicts by past winner", "When the two evidence paths conflict, follow the one that was right before", "Agent 0.435", "0.48–0.52; only 23 hours", REJ, "", X),
 "Pilot D19": ("D", "Fault injection that creates conflicts", "Offset the probes on hours where the two paths agree", "Same hours, no fault: 0.194", "0.419; asking 5.5% → 1.8%", KEEP, "Bench of 217 cases", X),
 "Pilot D20": ("B", "Escalation by a rule written in code", "Ask when the two paths conflict or the agent disagrees with the model", "Never ask 0.215", "0.166 (asks 26%); no gain at d=0.35", CORR, "D21: no better than the calibrated band", X),
 "Pilot D21": ("B", "Two policies under injected faults", "Calibrated band vs code rule, 0 / 10 / 30% of hours faulted", "Code rule 0.172 / 0.175 / 0.180", "Calibrated band 0.154 / 0.163 / 0.179", KEEP, "Keep the calibrated band", X),
 "Pilot D22": ("F", "Code audit: look-ahead, value ranges", "Probe references used later days; is the index valid", "Original run", "Trigger unchanged (0.215 → 0.227); Agrifusion index degenerate on 10% of hours", KEEP, "Pipeline fixed", X),
 "Pilot D23": ("F", "Fix, then re-test", "New probe index: past only, weak probes dropped", "Hour-of-day null 0.363 (Agrifusion)", "Agrifusion still 0.392–0.500", KEEP, "Keep the new index; the index bug was not the cause", X),
 "Pilot D24": ("F", "Definition of Ready: acceptance test for a data source", "Accept each probe on the first 5 days", "Each probe's later behaviour", "Correlation with the scale: Trigger 0.91–0.92; Agrifusion 0.13–0.36", KEEP, "", X),
 "Pilot D25": ("F", "Acceptance tests across units", "Scale-free checks on 5 compartments", "Trigger and Agrifusion (answer known)", "9/15 probes pass; 2/5 compartments pass all three", PART, "Keep the entry gate; not a substitute for the scale", X),
 "Pilot D26": ("A", "Clean baseline, three seeds", "SYS on Trigger with the repaired index", "Model 0.235; null 0.344", "SYS 0.231 (0.227 / 0.231 / 0.235)", BASE, "", X),
 "Pilot D27": ("A", "Ablation: remove one component at a time", "Remove tool thresholds; remove memory of past cases", "Full SYS 0.231", "Memory only 0.227; tools only 0.291; nothing from the scale 0.300", CORR, "\"Cold start\" reading withdrawn", X),
 "Pilot D28": ("A", "Minimal control without an LLM", "Nearest-neighbour vote over the agent's own memory", "Agent 0.227", "k=4: 0.231; k=8: 0.235; k=16: 0.287", KEEP, "The LLM adds nothing to the decision", X),
 "Pilot D29": ("G", "Labelled-data budget", "Weigh only m hours a day", "Weigh every hour: 0.231", "m = 0.25 / 1 / 2 / 3 / 5: 0.424 / 0.305 / 0.279 / 0.260 / 0.245", KEEP, "", X),
 "Pilot D30": ("G", "Default value, then learn", "The label-free agent's decision counts as 2 extra votes", "Vote alone 0.424 / 0.305 / 0.260 / 0.231", "0.305 / 0.285 / 0.256 / 0.211 (m = 0.25 / 1 / 3 / all hours)", KEEP, "No-regret rule; a placebo prior is nearly as good from m = 2", X),
 "Pilot D31": ("G", "Re-check a good-looking result", "Is 0.211 a threshold shift", "Threshold 0.5: k-NN 0.235; model 0.235", "Lower threshold: k-NN 0.211; model 0.202", CORR, "0.211 is a threshold effect", X),
 "Pilot D32": ("A", "Label-free control", "Label-free agent vs label-free rule", "Rule index < 0.5: 0.283", "Label-free agent, three seeds: 0.289", CORR, "The agent is no better than a one-line rule", X),
 "Pilot D33": ("G", "Test selection", "Which hours to weigh", "Random 0.302 / 0.277 / 0.262 (m = 1 / 2 / 3)", "Fixed hours 0.287 / 0.247 / 0.259; weigh when unsure 0.413", PART, "Reject smart selection; keep fixed hours", X),
 "Pilot D34": ("F", "Read the primary source to check assumptions", "Is the scale label the AGC's ground truth", "Reference table on all hours", "Label is ours; without 4 low-irrigation days: −0.056 to −0.061, interval includes 0", CORR, "", X),
 "Pilot D35": ("F", "Check the data against its documentation", "Is the irrigation-minutes channel water into the weighed pot", "Numbers in the paper", "Channel × 20 mL = 1.6–2.3× the paper's figure; 34% of shots raise the scale by ≥ 8 g", KEEP, "Recorded as a limit", X),
 "External benchmark E1": ("H", "Published benchmark, protocol frozen beforehand", "Our loop on the data of An et al. (2026)", "Paper: accuracy 0.7258; cost 0.2565 (d=0.35)", "Ours: 0.5806; 0.3145", LOST, "One attempt, frozen beforehand", FROZEN),
 "Pilot D36": ("A", "Baseline from professional practice", "Radiation-sum rule of commercial greenhouses", "Hour-of-day null 0.344", "0.538; with a gap condition: 0.336", REJ, "Rejected for this label; label does not match practice", X),
 "Pilot D37": ("G", "Warm-up curve", "Deciders given only the last n days of weighed outcomes, same test hours", "Label-free rule 0.305", "1 day 0.293; 2 days 0.213; 3 days 0.178; whole season 0.241", KEEP, "Ledger should keep 1–3 weeks; in week one the band asks every hour", X),
 "Pilot D38": ("B", "Textbook algorithms for the ask layer", "Hedge, mean, Chow's rule, conformal, learning to defer on the same four numbers", "Ours 0.154 / 0.189 (d=0.2 / 0.35)", "Chow's rule 0.156 / 0.189; Hedge 0.184–0.196; mean 0.193", KEEP, "The ask band is not a contribution; logistic calibration is what matters", X),
 "Pilot D39": ("H", "Published method on our data", "Conflict gate of An et al. (2026), ported to Trigger", "Ours 0.154 / 0.189", "Theirs 0.186 / 0.241; +0.032 [+0.001, +0.064]", KEEP, "Our port, not their code verbatim", X),
 "Pilot D41": ("F", "Sensitivity analysis of the label", "Label threshold 15–35 g, every decider re-scored", "Threshold 25 g", "k-NN beats the clock at 22–35 g; framework cost 0.14–0.20 at every threshold", KEEP, "SYS only re-scored (memory labelled at 25 g)", X),
 "Pilot D42": ("F", "Remove the bias of the sensitivity test", "SYS re-run with the label at each threshold; framework with and without SYS", "D41", "Re-run SYS 0.22–0.26; framework the same with or without SYS (±0.012)", KEEP, "2.40 USD", X),
 "Pilot D43": ("G", "Warm-up curve day by day", "1 to 21 days of weighed outcomes, same test hours", "Label-free rule 0.305", "Separated from day 3 on every day to 21; plateau from day 6 at 34–38% fewer errors", KEEP, "In week one the model is over-confident and asks too little", X),
 "Pilot D40": ("A", "Standard agronomic baseline", "FAO-56 water balance of the pot, calibrated on the scale", "Hour-of-day null 0.344", "0.344; ET since last shot or long gap: 0.271", REJ, "The balance explains 4% of hourly weight change", X),
}
FILL = {KEEP: "D9EAD3", CONF: "B6D7A8", PART: "FFF2CC", NOUP: "F3F3F3", REJ: "F4CCCC", CORR: "FCE5CD", LOST: "EA9999", BASE: "D0E0E3", ANA: "EDEDED", NOTE: "EDEDED"}
OWNER = {"Trước vòng lặp (pilot 25–26/11)": "Before the loop (pilots 25–26 Nov)", "Iter 2–13 (khác)": "Iter 2–13 (other)", "(chưa gán)": "(unassigned)"}
CFG = {"(theo từng ca)": "(per case)", "(không có khoá)": "(no key)"}
PRE_LOOP = OWNER["Trước vòng lặp (pilot 25–26/11)"]


def calls_en():
    rows = []
    for r in VI.call_rows():
        r = list(r)
        r[0] = OWNER.get(r[0], r[0])
        r[2] = CFG.get(r[2], r[2])
        r[6] = "not in the log (see script)" if r[6].startswith("không ghi") else r[6]
        r[7] = "yes" if r[7] == "có" else "no (rebuilt from code)"
        rows.append(r)
    return rows


def main():
    E = PL.entries()
    calls = calls_en()
    wb = Workbook()
    wb.remove(wb.active)
    S, L = "'Practice → Result'", "'LLM calls'"

    ws = wb.create_sheet("Read me")
    lines = [
        ("RT1 – every experiment: software practice → farm translation → control → result", True),
        ("Data: Autonomous Greenhouse Challenge 2024 (public); decision hours 07–17 h; the label \"short of water\" is defined by us from the scale (provisional threshold 25 g below the 24-hour maximum).", False),
        ("Sheet \"Practice → Result\": one row per experiment. Summaries are hand-written; the number of LLM calls is a formula over sheet \"LLM calls\".", False),
        ("Sheet \"Full log\": extracted automatically from writing/reports/rt1-optimization-log.md, verbatim: question, change, result, spend, decision, caveat.", False),
        ("Sheet \"LLM calls\": counted automatically from the log files (one log line = one prompt sent): calls, distinct cases, USD, model, whether the full prompt is stored.", False),
        ("Sheets \"Conflict map\" and \"Agent anatomy\": the two rulebooks of the framework (who settles which conflict; which agent design patterns help, add nothing or harm).", False),
        ("Sheet \"Summary\": totals computed by formulas.", False),
        ("Per-call detail (one row per LLM call with prompt, reply and case data): rt1-llm-calls.xlsx / .csv.gz, built by code/rt1/export_llm_calls.py.", False),
        ("Reading the numbers: unless stated, a number is an error rate or a cost (errors + d × share of hours asked, d = 0.2), lower is better; [a, b] is a 95% day-block bootstrap interval.", False),
        ("Kind of evidence: \"pre-registered\" = hypothesis frozen beforehand and scored once on unused days; \"exploratory\" = on development days, for generating hypotheses only.", False),
        ("Limits: one public dataset; from Pilot D14 on only compartment Trigger is treated as valid; many early results pool Agrifusion. See the Note column and the \"Conclusion corrected\" rows.", False),
        ("Spend: the USD column is taken from the log's Spend lines. The USD total in \"LLM calls\" is larger because it includes the pilots before the loop and some calls reused (cached) across experiments.", False),
        ("Rebuild: python code/rt1/build_experiment_workbook_en.py (Vietnamese edition: build_experiment_workbook.py).", False),
    ]
    for i, (t, b) in enumerate(lines, 1):
        c = ws.cell(row=i, column=1, value=t)
        c.font = Font(name="Arial", size=12 if b else 10, bold=b)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 150

    n_calls = len(calls) + 1
    rows = []
    for i, r in enumerate(E, 2):
        cu = CURATED.get(r["id"]) or ("?", "", "", "", "", "", "no summary yet", "")
        rows.append([i - 1, r["id"], r["date"], G.get(cu[0], cu[0]), cu[1], cu[2], cu[3], cu[4], cu[5], cu[6], cu[7],
                     f"=SUMIFS({L}!$D$2:$D${n_calls},{L}!$A$2:$A${n_calls},B{i})", VI.spend_of(r), r["title"]])
    hdr = ["No.", "Experiment ID", "Date", "Group", "Software practice / source of the idea", "Farm translation", "Control (and its number)", "Main result",
           "Decision", "Note", "Kind of evidence", "LLM calls (prompts sent)", "USD (from the log)", "Title in the log"]
    ws2 = VI.sheet(wb, "Practice → Result", hdr, rows, [5, 16, 11, 26, 34, 44, 40, 52, 15, 36, 14, 14, 11, 50], freeze="C2")
    for row in ws2.iter_rows(min_row=2):
        if row[8].value in FILL:
            row[8].fill = PatternFill("solid", fgColor=FILL[row[8].value])
        row[11].number_format = "#,##0"
        row[12].number_format = "0.00"

    rows = []
    for r in E:
        rows.append([r["id"], r["date"], r["title"], VI.field(r, "Why", "Question", "Hypothes", "Idea from", "Source", "Requested", "No hypothesis", "Block plan", "Plan for", "User directi"),
                     VI.field(r, "Control", "Farm analogue"), VI.field(r, "Change", "Protocol", "Second prima"),
                     VI.field(r, "Result", "Dev result", "Results per", "Our result", "Published numbers", "Reference ro", "What stands", "What does no", "What the paper"),
                     VI.field(r, "Spend"), VI.field(r, "Decision", "Verdict"), VI.field(r, "Thinking", "What this te", "Reading the", "Consequence"), VI.field(r, "Caveat", "Limits", "Note")])
        if not rows[-1][6] and not rows[-1][8]:
            rows[-1][6] = (r["text"].split("\n", 1)[1] if "\n" in r["text"] else "")[:6000]
    hdr = ["ID", "Date", "Title", "Question / hypothesis", "Control", "Change (what was run)", "Result", "Spend", "Decision", "What it tells us", "Caveat"]
    VI.sheet(wb, "Full log", hdr, [[(v[:32000] if isinstance(v, str) else v) for v in r] for r in rows], [16, 11, 40, 60, 40, 70, 90, 28, 70, 80, 60], freeze="D2")

    hdr = ["Experiment ID", "Log file (under data/agc2024/)", "Configuration / group in the key", "Calls (prompts)", "Distinct cases", "USD", "Model (if logged)", "Full prompt stored?"]
    ws4 = VI.sheet(wb, "LLM calls", hdr, calls, [30, 52, 40, 14, 12, 10, 60, 26])
    for row in ws4.iter_rows(min_row=2):
        row[3].number_format = "#,##0"
        row[5].number_format = "0.000"

    rows = [
        ["One sensor against another", "Machine", "No majority; score each against the scale, drop those that do not follow it", "Correlation with the scale 0.91–0.92 vs 0.13–0.36", "Pilot D24"],
        ["Channels that \"agree\" because they derive from one measurement", "Machine", "Count them once", "N, P, K are functions of EC (r ≥ 0.997)", "TTU data"],
        ["Repeated runs of the agent disagree", "Machine", "Already inside the certainty computed by code", "No better than the model's margin", "Pilots D2, D4"],
        ["Agent disagrees with the site-trained model", "Machine detects, person decides", "A signal to ask the person", "Cost 0.215 → 0.173", "Pilot D20"],
        ["The two evidence paths conflict", "Person (the machine cannot yet)", "Hand to the person with the evidence", "Agent 0.435 vs 0.478; only 23 hours", "Pilots D12, D18"],
        ["All evidence agrees and is wrong", "Person (observation from outside the system)", "No party inside the system can know", "63–70% of the agent's errors", "Pilot D12"],
        ["Missed dry vs false watering; price of a question", "Person (the grower's right)", "The grower sets the cost ratio; the threshold follows from it", "Missed dry 13% → 4%, false watering 10% → 17%", "Pilot D31"],
        ["Operator disagrees with the advice", "Unknown", "Research Theme 2", "No data yet", "—"],
        ["NOT ADMITTED AS EVIDENCE: the agent's stated confidence", "Dropped", "Replaced by certainty computed by code", "AUROC 0.48", "confidence_compare"],
        ["NOT ADMITTED AS EVIDENCE: majority among LLMs", "Dropped", "A second opinion must come from an independent source", "Wrong together 15.5% vs 0.2%", "Pilot D10"],
        ["NOT ADMITTED AS EVIDENCE: criteria, plans, lessons written by the agent", "Dropped", "—", "0.281 vs 0.285 without an agent", "Iters 26–27"],
        ["NOT ADMITTED AS EVIDENCE: which side won past conflicts", "Dropped", "—", "0.48–0.52", "Pilot D18"],
    ]
    VI.sheet(wb, "Conflict map", ["Conflict", "Settled by", "How", "Evidence (pilot, exploratory)", "Experiment"], rows, [52, 28, 50, 46, 22])
    rows = [
        ["Helps", "Retrieval memory of past cases with real outcomes", "8 most similar past hours of the same compartment, with the scale outcome", "Without memory: 0.227 → 0.300; +0.069 [+0.017, +0.123]", "Full SYS", "Pilot D27"],
        ["Helps", "Human in the loop, triggered by code", "Code computes certainty and decides when to hand over", "0.335 → 0.168 (pre-registered)", "Raw SYS", "VALIDATION"],
        ["Helps", "Calibration of the agent's outputs from outside", "Online logistic regression (stacking); beats Hedge and plain mixtures by 0.03–0.06", "AUROC for knowing when it is wrong: 0.48 → 0.75", "The agent's stated number", "confidence_compare, Pilot D38"],
        ["Helps", "Full evidence package built by code", "3-hour table of readings instead of a one-line summary", "Summary: 0.342 vs 0.311–0.318", "SYS three seeds", "Iter 34"],
        ["No effect", "Plan first", "Morning plan for every hour", "No better than an hourly median table", "No agent", "Iter 18"],
        ["No effect", "Reflection, retrospective", "End-of-day lessons fed to the next day", "−0.0008 [−0.0030, +0.0006]", "No retrospective", "Iter 19"],
        ["No effect", "Acceptance criteria, release gate", "The agent writes criteria, code gates them", "0.281 vs 0.285", "No agent", "Iters 24, 26, 27"],
        ["No effect", "Specification layer (spec-driven)", "Season specification → daily plan", "0.301 vs 0.285", "No agent; dummy document 0.290", "Iter 37"],
        ["No effect", "Tools returning rule verdicts", "Verdicts of the two evidence paths in the prompt", "0.231 vs 0.227 with memory only", "Memory only", "Pilot D27"],
        ["No effect", "Multi-model ladder, cross-vendor vote", "Mistral, then Qwen and Gemini", "The agent adds to the model for 0/6 vendors", "Learned model", "VALIDATION ACROSS MODELS"],
        ["No effect", "Self-consistency (several seeds)", "Three runs, ask when they disagree", "0.188 vs 0.175 for calibration; 3× the calls", "Calibration", "Pilot D4"],
        ["No effect", "Another base model", "Six models, five vendors", "Raw accuracy 0.59–0.66", "—", "VALIDATION ACROSS MODELS"],
        ["No effect", "Memory from another site", "Cases of the other compartment", "Removing it changes nothing (0.227 vs 0.231)", "Full SYS", "Pilot D27"],
        ["No effect", "Agent writes rule code; agent designs features", "Policy as code; feature CI", "AUROC 0.735 vs 0.794; equal to random features", "Learned model", "Iters 14, 16, 35"],
        ["No effect", "A learned ask band (vs a textbook rule)", "Band width chosen daily by cost", "Chow's rule with no tuning: 0.156 vs 0.154", "Chow's rule", "Pilot D38"],
        ["Harmful", "The agent rates its own confidence", "The agent's stated probability decides when to ask", "0.350 vs 0.155; +0.196 [+0.127, +0.262]", "Certainty computed by code", "confidence_compare"],
        ["Harmful", "The agent decides when to escalate", "Self-deferral rule inside the agent", "Equal to never asking; under a probe fault it asks less, 5.5% → 1.8%", "Never ask", "Pilots D19, D20"],
        ["Harmful", "An expert agent in place of the person", "A stronger LLM handles hard hours", "Wrong 0.438; cost 0.280–0.290 vs 0.235", "Ask a person (simulated)", "Iter 2"],
        ["Harmful", "Autonomous tool calling", "The agent queries data and runs the model itself", "AUROC 0.707 vs 0.774", "Fixed evidence package", "Iter 17"],
        ["Harmful", "A team of roles", "Agronomist → engineer → QA", "Whole flow 0.355 vs 0.305", "One planning agent", "Iter 21"],
        ["Harmful", "Giving the model's probability to the agent", "Learned model as a tool", "0.328 vs 0.312; missed dry 0.20 → 0.29", "SYS", "Iter 3"],
        ["Harmful", "Structured self-report", "The agent must declare the data status", "Fault detection rate falls", "No self-report", "Pilot D9"],
        ["Harmful", "Agent translates and merges data across sources", "Convert another farm's data", "+0.024 [+0.002, +0.050]", "Own data only", "Iter 36"],
        ["Not tested", "Output validator", "Always on, not isolated", "—", "—", "—"],
        ["Not tested", "Agent explains and talks with the person; reads images and notes", "Research Theme 2", "—", "—", "—"],
    ]
    ws_a = VI.sheet(wb, "Agent anatomy", ["Verdict", "Agent design pattern", "In this system", "Numbers (pilot)", "Compared with", "Experiment"], rows, [16, 44, 50, 52, 30, 26])
    col = {"Helps": "D9EAD3", "No effect": "F3F3F3", "Harmful": "F4CCCC", "Not tested": "FFF2CC"}
    for row in ws_a.iter_rows(min_row=2):
        if row[0].value in col:
            row[0].fill = PatternFill("solid", fgColor=col[row[0].value])

    ws5 = wb.create_sheet("Summary")
    n_exp = len(E) + 1
    items = [("Experiments in the log", f"=COUNTA({S}!B2:B{n_exp})", "0"),
             ("LLM calls in all log files", f"=SUM({L}!D2:D{n_calls})", "#,##0"),
             ("  of which assigned to an experiment of the log", f"=SUM({S}!L2:L{n_exp})", "#,##0"),
             ("  of which pilots before the loop (25–26 Nov)", f"=SUMIFS({L}!D2:D{n_calls},{L}!A2:A{n_calls},\"{PRE_LOOP}\")", "#,##0"),
             ("USD in the log files (every call with a price)", f"=SUM({L}!F2:F{n_calls})", "0.00"),
             ("USD from the log's Spend lines", f"=SUM({S}!M2:M{n_exp})", "0.00"),
             ("Experiments without new LLM calls", f"=COUNTIF({S}!L2:L{n_exp},0)", "0"),
             ("", None, None), ("By decision", None, None)]
    for d in FILL:
        items.append((f"  {d}", f"=COUNTIF({S}!I2:I{n_exp},\"{d}\")", "0"))
    items += [("", None, None), ("By group", None, None)]
    for g in G.values():
        items.append((f"  {g}", f"=COUNTIF({S}!D2:D{n_exp},\"{g}\")", "0"))
    items += [("", None, None), ("By kind of evidence", None, None), (f"  {PRE}", f"=COUNTIF({S}!K2:K{n_exp},\"{PRE}\")", "0"),
              (f"  {FROZEN} (one attempt on a published benchmark)", f"=COUNTIF({S}!K2:K{n_exp},\"{FROZEN}\")", "0"), (f"  {X}", f"=COUNTIF({S}!K2:K{n_exp},\"{X}\")", "0")]
    ws5.cell(row=1, column=1, value="Item").font = VI.BOLD
    ws5.cell(row=1, column=2, value="Value").font = VI.BOLD
    ws5["A1"].fill = ws5["B1"].fill = VI.HEAD
    for i, (lab, f, fmt) in enumerate(items, 2):
        a = ws5.cell(row=i, column=1, value=lab)
        a.font = Font(name="Arial", size=10, bold=(f is None and lab != ""))
        if f:
            b = ws5.cell(row=i, column=2, value=f)
            b.font, b.number_format = VI.ARIAL, fmt
    ws5.column_dimensions["A"].width = 70
    ws5.column_dimensions["B"].width = 16

    by_id = collections.Counter()
    for c in calls:
        by_id[c[0]] += c[3]
    n_written = WU.add(wb, E, CURATED, G, by_id, VI.spend_of, VI.field, "en")
    print("write-ups:", n_written, "experiments")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    missing = [r["id"] for r in E if r["id"] not in CURATED]
    print("saved", OUT, "| experiments", len(E), "| call rows", len(calls), "| without summary:", missing)


if __name__ == "__main__":
    main()
