# Project evaluation (2026-11-16)

A structured critique of the research and a code review for research validity. The actions that
follow from it are in `docs/COMPLETION_PLAN.md`; this file is the evidence behind that plan.

## 1. How this was done

- **Skills used** (K-Dense "Scientific Agent Skills", MIT, commit `ec59a29`, installed in
  `.claude/skills/`): `scholar-evaluation` (five-criterion rubric, 0–4 anchors),
  `scientific-critical-thinking` (appraisal workflow; concerns ranked critical / important /
  minor), `peer-review` (claim–evidence map; methods-and-statistics review order;
  reporting-guideline selection). The methods were applied by hand; the bundled scripts were not run.
- **Code read in full:** `safety.py`, `engine.py`, `state.py`, `voi.py`, `evaluate.py`,
  `experiment.py`, `harness.py`, `data.py`, `adapters.py`, `cache.py`, `prompts.yaml`,
  `rules.yaml`, `analysis.yaml`, the dialogue schema. **Read in part:** `smart.py`, `bench.py`,
  `bangla.py`, `synth.py`, `finetune.py`, `config.py`. **Not reviewed:** `live.py`, the page's
  JavaScript, `speech.py`, `roundtrip.py`, `report.py`, `numbers.py` (not on the critical path
  of the study's claims).
- **Limits.** One AI rater, no second rater, no domain clinician. The rubric's own documentation
  says its scores are developmental anchors, not accept/reject predictions, and that its
  validity is not established. Treat the scores as a way to order the work.

## 2. Neutral map of the study

| Element | What it is |
|---|---|
| Question | Can small typed-decision models read findings from Bangla / Banglish / code-mixed caregiver speech well enough that coded rules can triage fever–rash calls, as safely as an LLM deciding by itself? |
| System | Reader (Laya, Jev, lexical layer, or their fusion) → findings table → Monte Carlo rule engine → four hard-coded invariants → ISOLATE, URGENCY, NEXT QUESTION, ESCALATE |
| Unit | A reading (one finding after one caregiver turn); a call; cluster = case card |
| Comparators | LLM end-to-end; keyword checklist; oracle reader |
| Reference standard | **None exists yet.** The spec assumed clinician-written cards and clinician labels; no clinician is available. |
| Outcomes | Reading accuracy and calibration (RQ1); under-triage at matched escalation (RQ2, primary); questions to decision (RQ3) |
| Evidence so far | Reader benchmarks on engineer-written probes (best: 37 cases, 50 stated findings); synthetic-speech ASR on development scripts; latency. No decision-level result. |

## 3. Rubric ratings

Scale: 0 observed lack of support, 1 limited, 2 mixed, 3 substantial, 4 strong. "Range" is my
uncertainty, not a confidence interval.

| # | Criterion | Score | Range | Main evidence |
|---|---|---|---|---|
| 1 | Question and scope | 3 | 2–3 | RQ1–RQ3, outputs and non-goals are explicit (`study_spec.md`). Feasibility as specified is broken by the absence of clinicians; the scope must be restated as guideline-referenced. |
| 2 | Literature grounding and contribution claim | 1 | 1–2 | No related-work section or bibliography in the repository. The architecture ("model reads, code decides") is presented as a contribution, but close prior work exists (e.g. ALLMTS, Guideline-as-Oracle). The contribution is not yet delimited against it. |
| 3 | Method and design fit | 2 | 1–2 | Strong: safety invariants, splits by card, test lock, oracle arm. Weak: the LLM comparator is handicapped twice (K1, K2), the reader and the decider are confounded (K3), there is no reference standard, and all evaluation text has one non-native author who also wrote the lexicon. |
| 4 | Analysis, claims and uncertainty | 2 | 2–3 | Strong: cluster bootstrap, honest "development diagnostic" labels, negative results kept. Weak: 50 stated findings; headline metrics missing from the study path (K4) and without CIs (K5); multiplicity family mismatched (K6); calibration method fragile for hard 0/1 outputs (K9). |
| 5 | Transparency, integrity, reproducibility | 3 | 3–4 | Hash-pinned models and data, call cache, run manifests, 174 passing tests, refusal gates in code. Missing: registered pre-registration, released cache, and a reproducibility check on a clean machine. |

Reading: the engineering and integrity are well ahead of the science. The lowest scores are
where the work now needs to go: positioning (2) and comparator and reference design (3).

## 4. Claim–evidence map

| Claim the paper wants to make | Evidence today | Verdict | What would support it |
|---|---|---|---|
| A. Typed-decision models read Bangla findings accurately | `jev` 0.960, others 0.86–0.90 on 50 engineer-written stated findings | Suggestive only | Native-written set of ≥ 400 stated findings, with CIs |
| B. The language layer removes "unmentioned read as denied" | False absent 0.009 → 0.000 (`jev` → `jev-smart`), 0.439 → 0.001 (Laya) | Supported in direction; no CI on this metric (K5) | CIs, the same test on an LLM reader, native-written data |
| C. The layer costs recall | Missed present 0.028 → 0.139 | Same as B | Same, plus the present-only sweep |
| D. Readers are robust to speech recognition | Simulated noise that shares confusion pairs with the lexicon; in-sample repairs | Not supported | Real recorded speech through real engines |
| E. Fine-tuning helps | A 2.3M-parameter model trained from scratch; +1.7 points in-grammar, −6.7 on independent text | Not supported for "fine-tuned Laya" | The pretrained fine-tune, tested on native-written and recorded data |
| F. Reader + rules under-triages less than an LLM | Nothing has run | No evidence | A fair comparison (K1–K3) against a defined reference standard |
| G. VOI asks fewer questions safely | Nothing has run | No evidence | Interactive runs with a non-inferiority margin |
| H. Real-time and cheap | Live latency: 0.5–1.3 s per turn (lexical, Jev); 5–17 s (Laya on CPU) | Supported for Jev and lexical; not for Laya | Same measurement on final models |
| I. Safe by construction | Four invariants with tests that fail when a guard is removed | Supported as a software property | Nothing more; do not restate it as clinical safety |

## 5. Concerns

Each has an ID used by the plan. "Where" is a file and line in this repository.

### Critical (the main conclusions would not survive review)

| ID | Where | Observation | Why it matters | Action |
|---|---|---|---|---|
| K1 | `harness.py:88`, `experiment.py:96`, `experiments/dev_replay.yaml`, `final_test.yaml` | The LLM baseline inherits the run's rolling window (6 turns) and keeps no memory; the pipeline keeps a findings table for the whole call (`state.py`, rule U3). | A danger sign said in turn 2 of a 20-turn call is invisible to the LLM at the end. The primary comparison is biased toward the pipeline. | Give the LLM the full call (`window: null`) as the registered arm; keep the windowed LLM only as an ablation. |
| K2 | `configs/prompts.yaml:23-33` | The LLM baseline's prompt contains no triage rules. | With a guideline-derived reference standard, the pipeline is handed the answer key and the LLM is not. The comparison would measure "knows the guideline" and not the architecture. | Add an arm whose prompt contains the same rules, rendered automatically from `rules.yaml`. Make it the primary LLM comparator. |
| K3 | `experiment.py:63-92` | No system has an LLM reading findings with the same rules deciding. | RQ2 changes two things at once (who reads, who decides); no conclusion about either is possible. | Add `llm-reader` (LLM extracts the 3-way findings, rules decide). |
| K4 | `evaluate.py:96-100` versus `bench.py:255-264` | The study path (`python -m triage run`) reports accuracy, macro-F1, ECE and Brier over all rows, most of which are "not discussed". Accuracy on stated findings, false absent and missed present exist only in `bench`. | The paper's central metrics would be missing from the pre-registered final run. | Move the stated-finding metrics into `evaluate.reading_metrics` and use them in both paths. |
| K0 | Whole design | There is no reference standard, and none can come from a clinician. | Without one, "under-triage" is undefined. | Define a guideline-derived reference (plan section 3) and name every outcome accordingly. |

### Important (they change interpretation)

| ID | Where | Observation | Why it matters | Action |
|---|---|---|---|---|
| K5 | `bench.py:252-254`; `experiments/compare_readers.py` | CIs exist only for accuracy and macro-F1. Reader comparisons use McNemar over findings as if independent. | Findings in one call are correlated; the headline numbers have no uncertainty. | Case-cluster bootstrap CIs and paired differences for every headline metric. |
| K6 | `experiment.py:277-286` | Holm is applied to McNemar p-values over every system × every escalation rate, including the oracle. The pre-registration names the cluster bootstrap as primary and a family of two comparators at one rate. | The adjustment is applied to the secondary test over the wrong family, and costs power. | One registered primary family; bootstrap p-values for it; everything else labelled exploratory. |
| K7 | `evaluate.py:135,164` | ESCALATE_TO_CLINICIAN is only counted. Whether it fires on the calls that end up under-triaged is never measured. | One of the system's four outputs has no evaluation. | Report under-triage "missed and not escalated", and the precision of escalation. |
| K8 | `evaluate.py:136` with `safety.py:82-88` | Selective prediction ranks calls by P(decided level). When invariant 2 forces GO_NOW, that probability can be low. | Forced-GO_NOW calls look least confident and use up the escalation budget, although escalating them cannot reduce under-triage. | Treat a rule-forced label as confidence 1.0; add a risk-ranked variant (rank non-GO_NOW decisions by P(GO_NOW)). |
| K9 | `evaluate.py:82-93`, `harness.py:24-30` | Temperature scaling is `softmax(log p / T)` with p clipped at 1e-12. Jev often returns exact 0/1 (`model_cards.md`). The fit is dominated by "not discussed" rows. Log-loss is not reported. | For 0/1 outputs the result depends on the clip constant; hypothesis H1 rests on it. | Add a one-parameter mixture calibrator (shrink toward a prior), report NLL, and report calibration on stated findings. |
| K10 | `bangla.py:422-424`, `engine.py:84-85`, `rules.yaml` comment | With no evidence, the lexical reading gives P(present) = 0.02. The engine adds this to the base rate, independently per finding: seven danger signs give P(GO_NOW) ≈ 0.24 before anything is said (0.13 from base rates alone). | A reader's label confidence is being used as a probability about the child. It drives over-triage and forced the placeholder loss ratio down from 10:1 to 3:1. | Fit the no-evidence split on calibration data; add the clause-correlated evidence option; score the calibration of P(GO_NOW) itself (K11). |
| K11 | `evaluate.py` | P(ISOLATE) and P(URGENCY) are never scored against outcomes. | The engine's probabilities drive VOI, stopping and escalation; nothing checks they mean what they say. | Brier score and reliability diagram for P(GO_NOW) and P(ISOLATE). |
| K12 | `evaluate.py:133` | Only "true GO_NOW not decided GO_NOW" counts as under-triage. | A FACILITY_24H child sent home is invisible. | Add any-level under-triage and the mean realised loss. |
| K13 | `data.py:79-96` | Splits are stratified by diagnosis category only. | The primary outcome is estimated on GO_NOW cards; the test split could get few. | Stratify by category × true urgency. |
| K14 | `data/schemas/dialogue.schema.json` | No speaker id, audio hash, STT engine or link to the clean transcript; `variant` has no regional value. | Recorded calls cannot be clustered by speaker or paired with their clean text. | Extend the schema; cluster recordings by speaker. |
| K15 | `asr.py`, `roundtrip.py`, `data.py` | Recorded audio can only go through local faster-whisper; the hosted engines accept only TTS output. No DocTalkBN loader. | The planned real-speech evidence cannot be produced. | One command: recorded audio → each engine → transcript dialogues. A small loader. |
| K16 | `adapters.py:45-46`, `279-287` | The checklist comparator and the "colloquial examples" ablation need `synonyms_bn`, which is TODO for every finding. | Both would fail or be empty. | Native-speaker synonyms; define the checklist as naive keyword + negation window over that list. |
| K17 | `synth.py:232` | A quarter of the training calls are noised with `bench.asr_noise`, the same function used for the `asr-0.15` test condition. | Simulated-noise results for a fine-tuned model are in-distribution. | Report fine-tuned robustness on real STT output only. |
| K26 | `data/bench/*`, `configs/bangla.yaml` | One non-native author wrote the lexicon, the grammar, the scripts and all three probes. | Shared blind spots inflate every lexical result. | A native-written, frozen probe v4 by people who have not seen the lexicon. |

### Minor

| ID | Where | Observation | Action |
|---|---|---|---|
| K18 | `finetune.py:49,397` | Fixed seed, no `--seed` | Add the flag; report three seeds |
| K19 | `experiment.py:77-78` | `repair` and `focus` are not passed to smart readers in `run`; fine-tuned checkpoints work only through an undocumented `backend: {path: …}` | Pass them through; document |
| K20 | `engine.py:78` | An unknown quantity is an independent coin flip per rule condition | Keep; state it; or one draw per quantity |
| K21 | `data.py:285-300` | Cohen's κ over all utterances is dominated by blanks | Add positive-specific agreement |
| K22 | `adapters.py:175` | Any other served Jev build is rejected | Make each experiment's Jev calls in one sitting; the cache protects reruns |
| K23 | `.gitignore` | `cache/` is not released | Publish a cache archive with the paper |
| K24 | `voi.py:33-38`, `bangla.py:428` | The 60/40 split of residual probability is a fixed guess | Fit on calibration data or state it |
| K25 | `config.py:16` | The status vocabulary assumes a clinician | Keep the strings; record who verified what in `source` |

## 6. Strengths (keep these visible in the paper)

- Safety invariants are code, each with a test that fails when the guard is removed.
- The 3-way reading (present / absent / not discussed) and the false-absent metric identify a
  real, under-reported error type.
- Splits by case card, a hash lock on the test set, refusal gates for final runs.
- Every model call is cached by input hash; every run records config hashes and versions.
- The documents already separate development diagnostics from results and keep negative
  results (the from-scratch model, rotation giving nothing).
- An oracle arm separates reading error from rule error.

## 7. Reporting guidance to follow

Selected with the `peer-review` skill's reporting-standards reference. They are checklists for
complete reporting, not quality scores.

- **TRIPOD-LLM (2025)**: the study evaluates language models on a health task. Use its main and
  abstract checklists for the Methods and Abstract.
- **STARD-AI (2025)**: use the items on describing the index test, the reference standard, and
  how the two were kept independent. The study has no patients, so participant-flow items do
  not apply; say so.
- Pre-registration before the final run, as already designed.

## 8. What can be concluded today

1. The software does what its invariants say.
2. On small engineer-written sets, a hosted typed-decision model reads stated findings well, and
   the language layer trades recall for an absence of false denials. Neither is yet established.
3. Nothing can be said about triage decisions, speech robustness or fine-tuning.
