# Completion plan v4: from prototype to a submittable paper, without a clinician

Version 4, 2026-11-16. **Read section 2A first: it sets the focus and the order of work.**
v4 makes *fine-tuning the pretrained Laya well for Bangla* the core of the paper, following the
recipe that Laya's own documentation and recent work support (section 2A). It drops v3's
teacher–student framing: an LLM is used only to write varied training calls whose labels code
already knows. The decision-level study stays a second track. Replaces v1–v3 of the same day.
Branch `speech-stt-reader-comparison`,
commit `ce22887`. Evidence for every "why" in this plan is in `docs/PROJECT_EVALUATION.md`
(concern IDs K0–K26). Protocol source of truth: `docs/study_spec.md`, as amended by section 2.

What changed from v1: (1) **no clinician is available**, so every step that needed one has a
substitute; (2) a code review found defects that would have invalidated the main comparison,
and fixing them is now its own phase; (3) data sizes and costs are set for a small team.

---

## 0. Rules for the executing agent

1. One phase (P0–P9) per session. At its gate: stop, summarize, list assumptions and open
   questions, wait for the PI.
2. Clinical content never comes from memory. It is transcribed from a named guideline with page
   and verbatim quote into `configs/*.yaml`. Only the PI sets `APPROVED`.
3. Never invent API parameters: read the service's docs first and cite the section in a comment.
4. Never fabricate, simulate, estimate or fill in a result. A number reaches the paper only
   through the results ledger (P9), which is built by script from `runs/`.
5. Frozen sets (probe v3, probe v4, the locked test split) are never used to tune anything.
6. No real patient identifiers; real transcripts are de-identified before any remote call.
7. When unsure, stop and ask.
8. **No clinician.** Do not plan, assume or wait for a doctor's approval, labels, cards or
   recordings. Do not let any document say or imply clinical review happened. The standing
   wording is: "rules were transcribed from published guidelines and were not reviewed by a
   clinician".
9. The harness in this repository is the only source of results. AutoResearchClaw and
   PaperOrchestra (Appendix A) never produce or change a number.

Cost habits: every model call is cached, so finished runs replay free (`--offline` proves it);
keep `--max-calls` / `--max-cost` on; print the expected number of calls before any new batch.

Session kickoff: "Read `docs/COMPLETION_PLAN.md` sections 0, 2, 2A, 3 and phase P<n>. Execute that
phase only. Stop at its gate and report."

---

## 1. Starting point

| Item | State on 2026-11-16 |
|---|---|
| Code | M1–M8 built; 174 Python tests pass (2 skipped). CPU only, no GPU. Laya weights cached locally. |
| Keys | Groq, Gemini (free tier), OpenRouter. No Anthropic or OpenAI key. |
| Clinical content | Placeholders. 20 of 27 findings have no safety class; all Bangla synonyms are TODO. |
| Study data | None: no cards, dialogues, gold labels, splits or lock. |
| Evidence | Reader benchmark on 50 engineer-written stated findings (top four readers not separable); synthetic-speech ASR on development scripts; latency. No decision-level result. |
| Never run | `python -m triage run` on anything; LLM baseline; generator; calibration; pretrained Laya fine-tune; held-out speech test (`runs/asr/heldout-probe-v3` is empty). |
| Rubric (`PROJECT_EVALUATION.md` §3) | Question 3/4, literature and contribution 1/4, method fit 2/4, analysis 2/4, transparency 3/4 |

---

## 2. The constraint and what replaces each clinician task

| The spec assumed | Replacement | Consequence for the paper |
|---|---|---|
| Clinicians write and approve rules | Rules transcribed from the four named guidelines with page and quote; transcribed twice independently and reconciled; checked against published worked cases; approved by the PI (section 3.1) | "Guideline-derived rules, not clinician-reviewed" in Methods and Limitations |
| Clinicians write case cards and assign the true disposition | Cards designed for rule coverage by tool; truth assigned by a separate plain-logic reference classifier applying the same transcribed guideline (section 3.1) | The outcome is **guideline-referenced** under-triage: agreement with the guideline, not clinical correctness |
| Two clinicians label each utterance | Two native Bangla speakers label what was said. This is a language judgment, so the substitution is sound. | Report annotator background and κ |
| Clinicians set the loss matrix and thresholds | The PI fixes a primary value before seeing data, with a written rationale; a sweep over the ratio is reported; operating thresholds are fitted on the calibration split only (section 3.3) | Present the loss matrix as a study parameter with a sensitivity analysis |
| Clinicians supply colloquial synonyms | Native speakers | None |
| Clinicians review under-triaged cases | The team categorises them by pipeline stage (speech, reading, state, rules, information never said) | An engineering error analysis, named as such |
| Real clinical recordings | Role-played calls by volunteers; about 20 DocTalkBN calls; public Bangla speech | "Acted speech"; a small real-speech check |

What stays out of reach, and must be said plainly: clinical validity of the rules, performance
on real caregivers, and any claim about patient outcomes.

---

## 2A. Focus (v4): make Laya read Bangla symptom calls well, by fine-tuning it properly

PI direction, 2026-11-16: the project's value is a small local model, Laya, that reads symptoms
from Bangla calls reliably. Formal teacher–student distillation is not required (PI decision);
the research below shows the main missing step is ordinary, well-designed fine-tuning.

**Track 1 research question (the paper).** How accurately can a 322M-parameter typed-decision
model that runs locally read findings from Bangla, Banglish and code-mixed caregiver speech after
fine-tuning, compared with a hosted typed-decision model (Jev) and a frontier LLM used as a
reader, and which ingredients of the fine-tuning recipe account for the gain?

**What the research found** (Laya repository docs and model cards, read 2026-11-16 through a
fetch summary; the sources disagree with each other in places, so P5.0 re-checks every number
against the repository before it is cited):

| Finding | Source | Consequence here |
|---|---|---|
| The base checkpoints are "near chance" zero-shot on typed decisions; one fine-tuned on 6,000 labelled decisions went from 0.36 to 0.77, above Jev's published 0.727 | Laya README "Honest limits", "Fine-Tuning" | Zero-shot Laya (0.240 here) is not a verdict on Laya. The pretrained model has **never been fine-tuned** in this project: the only trained model is a 2.3M model from scratch. |
| `laya-multilingual` scores 0.450 on Bangla on its 51-language intent benchmark (22nd of 51; Hindi 0.460) | `BENCHMARKS.md` | The encoder has usable Bangla; the gap is task training. |
| In Laya's browser-agent fine-tune, templated examples taught shortcuts; changing the **input format** "was worth more than any data change"; 177 corrections collected on the model's own mistakes helped | `docs/finetune_browser_agent.md` | Explains why the grammar corpus failed; makes format and error-driven data first-class experiments. |
| Plain soft cross-entropy scored 0.790 against 0.772 for Laya's RLCD loss (one seed); an open issue reports no measurable gain from the RLCD term | `docs/finetune.md`, issue #741 | Use soft cross-entropy as the default; RLCD becomes an ablation. |
| The default four epochs can collapse to the class prior on small data; temperatures need ≥ 10 held-out items per type | issue #963, `docs/finetune.md` | Tune epochs on development data; calibrate on human-labelled development cases. |
| Newer Laya releases ship their own training command (`laya-train`) with options such as `--loss soft-ce` and `--shuffle-options`; this project pins 0.3.11 | `docs/finetune.md` | P5.0 decides whether to upgrade or keep `src/triage/finetune.py`. |
| Small encoders trained on LLM-written data can beat the LLM in low-resource languages, but the gain stalls against human-written examples | Pecher et al. 2026, arXiv 2601.16278 | Use LLM-written calls for variety, and add a few hundred native-written training calls. |

Beliefs **not yet measured here** that must not be written as facts:

| Belief | What this repository shows | Where it gets settled |
|---|---|---|
| A frontier LLM reads Bangla symptoms near-perfectly | Never run. Jev reads 0.960 of 50 engineer-written findings. | E19, as a comparison arm |
| Bangla speech recognition is solved | Whisper large-v3: WER 0.64 on synthetic speech; Gemini Transcribe exact on one clip | E13 on about 30 recorded calls |
| LLMs triage at about 99% | Never run. Track 1 does not depend on it. | Track 2, if pursued |
| Fine-tuned Laya will match Jev in Bangla | Plausible from Laya's own English results; not shown for Bangla | E19 |

Limits to keep in view:

- Fine-tuning an encoder is a standard method. The novelty is the evidence (a typed-decision
  model in a low-resource, code-mixed, spoken setting; which recipe ingredients matter; the
  false-denial error; calibration) and the released model, data and benchmark.
- The paper must answer "why not just call a hosted model?": cost, latency, offline use, privacy
  of health calls, calibrated probabilities. Laya takes 5–17 s per turn on the laptop CPU today,
  which defeats the argument until P5.7 fixes it.
- A plain fine-tuned classifier on the same data (baseline B2) shows whether the typed-decision
  format matters. If B2 matches Laya, say so.
- Test labels come from people (probe v4, D1). It is the one hand-made set Track 1 cannot do without.

**Order of work.**

| Track | Phases | Status |
|---|---|---|
| 1, the paper | P0 → P1 (tasks 1, 2, 5, 7, 13, 15, 16, 20, 22 only) → P2 → **P5** → P6.1–P6.2 → P7 (reduced to about 30 recorded calls and the DocTalkBN calls) → P9 | Do this |
| 2, the decision study | P3, P4 (M2–M4), the rest of P1, P6.3–P6.8, P8 | After Track 1 is submitted, or as a second paper. Nothing in Track 1 waits for it. |

Track 1 reports no decision-level numbers. Optional exception, only if P3 has produced approved
guideline rules: how often ISOLATE and URGENCY agree when the same rules run on fine-tuned Laya's
readings and on gold readings.

---

## 3. Study design under the constraint

### 3.1 The reference standard

Four safeguards make a guideline-derived reference defensible. Each produces a number for the paper.

| # | Safeguard | How | Reported as |
|---|---|---|---|
| G1 | Traceable transcription | Every rule, safety class and question order entry carries `source: {guideline, edition, page, quote}`. Sources: WHO IMCI chart booklet; WHO 2009 dengue guidelines; Bangladesh DGHS national dengue guideline (latest edition); WHO measles surveillance standards. | Count of items, each with a citation |
| G2 | Double transcription | Two independent passes that cannot see each other (two separate agent sessions, or one session and the PI by hand). Diff the two rule sets; reconcile every difference against the page; keep the diff. | Agreement before reconciliation (items identical / items total) |
| G3 | Published worked cases | Collect every worked example, case exercise or flow-chart example printed in those four documents or their official training modules, with its stated classification, into `configs/rule_cases.yaml` (with source). `tests/test_clinical_rules.py` runs the rules on them. | n cases, n reproduced |
| G4 | Independent reference classifier | New `src/triage/reference.py` (about 30 lines): plain boolean evaluation of the transcribed rules on a card's **complete** true findings. No Monte Carlo, no loss matrix, no invariants, no shared code with `engine.py` beyond loading the YAML. It writes `true_urgency` and `true_isolate` into each card. | Stated in Methods |

Notes:

- The system under test sees a conversation, with findings missing, vague or corrected. The
  reference sees the complete card. The gap between them is exactly what the study measures.
- Cards tagged `measles_without_rash` are measles by design (the pre-rash stage, as the measles
  source describes it), so their `true_isolate` is yes by construction. State this and cite the
  passage.
- If the guidelines give no printed worked cases, G3 is reported as zero and G2 carries the
  weight. Do not write substitute cases from memory.

### 3.2 Language for outcomes

Use these terms everywhere (code, reports, paper): **guideline-referenced under-triage**,
**guideline concordance**, **acted speech**. Never "clinically validated", "safe", "correct
triage", "real calls".

### 3.3 Parameters the guidelines do not contain

| Parameter | How it is set | Where |
|---|---|---|
| Loss matrix | The PI writes a primary value and rationale before any run on study data. E15 reports results across a grid of under-triage : over-triage ratios. If published triage-quality targets are found in P2, cite them. | `rules.yaml`, pre-registration |
| `commit_threshold`, `danger_commit_threshold`, `escalation_*`, `voi_stop_threshold`, `voi_answer_confidence` | Engineering operating points: grid search on the **calibration split only**, minimising mean realised loss; frozen at registration | `rules.yaml`, with `source: {fitted_on: calibration split, run: …}` |
| Base rates | From published cohort or surveillance papers, each with its citation; E15 includes a ±50% sweep. No value without a source: where none is found, use one stated neutral value for all such findings and say so. | `rules.yaml` |
| Bangla wording and synonyms | Native speakers N1 and N2 | `findings.yaml`, `bangla.yaml` |

### 3.4 People (all reachable without a clinician)

| Role | Who | Task | Hours |
|---|---|---|---|
| PI | you | Decisions (section 12), approvals, second transcription pass if done by hand, speaker recruitment | continuous |
| N1, N2 | two native Bangla speakers who have **not** read `configs/bangla.yaml` or the probes; one familiar with a regional variety | Write probe v4; label dialogues; supply synonyms; screen generated dialogues | about 25 each |
| S1–S10 | 8–10 volunteers, mixed sex, age and accent (N1/N2 may be among them) | Role-play recordings | 1–1.5 each |

### 3.5 Systems (final list; names are the ones used in YAMLs and tables)

| Name | Reads | Decides | Purpose |
|---|---|---|---|
| `ref` | The best smart reader chosen on development data in P4 (candidates: `jev-smart`, `jev-smart:sweep=1`) | rules + invariants | The proposed system |
| `jev` | plain Jev | rules + invariants | What the language layer adds or costs |
| `laya-ft-smart` | fine-tuned Laya + layer | rules + invariants | Offline, free arm |
| `lexical` | language layer alone | rules + invariants | No-model floor |
| `checklist` | naive keywords + negation window | rules + invariants | Spec comparator (b) |
| `oracle` | gold labels | rules + invariants | Separates reading error from the rest |
| `llm-e2e-g` | LLM, full call, **guideline rules in the prompt** | the LLM | Primary comparator: the fair version of spec comparator (a) |
| `llm-e2e-0` | LLM, full call, no rules | the LLM | What an unaided LLM does |
| `llm-reader` | LLM extracts the 3-way findings | rules + invariants | Separates reader from decider (K3) |
| `llm-smart` | language layer around the LLM reader | rules + invariants | Shows the layer is model-agnostic |
| `laya-bn` (Track 1) | pretrained Laya multilingual fine-tuned by the P5 recipe | not applicable in Track 1 | The proposed model; also with the language layer as `laya-bn-smart` |
| `laya-ft-grammar` (Track 1) | the same pretrained Laya fine-tuned on the grammar corpus only (P5.1) | not applicable in Track 1 | First true fine-tuned baseline; shows what the new data adds |

Expect `llm-e2e-g` to be strong. The paper must be worth reading whichever way the comparison
falls, which is why the hypotheses below are framed as they are.

### 3.6 Hypotheses

Track 1 (register before running any reader on probe v4):

- **H0, fine-tuned Laya (Track 1 primary).** On native-written calls (probe v4 test), the
  accuracy of `laya-bn` on stated findings is **non-inferior** to `jev`'s, margin δ (PI, section
  12), by paired case-cluster bootstrap. Secondary: `laya-bn` versus zero-shot `laya`, versus
  `laya-ft-grammar`, versus baseline B2, versus `llm-reader`; false-absent rate; calibration;
  cost and latency.

Also Track 1:

- **H1, reading.** On native-written calls, the language layer lowers the false-absent rate of
  each backbone (Jev, fine-tuned Laya, LLM reader); effect on missed-present is reported beside it.
- **H2, calibration.** Readers are miscalibrated on stated findings; a calibrator fitted on the
  calibration split lowers NLL and ECE on the test split.
Track 2 (registered in P8):

- **H3, decisions (Track 2 primary).** `ref` is **non-inferior** to `llm-e2e-g` on guideline-referenced
  under-triage at escalation rate r*, margin Δ (PI, section 12). Secondary: `ref` versus
  `checklist` (superiority). Cost per call, latency and run-to-run determinism are reported
  descriptively.
- **H4, questioning.** VOI asks fewer questions than fixed order with non-inferior under-triage.

### 3.7 What the paper is, and where it can go

Working title (Track 1): "Making a small local model read Bangla symptom calls: fine-tuning a
typed-decision model for fever–rash triage". The v2 title ("Reading before deciding: guideline-referenced phone triage
…") belongs to Track 2.

Contributions it can honestly claim (Track 1 claims the first, then 1, 2 and 4 below; 3 is Track 2):

0. A measured answer to the Track 1 question: how close fine-tuned Laya comes to Jev and to an
   LLM reader on human-labelled Bangla, Banglish and code-mixed calls; which ingredients (input
   format, data source, native examples, error-driven corrections, loss, amount of data) account
   for the gain; what it costs in money and time; and a released checkpoint and training corpus.
1. A benchmark for reading findings from Bangla, Banglish and code-mixed caregiver speech, with
   native-speaker labels and acted phone recordings, released openly.
2. The "unmentioned read as denied" error: measured across typed-decision models and an LLM,
   with a model-agnostic fix and its recall cost.
3. A fair, pre-registered, guideline-referenced comparison of read-then-decide against LLM
   triage at matched escalation, with cost and latency.
4. What real speech recognition does to each stage, on acted and broadcast speech.

It cannot claim a new architecture (prior work: ALLMTS, Guideline-as-Oracle, AskDoc; Bengali
voice triage: AmarDoctor). Read and cite them.

Venues that fit a study without clinicians: Bangla / low-resource NLP workshops, LREC, ACL-family
Findings, journals on low-resource language processing or applied speech and language. Clinical
and digital-medicine journals will ask for clinician authorship and real patients; do not target
them. Check deadlines and quartiles at decision time, not from memory.

---

## 4. Data plan

| ID | Set | Size | Made by | Labels | Used for |
|---|---|---|---|---|---|
| D1 | Probe v4 | 200 cases: 150 test (≥ 400 stated findings) and 50 development, split by seed before any reader runs | N1, N2 (each writes half) | Cross-labelled blind, κ, adjudicated | H0, H1; the 50 development cases select the fine-tuning configuration, find the errors for P5.5 and fit the calibrator |
| D2 | Case cards | 180 (PI may change) | Tool, rule-coverage design; PI plausibility check | Truth by `reference.py` | H3, H4 |
| D3 | Dialogues | 540 = 180 cards × 3 variants, 1 seed | Generator LLM (a family not evaluated) | by D4 on a subset | H2, H3 |
| D4 | Gold utterance labels | 90 calibration dialogues + 150 test dialogues (50 cards) | N1, N2 double-label | κ per finding, adjudicated | H2, oracle, reading metrics |
| D5 | Role-play recordings | 80 calls: 40 test cards, Bangla variant, each read by 2 different speakers | S1–S10 over a real phone call | Transcript of what was said; labels carried from D4 after a check | Speech results |
| D6 | DocTalkBN subset | about 20 calls (all that are usable) | Public corpus | N1, N2 | Real-speech check, descriptive |
| D7 | Public Bangla speech sample | about 500 utterances, stratified by dialect | Open corpora (confirm licence) | Their own transcripts | Engine WER; false-repair rate |
| D8 | Synthetic training corpus | existing 6,000 / 600 / 1,200 | `python -m triage synth` | By construction | Fine-tuning only |
| D9 | Training pool (Track 1) | All D8 template items, plus nested sets of 300, 600, 1,200 and 2,400 realistic LLM calls. The stopping rule of E21 picks the size; 2,400 is generated only if the rule has not fired at 1,200. (2026-12-09: replaces "start at 5,000", which was not evidence-based; see `docs/research_dialect_data.md` §3) | Sources T1–T6 of P5.3: LLM-written calls from code-sampled specifications, Banglish variants, hard negatives, 300–500 native-written training calls, recognised-speech versions, error-driven corrections | From the specification (code), or by N1/N2 for native calls; a cross-family LLM check of label faithfulness only | Training `laya-bn` only. Never evaluation. |
| D10 | Real call-ins | 354 usable calls (patient-calls repo, `all_calls.csv`), de-identified in `data/real/` | Public TV and radio health shows | Silver: two cross-family LLM pre-labels that must agree, on the paid tier only; human check if N1 becomes available | Split by channel into dev-A (about 120; steers generation through statistics such as length and disfluency), dev-B (about 120; stopping decisions and model choice) and test (about 114; touched once). The sizes follow the channel groups: DD Bangla alone holds 120 calls, so balance country (BD/Kolkata) across splits. |
| D11 | Probe A, dialect consistency test | Depends on how many corpus pairs carry a clinical word (count after download; at least about 100 per dialect) | Held-out native-written pairs from the CC BY corpora of `docs/dialect.md` | None needed for the primary metric (dialect-vs-standard consistency gap); silver labels on the standard side for the secondary | Dialect robustness; frozen; never used for retrieval, lexicon mining or training |

In Track 1, D2–D4 are not needed, D5 shrinks to about 30 calls read from probe-v4-style
dialogues written for the purpose (not from probe v4 itself), and D7 is optional.

Design details:

- **D1.** Writers get only the 27 finding definitions, the case-type tags from probe v3 and the
  YAML format. Quotas: four language varieties roughly balanced; each finding present ≥ 8 and
  absent ≥ 5 times; at least 20 negation traps, 15 corrections, 15 vague cases, 20 with numbers.
  Freeze its sha256 in `data/bench/FROZEN.sha256` before any reader runs.
- **D2, rule-coverage design.** For each urgency and isolate rule: ≥ 3 cards where it is the only
  rule that fires, ≥ 3 near-miss cards (one condition short), plus cards where no rule fires and
  cards where several do. About 40% of cards have reference urgency GO_NOW. Difficulty tags are
  assigned by seed so each tag has ≥ 20 cards. This is a stress test, not a sample of real
  callers: say so, and never report it as prevalence-weighted.
- **Splits.** Fractions calibration 1/6, dev 1/6, test 2/3, stratified by category × reference
  urgency (K13). No train split is needed: zero-shot readers do not train on cards and the
  fine-tuned arm trains on D8. This is a change to `configs/analysis.yaml` for the PI to approve.
- **D4 subset** is drawn by seed and written into the lock file before labelling starts.
- **Fidelity audit.** From D4, report the share of each card's present findings that the
  generated dialogue actually states. Findings never said are a floor on under-triage for every
  system; the oracle arm shows it.
- **D5 is paired with D3**: the same dialogue as clean text and as recognised speech, so the
  cost of speech is a within-call difference.

Estimated people-hours: D1 about 15; D4 about 28 (240 dialogues × 3.5 min × 2); D5 about 12 of
speaker time plus 8 of transcription checking; D6 about 4. Total about 65–70.

---

## 5. Phases

### P0. Baseline and hygiene (1–2 days)

| Task | Detail |
|---|---|
| P0.1 | `python -m unittest discover -s tests`; `node --test tests/js/*.test.mjs`. Record counts. |
| P0.2 | Replay `experiments/compare_readers.sh` with `--offline`, run `python experiments/compare_readers.py`, diff against `docs/MODEL_COMPARISON.md`. Fix the garbled header line the script writes. |
| P0.3 | Finish `bash experiments/heldout_asr_probe_v3.sh` (resumes from cache; needs Gemini quota or a paid key). Outputs `runs/asr/heldout-probe-v3`, `runs/bench/heldout-probe-v3-asr`. |
| P0.4 | Fix stale docs: `limitations_and_ethics.md` "Current status"; `data_card.md` (round trip is built); `PROJECT_BREAKDOWN.md` (git is clean; 14 scripts); `paper_draft.md` header (mark as superseded). |
| P0.5 | Add rule 8 of this plan to `docs/study_spec.md` as a dated PI amendment (the PI's words, quoted), and to `README.md` Status. |
| P0.6 | Create `paper/` with `claims.md` (copy the table in `PROJECT_EVALUATION.md` §4). |
| P0.7 | Remind the PI: rotate the API keys pasted in chat (open since 2026-10-04). |

DoD: tests green; tables replay bit-for-bit; held-out ASR report exists or the exact blocker is
reported. **Gate.**

### P1. Make the evaluation valid (about 1 week; no people needed)

Every task is a small change with one unit test. None may change an existing reported number;
prove it by replaying P0.2 afterwards.

| Task | Fixes | Change | Test |
|---|---|---|---|
| P1.1 | K4, K5 | Move stated-finding accuracy, false absent, missed present into `evaluate.reading_metrics`; add **false present** (never said, read as present) and **polarity flip** (said present, read absent, and the reverse). Case-cluster CIs for all of them in `bench.block` and `experiment.reading_block`. | Hand-computed fixture in `tests/test_evaluate.py` |
| P1.2 | K5 | `bench`: paired case-cluster bootstrap difference between any two readers for each headline metric; replace the finding-level McNemar in `compare_readers.py`. | Two fake readers with a known difference |
| P1.3 | K1 | `LLMSystem` uses the full call unless the system spec sets `window`. Set `window: null` in the YAMLs' LLM entries. | A fake LLM sees turn 0 at the last turn |
| P1.4 | K2 | `prompts.yaml llm_baseline_guideline`: the same prompt plus a plain-language rendering of the rules, generated by a function from `rules.yaml` (so both arms hold identical rules). System option `guideline: true`. | Rendered text contains every rule id |
| P1.5 | K3 | System kind `llm-reader`: the LLM returns present / absent / not_discussed per finding (JSON schema); output goes through `validate_extraction`, then the normal engine. Make it usable as a backend of `SmartExtractor` (`llm-smart`), and add both names to `bench.build_reader`. | Fake LLM; invalid output is rejected |
| P1.6 | cost | LLM systems accept `decide_at: final` (one call per dialogue) or `every_turn`. | Call count on a 5-turn dialogue |
| P1.7 | no keys | `llm.py` provider `openrouter`: read OpenRouter's structured-output docs first and cite them; pinned model slug; provider fallback off; cost from `usage.cost`; route is part of the cache key. | `python -m triage smoke openrouter:<model>` |
| P1.8 | K6 | `evaluate_run` takes `primary: {comparators: […], rate: r*}` from the experiment YAML. Bootstrap p-value for the paired difference; Holm over that family only; everything else written under `exploratory`. | Family size in the fixture |
| P1.9 | H3 | Non-inferiority: report the one-sided upper confidence bound of (ref − comparator) against `margin` from `analysis.yaml`. | Fixture with a known bound |
| P1.10 | K7 | Metrics: under-triage "missed and not escalated by the system's own ESCALATE"; escalation precision and recall for calls that would otherwise be under-triaged. | Fixture |
| P1.11 | K8 | Confidence = 1.0 when the label was forced by invariant 2 (`overrides` non-empty). Add `selective_risk`: escalate non-GO_NOW decisions in descending P(GO_NOW). | Fixture with a forced label |
| P1.12 | K11, K12 | Brier and reliability for P(GO_NOW) and P(ISOLATE); any-level under-triage; mean realised loss under the loss matrix. | Fixture |
| P1.13 | K9 | Report NLL. Add calibrator `mixture` (p′ = (1 − ε)·p + ε·prior, ε fitted by NLL on the calibration split) beside `temperature`; `calibrate` writes both. Reading calibration is also reported on stated findings only. | Hard 0/1 inputs give a finite, clip-independent result |
| P1.14 | K13 | `make_splits` stratifies by category × `true_urgency`. | Each stratum appears in test |
| P1.15 | K14 | Dialogue schema: optional `speaker_id`, `audio_sha256`, `stt_engine`, `channel`, `text_of` (id of the clean dialogue this transcribes); `variant` gains `regional`. Reading and decision CIs cluster by `speaker_id` when present, and report the card-clustered CI beside it. | Schema tests |
| P1.16 | K15 | `python -m triage transcribe-set --audio-dir … --engines groq-whisper-v3 gemini-transcribe faster-whisper`: recorded audio → one transcript dialogue per engine, WER/CER against the checked reference. Reuse `speech.py`. | Offline test with a fake engine |
| P1.17 | G4 | `reference.py` and `python -m triage reference-label` (writes card truth; refuses if any rule is not APPROVED). | Hand-worked cards |
| P1.18 | D2 | `python -m triage draft-cards --n 180 --seed …`: the rule-coverage design of section 4. Cards are `author: tool-draft`, `review_status: PENDING_CLINICIAN_REVIEW` until the PI approves. | Coverage counts per rule |
| P1.19 | K16 | `ChecklistExtractor` takes its terms from the native-reviewed synonyms; fails with a clear message while they are TODO. | Existing tests |
| P1.20 | K18, K19 | `finetune --seed`; pass `repair`, `focus`, `sweep` through `experiment.reader_factory`; document `backend: {path: …}` for fine-tuned checkpoints. | Existing tests |
| P1.21 | K21 | `compare-labels` also reports positive-specific agreement per finding. | Fixture |
| P1.22 | bench | Add `probe-v4` to the `--set` choices of `bench` and `asr-roundtrip`. | CLI test |

DoD: all tests green; P0.2 replay unchanged; `docs/metrics.md` updated to match every new or
changed metric; one line per task in `docs/decisions.md`. **Gate.**

### P2. Literature and positioning (2–3 days; can overlap P1)

1. Run AutoResearchClaw stages 1–9 only (Appendix A.1), or do the same by hand if it will not install.
2. Build `paper/related_work/refs.bib` and `notes.md` (one line per paper: what it shows, how
   this study differs). Verify every entry resolves to a real record.
3. Read in full and summarise the nearest work: ALLMTS (NeurIPS 2026), Guideline-as-Oracle
   (arXiv 2608.04772), AskDoc, AmarDoctor and its Bengali biomedical ASR paper, DocTalkBN,
   BanglaHealthNER. Cover also: LLM triage evaluations and their under-triage findings; clinical
   negation detection and Bangla negation; typed-decision models (Laya, Jev documentation);
   Bangla ASR benchmarks; calibration and selective prediction; value-of-information questioning;
   digital IMCI tools; official 2026 Bangladesh measles and dengue situation reports.
4. Look specifically for (a) published triage-quality targets for under- and over-triage, to
   ground the loss-matrix rationale, and (b) cohort papers with symptom prevalence, to source
   base rates. Record page numbers.
5. Write `paper/positioning.md`: the gap; the three nearest works and the one-sentence
   difference from each; which claims in section 3.7 survive.

DoD: ≥ 40 verified references; positioning note. **Gate.**

### P3. Guideline reference standard (about 1 week)

| Task | Detail |
|---|---|
| P3.1 | Download the four guideline documents and any official training modules into `docs/sources/` (not committed if the licence forbids); record title, edition, year, URL, sha256 in `docs/sources/README.md`. |
| P3.2 | Transcription pass A (this session): fill `rules.yaml` and `findings.yaml` (`safety_class`, `decision_relevance`, question order) with page and quote. Leave `TODO` where the text gives nothing. |
| P3.3 | Transcription pass B: a **separate session that is told not to read pass A's files**, or the PI by hand, writing to `configs/_passB/`. |
| P3.4 | Diff A and B; reconcile each difference against the page; save `docs/sources/transcription_diff.md` with the agreement count (G2). |
| P3.5 | Collect printed worked cases into `rule_cases.yaml` with sources; run `tests/test_clinical_rules.py` (G3). |
| P3.6 | Base rates and the loss-matrix rationale from the sources found in P2.4 (section 3.3). |
| P3.7 | N1 and N2 fill `bn` and `synonyms_bn` in `findings.yaml` and review `bangla.yaml` and `lexicon.yaml`. These are development artefacts and may still change until registration. |
| P3.8 | Produce `docs/rule_review_packet.md`: every item, its quote and page, and a tick box. The PI checks each against the source and sets `APPROVED`. |
| P3.9 | Replace the file headers that say "clinician" with the standing wording of rule 8. |

DoD: no placeholder and no unsourced value; G2 and G3 numbers recorded; the PI has approved the
rules. **Gate.** The reading-only experiments (P4, P5, D1, P7) do not wait for this gate.

### P4. Method improvements, on development data only (about 1 week)

Development data: probes v1 and v2, the live scripts, synth-dev, and later the calibration and
dev splits. Never v3, v4 or test. Every change is an option whose default is today's behaviour.

| ID | Change | Where | Success on development data |
|---|---|---|---|
| M1 | **Present-only sweep** (`sweep=1`): for findings the gate would skip, ask the model anyway, then move its `absent` mass to `not_discussed` before fusion. | `smart.py`, at the `ask = […]` gate | Missed present falls toward plain `jev`; false absent stays ≤ 0.001; false present reported |
| M2 | **Clause-correlated evidence** (`evidence_model: clause`): one reading-error draw per evidence clause instead of one per finding. | `engine.py`, using the clause ids smart readers already return | The "none of them" scenario of decision 55 no longer inflates P(GO_NOW); invariants still hold |
| M3 | **No-evidence residual**: fit how the lexical reader's unexplained mass is split (present / absent) on calibration data, instead of the fixed half-and-half (K10). | `bangla.py lexical_reading`, `bangla.yaml` | Reliability of P(GO_NOW) improves (metric from P1.12) |
| M4 | **Grouped questions in experiments**: let the interactive harness use `question_groups`. | `voi.py`, `harness.py` | Fewer questions at unchanged under-triage on dev |
| M5 | Choose `ref`: the smart reader configuration with the best development trade-off. | section 3.5 | Written down with its numbers before P6 freezes anything |

DoD: each option benchmarked, a short entry in `docs/decisions.md`, defaults unchanged.
**Gate: the PI picks the registered configuration.**

### P5. Fine-tune Laya for Bangla (the core of Track 1; about 3 weeks)

Idea in one line: fine-tune the **pretrained** Laya multilingual checkpoint, in the input format
the reader uses, on varied calls whose labels code already knows, then fix its own mistakes and
score it against **human** labels it never saw.

Before writing any LLM client (the call writer in P5.3), load the `claude-api` skill or the
equivalent docs of the provider used. Development data for everything in P5: probes v1 and v2,
the live scripts, synth-dev, and the 50 development cases of D1 once they exist. Never probe v3,
the D1 test cases, or test audio.

**P5.0 Tooling (small changes, one test each)**

| Task | Change |
|---|---|
| P5.0a | Read the current Laya repository (`docs/finetune.md`, the fine-tuning notebook, release notes) and confirm the numbers cited in section 2A. Decide: upgrade from 0.3.11 and use `laya-train`, or keep `src/triage/finetune.py` and add what it lacks. Record the decision in `docs/decisions.md`. Re-run the full test suite after any upgrade. |
| P5.0b | `finetune`: `--train-files a.jsonl b.jsonl …` and `--dev-file` (today it reads only `data/synth`); `--seed` (P1.20); `--loss soft-ce|rlcd` with soft-ce the default; `--epochs` chosen by development NLL with early stopping; `--shuffle-options` kept on. |
| P5.0c | `python -m triage gen-pool --n … --seed …`: code samples a specification (language variety; structure such as complaint, question and answer, correction, hedge, a sibling's or past illness as a distractor; 0–6 findings with their states; numbers), and an LLM writes the call from it. The specification **is** the label. Save the specification, the model, its version and the prompt hash with each call. |
| P5.0d | Specification check: the existing lexical reader and, optionally, one cheap LLM pass read each generated call; disagreements with the specification are flagged, and a random sample of flagged calls goes to N1 (P5.3). Report the flag rate. |
| P5.0e | Leakage report: character n-gram overlap between the training pool and every evaluation set; fail above a threshold fixed in advance. |

**P5.1 First true baseline (1–2 days; free cloud GPU)**

1. Kaggle or Colab T4. Fine-tune the pretrained checkpoint on the existing grammar corpus (D8),
   soft cross-entropy, three seeds:
   `python -m triage finetune --base convaiinnovations/laya --subfolder multilingual --out models/laya-ft-grammar --seed 0`.
2. Evaluate on probe v2 and the D1 development cases (or probe v1 until D1 exists). This is the
   number the from-scratch model never gave: what pretrained Laya learns from the current data.
3. If it already reaches Jev's development accuracy, P5.2–P5.5 become ablations, not rescue work.

**P5.2 Input format (cheap; Laya's own example found this mattered most)**

Compare on development data, fine-tuning each with the same data and seed:

- F1, today's plain format: the whole call or rolling window, all findings asked together.
- F2, today's smart format: only evidence turns and the health worker's questions.
- F3, one finding per question over only its evidence turns plus the preceding question.
- F4, F3 with short Bangla option descriptions in place of English ones, and neutral keys A/B/C.
- F5, F3 with the finding's native-speaker synonyms in the option text (when P3.7 provides them).

Keep the best format for the rest of P5 and record it; the live reader must use the same one.

**P5.3 Build varied training data (D9)**

| Source | What | Why |
|---|---|---|
| T1 | LLM-written calls from code-sampled specifications (P5.0c); nested sizes 300–2,400 (E21); 30% converted to dialect (`docs/dialect.md` step 4) | Variety of wording that a hand grammar cannot reach; labels known by construction |
| T2 | Banglish and mixed-script versions of T1 calls with realistic spelling variation (written by the LLM from the same specification, not transliterated by rule) | Romanized text is where every reader is weakest |
| T3 | Hard negatives: a sibling's or neighbour's symptoms, past illnesses, questions without answers, findings never mentioned, negation inside long sentences, corrections | Teaches the errors that matter most: false denials and false presents |
| T4 | 300–500 short training calls written by N1 and N2 (separate from probe v4; written after probe v4 is frozen, never from its cases) | Native phrasing; the study above found LLM-written data stalls without it |
| T5 | Recognised-speech versions of development text (cached TTS round trips; development recordings once they exist), paired with their clean labels | Real recognition errors instead of the simulated noise function (K17) |
| T6 | The grammar corpus (D8) | Free; kept for the data-mix ablation |

N1 reviews 100 random calls flagged by P5.0d and says whether the call or the specification is
wrong; drop or fix accordingly, and report the estimated label-noise rate. Neither the LLM nor
N1/N2 writing T4 ever sees probe v3, probe v4 or test audio. Write `data/train_bn/manifest.json`
(counts by source and variety, flag rates, model versions, prompt hashes, cost).

**How T1 is written (2026-12-09, from `docs/research_dialect_data.md` §3 and §6; pending PI approval)**

- **Specifications are diverse by design, not repeated.**
  - At least 50 realistic items per finding × label cell: 23 three-way findings × 3 labels = 69
    cells, about 430 calls.
  - Pairwise covering over style × dialect × hard pattern × label, so every pair of values appears
    10–20 times. The hard patterns are plain, negation, correction, sibling distractor,
    numbers/duration and hedge.
  - Persona, region and digressions are drawn at random.
  - Each call yields its present and absent findings plus 2–4 sampled "not discussed" findings,
    about 6–10 items per call.
- **Real calls are never training data (PI, 2026-12-09).** No real-call text reaches the
  generator, the judge prompts, the dialect converter or any training file. Only aggregate counts
  from dev-A are used (next point), and dev-A errors are passed on as cell descriptors only.
- **Real-call statistics, not real text.** Length (turns, tokens) and messiness quotas
  (corrections, off-topic stories, host interruptions) are sampled from dev-A counts. LLM dialogues
  are measurably too clean: 1–6% disfluency against 15–30% in real calls.
  - Measure what share of real calls exceeds Laya's ~768-token state window. If many do, the
    window or chunking may matter more than data volume.
- **Judge = label faithfulness only.** A different model family from the generator checks that
  every specification label holds and that no unlisted finding is mentioned. Never filter on
  "looks real": that collapsed F1 to 0.26 in the cited study.
- **Models.**
  - Generators: Gemini Flash-class as primary; gpt-oss-120b on Groq as secondary (one free key; the
    8K tokens/minute and 200K tokens/day limits allow about 40–60 long calls a day).
  - qwen3.8-27b: pilot only.
  - Claude Haiku 5.5 (Batch) is a pilot arm, **through an Anthropic API key only**. The Commercial
    Terms (D.4) bar only *competing* models. A Claude Pro subscription falls under the Consumer
    Terms (§3, effective 2025-10-08), which bar using the Services "to develop or train any
    artificial intelligence or machine learning algorithms or models", and bar automated access
    without an API key. So training data is never generated through a Pro session.
  - Model names and prices are read from the provider pages on the day of the run, not from this
    file.
- **Pilot (about $4), before any bulk generation.**
  - Stage A: 40 specifications × 3 generators; label-F1 ≥ 0.90 and Bengali script ≥ 95% to pass.
  - Stage B1: chrF of each dialect converter against about 700 held-out native references, at
    k = 0 / 5 / 10 retrieved pairs, with a check for output copied from the standard sentence.
  - Stage B2: 20 calls × 5 dialects, back-translated and re-labelled.
- **Template mix.** Keep all D8 items; at the chosen size compare merged, template-then-realistic
  and templates at 50%.
- **Budget**: pilot ≈ $4 + generation ≈ $6.4 + dialect conversion ≈ $3.4 + judging ≈ $1.1, about
  **$15** paid. This is arithmetic from list prices, not a quote. Real calls never go to a free tier.
- **N1/N2 (T4 and the flag review)** wait until native speakers are available (PI, 2026-12-09).
  Until then the label-noise estimate comes from cross-family disagreement and is reported as a
  silver estimate.

**P5.4 Train**

1. `python -m triage finetune --base convaiinnovations/laya --subfolder multilingual --train-files data/train_bn/train.jsonl --dev-file data/train_bn/dev.jsonl --out models/laya-bn-v1 --seed 0`, soft cross-entropy, the P5.2 format.
2. Three seeds for the main configuration. Choose among configurations on the 50 D1 development
   cases (human labels). Fit the calibrator and the fusion weight there too.
3. Baseline B2: an ordinary 3-way classifier on the same encoder, data and format.

**P5.5 Error-driven corrections (one or two rounds)**

Run `laya-bn` on all development data. Tag each error (variety, negation, correction,
distractor, long call, recognition error, quantity). For each tag, write 20–50 new training calls
targeting it (T1-style generation plus N1/N2 edits), add them, retrain, re-measure. Stop when a
round gains less than one point on the development cases. The D1 test cases are never looked at.

**P5.6 Experiments that make it a paper** (ids in section 6)

| Id | Question | Arms |
|---|---|---|
| E19 | How close does fine-tuned Laya come (H0)? | `laya-bn`, `laya-bn-smart`, `laya-ft-grammar`, zero-shot `laya`, `jev`, `jev-smart`, `llm-reader`, `lexical`, B2; on D1 test, probe v3, the DocTalkBN calls, recorded calls |
| E20 | Which data matters? | T6 only; T1; T1+T2; T1+T2+T3; +T4; +T5; with and without P5.5 corrections |
| E21 | How much data is enough? | 0, 300, 600, 1,200, 2,400 realistic calls on top of all D8 items, nested, 3 seeds each (5 for the two finalists). Score on dev-B with a call-level paired bootstrap (2,000 resamples). Primary metric: macro-F1 over present/absent/not discussed, averaged over the 23 three-way findings. **Stop** at the smallest N where the 95% CI of the gain from N to 2N includes 0 and the gain is under 1.0 macro-F1, or where an inverse-power-law fit predicts under 1.0 for the next doubling. In both cases danger-sign recall must have stopped rising. Rerun any seed near the majority baseline. With about 120 dev-B calls this reads "the next doubling is not detectably better". Native calls (T4) at 0, 100, 300 and 500 once N1/N2 exist |
| E22 | Does the input format matter? | F1–F5 of P5.2 |
| E23 | Does the training recipe matter? | soft-ce vs RLCD; epochs; `--shuffle-options` off; smart-format share; B2 |
| E24 | Is it fast and cheap enough? | median and p90 per turn on the laptop CPU and on a T4; cost per 1,000 calls for `laya-bn`, `jev`, `llm-reader` |

Every comparison is a paired case-cluster bootstrap on human labels. Report each error tag's
share for the final model in the paper's error analysis.

**P5.7 If it still falls short** of Jev on development data, in this order: more T3 and T4 aimed
at the remaining error tags; an intermediate fine-tune on existing Bangla classification or
inference data (check licences); continued masked-language-model pretraining of the encoder on
Bangla and Banglish text (DocTalkBN transcripts, public corpora) before task fine-tuning. If it
still falls short, report the gap: that is a result.

**P5.8 Make it real-time** (target: median ≤ 1 s per caregiver turn on the laptop CPU; today
5–17 s). Read Laya's documentation before each change and cite it. Profile first. Then, in order
of effort: ask only gated findings (the smart reader already does); `predict_batch` for all
questions of a turn; shorten the state to the evidence turns (the P5.2 format may already do
this); dynamic int8 quantisation; the ONNX Runtime agent Laya ships (`laya.onnx_agent`). Report
each step as an accuracy–latency point; keep a step only if accuracy on the D1 development cases
holds.

DoD: `laya-ft-grammar` baseline; chosen input format; training pool with manifest; `laya-bn-v1`
with training manifest and model card; E19–E24 reports; a latency figure for the final model.
**Gate.**

<!-- v3 distillation tooling, superseded by v4; kept below only until P5.0a confirms nothing in it is needed. -->
**(superseded) v3 P5.0 Tooling**

| Task | Change |
|---|---|
| P5.0a | `python -m triage teach --in pool.jsonl --out labelled.jsonl --model …`: runs the teacher (the `llm-reader` of P1.5) and writes calls in the existing training format (`turns`, `labels`, `quantities`, `statements: {finding: [[caregiver turn, state], …]}`), plus `teacher: {model, served version, prompt sha256, pass}`. The teacher returns, per caregiver turn, a list of {finding, state, evidence quote}. Code rejects any item whose finding is not in the registry or whose quote is not a substring of that turn. Quantities are returned as quoted spans and parsed by `numbers.py`, never by the model. Refusals and failed calls are counted, not dropped silently. |
| P5.0b | `python -m triage gen-pool --n … --seed …`: code samples a specification (language variety; structure such as complaint, question and answer, correction, hedge, distractor about a sibling or a past illness; 0–6 findings with their states; numbers), and a generator LLM writes the call from it. The specification is saved with the call. |
| P5.0c | `finetune --train-files a.jsonl b.jsonl --dev-file d.jsonl` (today it reads only `data/synth`), `--seed` (P1.20), and optional soft targets when two teacher passes disagree. |
| P5.0d | Leakage report: character n-gram overlap between the pool and every evaluation set; fail above a threshold fixed in advance. |

**P5.1 Teacher qualification gate (first; costs cents to a few dollars)**

1. Candidates named by the PI: a top-tier model (`claude-fable-5-2` or `claude-opus-5-5`).
   Cheaper candidates to measure beside it, because the teacher's price drives the budget:
   `claude-sonnet-5-5`, `claude-haiku-5-5`, a non-Anthropic model the keys already cover, and Jev.
2. Run each as `llm-reader` on the development data. Try two effort settings for the top model.
   Report accuracy on stated findings, false absent, missed present, by language variety
   (Banglish and regional forms are where teachers differ), with CIs.
3. Write the teacher prompt on development data only; freeze it (hash) before labelling.
4. **Gate.** The teacher must clearly beat zero-shot Laya and at least match Jev on development
   data. If no LLM matches Jev, stop and report: the teacher becomes "LLM and Jev agree", or the
   question becomes "can a local model match the hosted one". The PI picks the teacher knowing
   its measured accuracy and its cost per 1,000 calls.
5. Check the teacher provider's terms on using model outputs as training data and on releasing
   them, and record the answer. This decides what can be published in P9.

**P5.2 Build the pool (D9)**

| Source | What | Why |
|---|---|---|
| S1 | Calls generated from sampled specifications (P5.0b), by a model of a different family from the teacher where possible | Labels are known twice: from the specification and from the teacher |
| S2 | DocTalkBN transcripts **other than** the roughly 20 calls kept for evaluation (D6), if more of the corpus can be obtained; otherwise drop S2 | Natural spoken Bangla; mostly other complaints, so they teach "not discussed" on real text. The evaluation calls are never trained on. |
| S3 | The existing grammar corpus (D8) | Free; kept as an ablation arm |
| S4 | Recognised-speech versions of development text (the cached TTS round trips; development recordings once they exist), paired with their clean text | Teaches real recognition errors instead of the simulated noise function (K17) |

Neither the generator nor the teacher is ever shown probe v3, probe v4 or test audio. N1 and N2
never see the pool.

**P5.3 Label and filter**

1. Teacher labels every call (clean text for S4; the label is carried to its recognised version).
2. S1: keep a call only if the teacher's labels equal the specification's. Report the agreement
   rate. N1 reviews a random 100 disagreements and says which side was wrong; that gives a
   label-noise estimate and a second check on the teacher.
3. S2: two teacher passes; keep calls where they agree.
4. Write `data/distill/manifest.json`: counts by source and variety, agreement rates, teacher and
   generator versions, prompt hashes, cost.

**P5.4 Train**

1. Free cloud GPU (Kaggle or Colab T4):
   `python -m triage finetune --base convaiinnovations/laya --subfolder multilingual --train-files data/distill/train.jsonl --dev-file data/distill/dev.jsonl --out models/laya-distilled-v1 --seed 0`.
2. Three seeds for the main configuration. Choose among configurations on the 50 D1 development
   cases (human labels), not on teacher labels. Fit the calibrator and the fusion weight there too.
3. Baseline B2: an ordinary 3-way classifier on the same encoder and the same data.

**P5.5 Experiments that make it a paper** (ids in section 6)

| Id | Question | Arms |
|---|---|---|
| E19 | Does the student match the teacher (H0)? | teacher, `laya-distilled`, `laya-distilled-smart`, zero-shot `laya`, grammar-only fine-tune, `jev`, `lexical`, B2; on D1 test, probe v3, the DocTalkBN calls, recorded calls |
| E20 | Which data matters? | grammar only; S1 only; S1+S2; S1+S2+S4; all; with and without the agreement filter |
| E21 | How much data is enough? | 500, 1,000, 2,000, 5,000 calls (10,000 only if still rising) |
| E22 | Does the teacher matter? | students trained from the top teacher and from a cheaper one, same pool |
| E23 | Does Laya's own recipe matter? | `--rl-weight 0`; `--smart-share 0` and `1`; B2 |
| E24 | Is it fast and cheap enough to replace the teacher? | median and p90 per turn on the laptop CPU and on a T4; cost per 1,000 calls for teacher, Jev and student |

Every comparison is a paired case-cluster bootstrap on human labels. Where the student loses,
tag each error (variety, negation, correction, long call, recognition error) for the paper's
error analysis.

**P5.6 If the student falls short**, in this order: more varied S1 specifications aimed at the
error tags; more S2 and S4; a second teacher pass on low-agreement regions; a larger pool. Not
more epochs. If it still falls short, report the gap: that is the result.

**P5.7 Make the student real-time** (target: median ≤ 1 s per caregiver turn on the laptop CPU;
today 5–17 s). Read Laya's documentation before each change and cite it. Profile first. Then, in
order of effort: ask only gated findings (the smart reader already does); batch all questions of
a turn in one forward pass; shorten the state to the rolling window; dynamic int8 quantisation;
ONNX Runtime export; if still slow, distil the fine-tuned Laya once more into a smaller encoder.
Report each step as an accuracy–latency point; keep a step only if accuracy on the D1
development cases holds.

DoD: qualified teacher with measured accuracy and cost; pool and manifest; `laya-distilled-v1`
with training manifest and model card; E19–E24 reports; a latency figure for the final model.
**Gate.**

### P6. Text data (3–4 weeks, people-bound; recruit in week 1)

| Step | Command or action |
|---|---|
| P6.1 | N1 and N2 write probe v4 (D1); cross-label; `compare-labels`; adjudicate; freeze the hash. |
| P6.2 | Run every reader once on v4: `python -m triage bench --set probe-v4 --readers lexical jev jev-smart "jev-smart:sweep=1" laya laya-ft laya-ft-smart llm-reader llm-smart --conditions clean`. No changes afterwards. |
| P6.3 | `python -m triage draft-cards`, PI plausibility pass, `reference-label`, `validate-cards`. |
| P6.4 | `python -m triage split`; draw the D4 subset by seed; **`python -m triage lock-test`**. |
| P6.5 | `python -m triage generate --provider openrouter --model <pinned, family not evaluated> --seeds 0`. Print the expected call count first. |
| P6.6 | N1 screens a 10% sample for naturalness (pass / fail with reason); report the pass rate. Do not regenerate failures selectively: either keep all or regenerate all with a changed, logged prompt before labelling. |
| P6.7 | `export-labels` for the D4 subset → N1 and N2 label independently → `compare-labels` → adjudicate → `build-gold`. |
| P6.8 | Fidelity audit (section 4). Rewrite `docs/data_card.md` with real sizes. |

Annotation guide (write it as `docs/annotation_guide.md` before P6.1): label what the utterance
says, not what is likely; P / A / blank; a hedge ("maybe", "a little") still counts as P and is
flagged in a notes column; a yes/no answer is labelled for the finding the health worker asked
about; a correction is labelled on the turn where it is said; numbers go in the quantity columns
as spoken. Ten worked examples. Both annotators do the same 15 practice dialogues first and
discuss them; those 15 are not part of any set.

DoD: v4 frozen and run; cards approved; test locked; dialogues generated; gold built. **Gate.**

### P7. Speech data (2–3 weeks, overlaps P6)

Recording protocol (D5):

1. Scripts are the Bangla-variant dialogues of 40 test cards. Never the 14 live scripts: the ASR
   repair table was built from them.
2. Two people per call on a real phone call; record at the health-worker end (the true channel)
   and, where possible, the caregiver's local microphone as the clean copy.
3. Each call is recorded twice with different caregiver speakers. No speaker voices more than
   12 calls. Speakers may rephrase naturally.
4. A native speaker listens and corrects the script into the **reference transcript of what was
   said**; labels from D4 are carried over and re-checked against it.
5. Written consent from every speaker, including team members (`docs/consent_template.md`). No
   real health details. Audio stays in `data/real/` (git-ignored). Ask your institution in
   writing whether acted recordings need ethics review, and keep the answer; the paper's ethics
   statement quotes it.
6. `python -m triage transcribe-set …` (P1.16) → transcript dialogues with `speaker_id`,
   `stt_engine`, `channel`, `text_of`.

DocTalkBN (D6): write the loader from the actual files; pick the usable calls with the corpus's
own labels and a short native-speaker keyword list, not with the lexical reader; de-identify by
hand; N1 and N2 label. Report as a descriptive check with CIs and no significance claims.

Public speech (D7): confirm licences; sample by seed; run the engines; count how often
`asr_variants` rewrites a correct reference transcript (the false-repair rate).

DoD: D5 recorded, transcribed and through every engine; D6 loaded and labelled; D7 run; data
card updated. **Gate.** If D5 cannot be recorded, the paper says "no recorded speech" up front.

### P8. Development runs, registration, final run (about 1 week after P6)

1. Experiment YAMLs: systems from section 3.5; `primary: {comparators: [llm-e2e-g, checklist], rate: r*}`;
   LLM arms `decide_at: final` on all dialogues plus `every_turn` on a seeded 25% for timing.
2. `python -m triage run experiments/dev_replay.yaml` → `calibrate dev_replay` (temperature and
   mixture) → threshold grid on the calibration split (section 3.3) → `dev_recalibrated.yaml`,
   `dev_ablations.yaml`, `dev_smart.yaml`, `dev_interactive.yaml`.
3. Interactive mode cost check before running: calls ≈ cards × variants × strategies × systems ×
   mean questions. Default to one variant and a cheaper caregiver model; cap the budget.
4. Fix bugs only. Any tuning uses calibration or dev data and is logged in `docs/decisions.md`.
5. Fill every TODO in `docs/preregistration.md` and `configs/analysis.yaml`: hypotheses of
   section 3.6, the primary family, r*, Δ, loss matrix and rationale, sample-size statement,
   config and lock hashes, the wording of rule 8. Deposit it publicly (for example OSF) and set
   `Status: REGISTERED`.
6. `python -m triage run experiments/final_test.yaml` and `final_interactive.yaml`. Once.
7. Speech arm of the final run: the same systems on the D5 transcripts of the test cards.
8. Error analysis: each call in `runs/final_test/under_triage/` is assigned to one stage
   (speech, reading, state update, rule, information never said) by two team members
   independently; report agreement.

DoD: registered pre-registration; final reports; error table. **Gate: the PI accepts the
results before any writing.**

### P9. Writing, audit, submission (2–3 weeks)

1. **Ledger.** `experiments/build_ledger.py` reads `runs/*/metrics.json` and manifests and writes
   `paper/results_ledger.json` (value, CI, n, run, config hashes, commit). No hand-typed numbers
   downstream.
2. **Raw materials** generated from the ledger and docs: idea summary (thesis, design, section
   3.1 safeguards, what is not claimed); experimental log (per experiment: setup, tables with
   CIs, plain factual observations, including null and negative results); figures from
   `runs/*/figures/`; the venue's template and limits.
3. **Draft** with PaperOrchestra (Appendix A.2), or by hand from the same materials.
4. **Audits before a human reads it:**
   - Numbers: `paper/audit_numbers.py` fails on any number in the `.tex` that is not in the ledger.
   - Citations: every entry resolves; spot-read that each source says what it is cited for.
   - Claims: `peer-review` skill's claim–evidence matrix; every asserted finding maps to a row
     of `paper/claims.md`. Apply section 10.
   - Reporting: TRIPOD-LLM checklist and the STARD-AI items on index test and reference standard.
   - Rubric: re-rate with `scholar-evaluation`; any criterion still below 3 gets a paragraph in
     Limitations or a fix.
5. Rewrite abstract, introduction, limitations and ethics by hand. Add data and code
   availability, the AI-assistance disclosure the venue requires, and author contributions.
6. Simulated review (a fresh session with the venue's form), then at least one outside human reader.
7. Clean-clone reproduction: install, tests, `--offline` replay of every table from a released
   cache archive (K23). Tag the commit; archive code and data with a DOI.
8. Release: probes v3 and v4, cards, dialogues, gold labels, the synthetic corpus, transcripts.
   Audio only if every speaker's consent covers release.

DoD: compiled PDF within limits; all audits pass. **Gate: the PI submits.**

---

## 6. Experiment matrix

| ID | Question | Data | Systems | Main metrics | Phase |
|---|---|---|---|---|---|
| E1 | Do ASR repairs help on held-out recognised text? | probe v3 through TTS → STT | lexical ± repair, laya-smart ± repair, jev, jev-smart | missed present, false absent, WER/CER | P0 |
| E2 | Which reader reads best on native-written calls (H1)? | probe v4 | all readers incl. `llm-reader`, `llm-smart`, B2 | stated accuracy, false absent, false present, missed present, flips; paired cluster bootstrap | P6 |
| E3 | Same on the earlier frozen set | probe v3 | as E2 | as E2 | P6 |
| E4 | Does fine-tuning work and transfer? | synth-test, probes v2/v3/v4 | laya, laya-ft (3 seeds), laya-ft-smart, B2; ablations | as E2, with seed spread | P5, P6 |
| E5 | What does each part of the smart reader do? | probe v2 for design, v4 for the report | `gate=0`, `rotate=0`, `repair=0`, `sweep=1`, `w=` | false absent against missed present | P4, P6 |
| E6 | Calibration (H2) | calibration → test | jev, laya-ft, smart readers; temperature and mixture | NLL, ECE (all and stated), Brier, reliability | P8 |
| E7 | Decision probabilities | test | `ref` ± M2 ± M3 | Brier and reliability of P(GO_NOW), P(ISOLATE) | P8 |
| E8 | Decisions, primary (H3) | test, clean text | section 3.5 | guideline-referenced under-triage at r* (non-inferiority vs `llm-e2e-g`; superiority vs `checklist`); over-triage; any-level under-triage; mean loss; isolation sensitivity and specificity | P8 |
| E9 | Who reads versus who decides | test | `oracle`, `ref`, `llm-reader`, `llm-e2e-g`, `llm-e2e-0` | under-triage decomposition | P8 |
| E10 | Does ESCALATE catch what would be missed? | test | `ref` | missed-and-not-escalated; escalation precision | P8 |
| E11 | Questioning (H4) | test, simulated caregiver | voi, fixed, random, fixed-to-completion; ± M4 | questions to decision, under-triage (non-inferiority), time to flag | P8 |
| E12 | Spec ablations | dev | 3-way vs yes/no; ± colloquial examples; window vs full call; LLM windowed vs full | reading metrics, under-triage | P8 |
| E13 | What does recognised speech cost? | D5 paired with its clean text | `ref`, `jev`, `lexical`, `laya-ft-smart`, `llm-e2e-g`; each STT engine; phone vs clean channel | WER/CER; change in reading metrics and in under-triage, within call | P8 |
| E14 | Real broadcast speech | D6 | readers; engines | descriptive, with CIs | P7 |
| E15 | Sensitivity | dev | `ref` | under- and over-triage across loss ratios and base-rate ±50% | P8 |
| E16 | Speed and cost | live scripts; final systems | all | median and p90 per turn; cost per 1,000 calls | P8 |
| E17 | False repairs on real speech | D7 | repair table | rewrites of correct text per 1,000 words | P7 |
| E18 | Subgroups (exploratory) | test | `ref` | by variant, difficulty tag, age band, speaker | P8 |
| E19 | **Track 1 primary (H0):** does the student match the teacher? | D1 test; also probe v3, DocTalkBN calls, recorded calls | teacher, `laya-distilled` (± layer), zero-shot `laya`, grammar-only fine-tune, `jev`, `lexical`, B2 | stated accuracy (non-inferiority, margin δ), false absent, missed present, calibration | P5 |
| E20 | Which training data matters? | D1 test | students trained on each mix of S1–S4 | as E19 | P5 |
| E21 | Learning curve | D10 dev-B (stopping), D10 test and D1 test (final) | 0 to 2,400 realistic calls (P5.6) | stated accuracy against pool size and labelling cost | P5 |
| E22 | Does the teacher's quality carry over? | D1 test | students from two teachers | as E19 | P5 |
| E23 | Does the typed-decision recipe matter? | D1 test | Laya variants, B2 | as E19 | P5 |
| E24 | Speed and cost against the teacher | live scripts | teacher, `jev`, student at each P5.7 step | latency per turn, cost per 1,000 calls, accuracy | P5 |

Track 1 uses E1–E5, E13 (reduced), E14, E16 and E19–E24. The rest belong to Track 2.

---

## 7. Paper outline

| § | Content | Built from |
|---|---|---|
| 1 Introduction | Dual outbreak; phone triage; the risk of a model that decides; reading as the auditable step; the false-denial error; contributions (section 3.7) | `study_spec.md`, `paper/positioning.md` |
| 2 Related work | P2 threads; an explicit paragraph on ALLMTS and Guideline-as-Oracle | `paper/related_work/` |
| 3 System | Findings and 3-way reading; state rules; engine and invariants; VOI; language layer; smart reader | `decisions.md`, code |
| 4 Reference standard | Section 3.1 with the G2 and G3 numbers; what it does and does not establish | `docs/sources/` |
| 5 Data | D1–D8, authorship, κ, fidelity audit, splits, lock | `data_card.md` |
| 6 Setup | Systems, fairness of the LLM arms, metrics, statistics, registration and deviations | `metrics.md`, `preregistration.md` |
| 7 Results | H1 → H2 → H3 → H4 → speech → fine-tuning → sensitivity → cost | ledger |
| 8 Error analysis | Stage attribution of under-triaged calls; reading-error taxonomy on v4 | P8.8 |
| 9 Discussion | The safety–recall trade-off; when an LLM is enough; offline use | |
| Limitations, Ethics | Rule 8 wording; acted speech; designed cards; no patients; consent | `limitations_and_ethics.md` |

Tables: data sets; readers on v4 and v3; calibration; decisions with the primary comparison;
decomposition (E9); questioning; speech; ablations; cost. Figures: architecture; the
safety–recall plane (false absent against missed present, one point per reader with CI bars);
reliability diagrams; risk–coverage; loss-ratio sensitivity.

---

## 8. Statistics

- Primary inference: paired case-cluster bootstrap of the difference in guideline-referenced
  under-triage at r*, `ref` minus `llm-e2e-g`; non-inferior if the upper one-sided 97.5% bound is
  below Δ. Holm over the registered family of two. McNemar is secondary.
- Everything outside the registered family is labelled exploratory.
- Reading comparisons: paired case-cluster bootstrap; recordings clustered by speaker as well.
- Sample size (formula in `docs/metrics.md`; inputs are the PI's). Illustration with three
  dialogues per card: 48 GO_NOW test cards give 144 calls; at an under-triage rate near 0.10
  and within-card correlation 0.5 that is a half-width of about ±0.07. Report the achieved
  width, and say plainly that the study is sized for estimation, not for small differences.
- A non-inferiority margin must be chosen before the data. Rough arithmetic for this sample: even
  if the two systems are truly identical, the upper bound of the difference will sit around
  0.07–0.10 (depending on how correlated their errors are), so a margin tighter than that cannot
  be met, and a good chance of meeting it needs a margin nearer 0.10–0.14. Compute this properly
  in code before registration. If the PI wants a tighter margin, enlarge the card set: cards
  are cheap, and labelling is not needed for the primary outcome.

---

## 9. Risks

| Risk | Response |
|---|---|
| The fair LLM arm matches or beats `ref` | Planned for: the result is still a paper (equal agreement at a fraction of the cost, deterministic and auditable), or an honest negative finding plus the benchmark |
| No printed worked cases in the guidelines | G3 reported as zero; G2 carries the reference; say so |
| Native volunteers drop out | Nothing is submittable without D1: recruit three, need two |
| DocTalkBN calls unusable | Drop E14; say there is no non-acted speech |
| Recording cannot happen | Speech results fall back to TTS and public corpora; state it in the abstract-level limitations |
| Fine-tuning does not transfer | Report it; the offline arm becomes the lexical layer |
| Free-tier quotas | A paid Gemini or OpenAI key for a few dollars (PI decision) |
| LLM cost | `decide_at: final`; a cheaper pinned model; print call counts before running |
| A pinned hosted model changes | Run each experiment's hosted calls in one sitting; the cache preserves them |
| A writing tool inserts a number or citation | The audits in P9 |

---

## 10. What the paper must not claim

- Clinical validity, safety for patients, or deployment readiness.
- That any clinician reviewed rules, cards or labels.
- "Under-triage" without "guideline-referenced"; "real calls" for acted speech.
- That designed cards represent the real mix of callers.
- Any decision-level number from placeholder or unapproved rules.
- That probes v1, v2, the live scripts or synth-dev are held out, or that v3 is native-written.
- That `laya-tiny-bn-v1` is fine-tuned Laya.
- That simulated ASR noise measures speech-recognition robustness.
- A new architecture, or a new distillation method.
- That the student is "as smart as" the teacher: only "non-inferior on this task, on these test
  sets, within margin δ", or the measured gap.
- That Bangla speech recognition is solved, or that LLMs triage at any stated accuracy, unless
  the number was measured here or is cited from a paper that was read.
- Any accuracy measured against teacher labels as if it were accuracy.
- "Pre-registered" unless the registration is public and dated before the final run.

---

## 11. Calendar and effort (estimates)

Track 1 (the paper):

| Week | Agent sessions | People |
|---|---|---|
| 1 | P0; P1 Track 1 tasks; P5.0 tooling | PI: decisions D1, D4, D5, D11–D13; recruit N1 and N2 |
| 2 | P5.1 teacher gate; P2 literature | N1, N2: practice labelling; start probe v4 (200 cases) |
| 3 | P5.2–P5.3 pool, labelling, filtering | PI picks the teacher; N1 reviews 100 disagreements |
| 4 | P5.4 training; first E19 on development data | Probe v4 cross-labelled, split, frozen |
| 5 | E19–E23 on the frozen test; P5.6 if needed (using development data only) | Speakers record about 30 calls |
| 6 | P5.7 speed; E13, E14, E24 | N1 checks transcripts |
| 7–8 | P9 ledger, draft, audits, reproduction | PI and one outside reader; PI submits |

People-hours for Track 1: about 20 for probe v4, 3 for the disagreement review, 6 for recordings
and transcript checks.

Track 2, only if pursued afterwards (the v2 calendar):

| Week | Agent sessions | People |
|---|---|---|
| 1 | P0; start P1 | PI: decisions D1–D6; recruit N1, N2 and speakers; write to the institution about recordings |
| 2 | P1 gate; P2 | N1, N2: practice labelling; start probe v4 |
| 3 | P3 transcription passes; P4 | PI: second transcription pass or its review; N1, N2: synonyms, probe v4 |
| 4 | P3 gate; P5 on a cloud GPU | PI approves rules; probe v4 cross-labelled and frozen |
| 5 | P6.2–P6.6: readers on v4, cards, lock, generation | N1: dialogue screening. **Checkpoint: a reading-only paper is possible from here.** |
| 6–7 | P7 tooling; transcription | N1, N2: gold labels; speakers: recordings |
| 8 | P8 development runs, calibration, registration | PI registers |
| 9 | P8 final run, error analysis | Team: stage attribution |
| 10–11 | P9 ledger, draft, audits | PI and one outside reader |
| 12 | P9 reproduction, release, submission | PI submits |

Teacher labelling cost, Track 1 (arithmetic, not a quote). Assumption to replace with measured
usage from P5.1: about 1,200 input and 600 output tokens per call, including the model's
thinking. Per 10,000 calls, one pass, at Anthropic list prices cached on 2026-11-03:
`claude-haiku-5-5` about $4; `claude-sonnet-5-5` about $84; `claude-opus-5-5` about $168;
`claude-fable-5-2` about $336. The Batch API halves these but needs an Anthropic key (not
available through OpenRouter, whose prices may also differ). Generation cost depends on the
generator chosen. The v4 plan (P5.3) needs no teacher pass; its generation, conversion and judging
total about $15.

Other money (estimates, not quotes): Jev capped at $1 in total for now (PI, 2026-12-11; measured about $0.0001 per call); LLM arms $40–120 depending on the model and
`decide_at`; generation and simulated caregiver $10–40; speech under $20; fine-tuning $0;
PaperOrchestra unknown, so cap the key.

---

## 12. Decisions for the PI

| # | Decision | Recommendation |
|---|---|---|
| D1 | Venue and deadline | A low-resource NLP venue; pick one in week 1 so the template is known |
| D2 | Accept the guideline-referenced design of section 3 and add rule 8 to the spec | Yes |
| D3 | Who does transcription pass B | The PI by hand if time allows; otherwise an isolated second session |
| D4 | Evaluated LLM and generator models (different families), routed through OpenRouter | One strong evaluated model; a different family as generator; a cheaper caregiver model |
| D5 | Paid Gemini or OpenAI key. **Superseded 2026-12-11:** Azure for Students credit instead; no paid Gemini | Done |
| D6 | Card count and split fractions (section 4) | 180 cards; 1/6, 1/6, 2/3 |
| D7 | Primary loss ratio and its written rationale; r*; margin Δ | Decide after P2.4, before P8 |
| D8 | Gold-label subset size (section 4) versus the spec's "label everything" | The subset; record it as a deviation from the spec |
| D9 | Release terms for data and audio | CC BY 4.0 for text; audio only with consent |
| D10 | Cite the K-Dense skills paper if the skills materially shape the manuscript (their licence text asks for it) | Decide at P9 |
| D11 | Adopt section 2A (Track 1 first) and amend `docs/study_spec.md` accordingly | Yes |
| D12 | Teacher model and labelling budget | Decide after the P5.1 numbers: the cheapest candidate whose accuracy is within a point or two of the best |
| D13 | An Anthropic API key for batch labelling at half price, or OpenRouter only | A key, if the chosen teacher is an Anthropic model |
| D14 | Non-inferiority margin δ for H0 | Fix it before probe v4 is run; with about 400 stated findings a margin under about 3 points will be hard to meet. Compute it in code first. |
| D15 | Release of the distilled checkpoint and the teacher-labelled corpus | Only as the teacher provider's terms allow (P5.1 step 5) |
| D16 | Data quantity: the E21 learning curve (300–2,400 realistic calls, stopping rule) instead of a fixed 5,000 | Yes (`docs/research_dialect_data.md` §3) |
| D17 | 354 real calls split by channel into dev-A / dev-B / test (about 120 / 120 / 114) | Yes |
| D18 | Dialect plan of `docs/dialect.md` §4: day-one grep, Probe A, word-list cues in the language layer, retrieval conversion of 30% of calls, character noise; no translator in front of the reader | Yes |
| D19 | Paid budget of about $15 (pilot $4 first) on one Gemini key and one Groq key. **Superseded 2026-12-11:** no paid Gemini. Generation and real-call labels use the PI's Azure for Students credit ($30 cap in code); the free Gemini key is used for synthetic text only | Done |
| D20 | Add Claude Haiku 5.5 as a generator through an Anthropic API key (about $1 per 1,200 calls on Batch); never through the Pro subscription | Yes, if the pilot shows its Bangla passes the Stage A rule |

---

## Appendix A. Tools

### A.1 AutoResearchClaw (aiming-lab, MIT, v0.5.0): stages 1–9 only

It writes and runs its own experiment code and has no documented way to use an existing
repository, so it must not generate this study's experiments. Use: stages 1–2 (framing), 3–6
(literature search and screening; gate at 5), 7–8 (synthesis and rival hypotheses), 9
(experiment-design critique; gate; **abort here**).

- Install outside this repository, Python 3.11+. Windows is not stated as supported: use WSL2
  or Colab if `researchclaw doctor` fails.
- `cp config.researchclaw.example.yaml config.arc.yaml`; `llm.provider: "acp"` with
  `llm.acp.agent: "claude"` (no API key), or `"openai-compatible"` with `base_url` and
  `api_key_env`; `hitl.enabled: true`; set `hitl.cost_budget_usd`; put this plan's sections 2
  and 3 into `prompts.extra_prompts`.
- `researchclaw run --config config.arc.yaml --topic "<one paragraph from section 3.7>"`.
  Approve gate 5 after reading `stage-5/shortlist.jsonl`; at gate 9 save `stage-9/exp_plan.yaml`
  and abort.
- Forbidden: `--auto-approve`, stages 10–15, `experiment.mode: simulated`, any number from its
  `artifacts/`.

### A.2 PaperOrchestra (google-research, Apache-2.0): drafting from supplied results

- Clone outside this repository; Python 3.11; `pip install -r requirements.txt`; `.env` with
  `GEMINI_API_KEY` or `OPENAI_API_KEY` (Anthropic and OpenRouter are not documented);
  `SEMANTIC_SCHOLAR_API_KEY` optional.
- Read `paper_writing_cli.py` first: the README does not document the raw-material file names,
  whether figures can be supplied, or the output layout.
- `python paper_writing_cli.py --raw_materials_dir <dir> --latex_template_dir templates/<venue> --output_dir paper/orchestra_out --use_plotting false`.
  Add the venue's template as a new folder under its `templates/`.
- It sends unpublished material to Google or OpenAI: the PI confirms once.
- Its output is a draft. Nothing in it is trusted until the P9 audits pass.

### A.3 Skills (installed in `.claude/skills/`, K-Dense, MIT, commit `ec59a29`)

| Skill | Use |
|---|---|
| `scholar-evaluation` | Re-rate the five criteria at the P4, P8 and P9 gates; track movement against `PROJECT_EVALUATION.md` §3 |
| `scientific-critical-thinking` | Structure every critique as strengths, then critical / important / minor concerns with a remedy |
| `peer-review` | Claim–evidence matrix and the statistics and reproducibility audit on the draft; reporting-guideline selection. Its intake step asks who authorises the review: the PI is the author. |

Both external tools and the skills are optional aids. If one will not install within half a
day, do that step by hand and move on.

## Appendix B. Sources

AutoResearchClaw repository and docs; PaperOrchestra repository and project page; K-Dense
Scientific Agent Skills repository; web searches of 2026-11-16 for prior work and data (ALLMTS,
Guideline-as-Oracle, AskDoc, AmarDoctor, DocTalkBN, BanglaHealthNER, Mendeley dengue dataset
10.17632/fmkp6fwrrk.1). Dataset sizes, licences and the content of prior papers are as reported
by search results and have not been checked against the sources themselves: P2 does that.
