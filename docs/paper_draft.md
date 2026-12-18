# Reading Bangla Health Call-ins with a Small Local Model: LLM-Written Training Calls, Two-Judge Filtering and a De-identified Broadcast Test Set

*Working source of the paper. The presentable version is `docs/paper/paper.pdf` (from `docs/paper/paper.html`).
Every number comes from a file the pipeline wrote; the source is named next to it.*

## Abstract

Health workers who take phone calls about sick children need to know, finding by finding, what the caller said:
is there a rash, did the fever start three days ago, does the child drink? We study a small local model for this
reading step in Bangla, including Banglish, code-mixed speech and regional dialects, and leave every triage
decision to code.

The reader is Laya, a 322M-parameter typed-decision model, fine-tuned on two kinds of training call:
- 6,000 calls written by a grammar (31,949 training items; 56,472 items in the final model with the pools below);
- 1,626 calls written by an LLM from code-sampled specifications, so their labels are known by construction.
  They came in three rounds; rounds 2 and 3 targeted the kinds of error the model made on held-out real calls,
  without using any real-call text.

A call was kept only if a judge from another model family and then a second, stronger judge both read the same 23
findings from it.

We evaluate on 354 real phone-in segments from 43 Bangladeshi and Indian Bengali TV and radio health shows. They
were de-identified under a six-layer protocol, split by channel, and labelled by majority vote of three LLMs
(86.3% unanimous).

On the 110 held-out test calls, read once, fine-tuned Laya reaches a macro-F1 of 0.825 [0.750, 0.881], up from
0.205 zero-shot and above the lexical baseline (0.713; +0.112 [+0.041, +0.185]) and three of four hosted general
LLMs, but below Jev (0.906; −0.080 [−0.155, −0.009]). Under simulated recognition noise the gap is −0.050
[−0.129, +0.029]. Its remaining errors are mostly invented findings. About 0.3 s per call on a T4 GPU.

We release the code, the generated training calls and the de-identification protocol.

## 1. Introduction

**Setting.** Measles and dengue circulate together in Bangladesh and West Bengal (World Health Organization, 2026; Saha et al., 2014). Fever with rash is common
to both, and families often first describe it on the phone. Hotlines, community health workers and TV and radio
phone-in shows take these calls in colloquial Bangla. The speech mixes in English words, is sometimes written in
Latin script (Banglish), and comes in strong regional dialects such as Chittagonian, Sylheti and Noakhali.

**Why a local reader.**
- Calls describe a child's health, so sending them to a hosted model is a privacy cost.
- Connectivity in rural areas is unreliable.
- A model that only reads, with code deciding, is easier to audit than one that decides.

We therefore separate reading from deciding. The model returns, for each of 23 findings, a distribution over
*present*, *absent* and *not discussed*, plus verbatim number phrases. Code turns these into triage decisions
under fixed safety rules.

**Gap.** Small multilingual encoders read Bangla symptoms poorly out of the box, and they handle negation and
hedging especially badly. Zero-shot Laya reaches a macro-F1 of 0.224 on real dev-B, below the lexical baseline
(0.745), and reads 32% of never-mentioned findings as denied (`runs/bench/p51s0--real-dev-b`). Training data with labels
is the bottleneck. Real calls are few and sensitive, and no clinician was available to label them.

**Contributions.**
1. **A training-call generator with two-judge filtering.**
   - Code samples what each call must establish: findings, states, dialect, caller, corrections and distractors.
   - An LLM writes the call.
   - Automatic checks, a cross-family judge and a second, stronger judge discard calls whose labels a reader
     would not recover (§4).
2. **A de-identified real-call evaluation set.**
   - 354 broadcast phone-in segments, split by channel.
   - Speaker turns checked so that the text is unchanged.
   - Labels by three-model majority.
   - A written six-layer de-identification protocol that includes its own incident log (§5).
3. **A controlled study of fine-tuning a 322M local model:**
   - a learning curve over the number of generated calls;
   - a recipe sweep;
   - a comparison with a hosted typed-decision model, on real calls and under simulated speech-recognition noise
     (§6).

To our knowledge this is the first study of a small local reader for Bangla health call-ins with dialect
coverage, but we did not run a systematic literature search.

## 2. Related work

- **Bangla clinical and health NLP; Bangla dialect resources** (Bhattacharjee et al., 2022; Mahjabin et al., 2025).
- **LLM-generated training data and label faithfulness.** Synthetic data from LLMs; filtering by a model judge;
  the risk of shared biases between generator and judge (Wang et al., 2021; Zheng et al., 2023).
- **Typed-decision and classification readers versus generative LLMs** for structured extraction (Obeidat et al., 2025).
- **Negation and hedging detection** (NegEx; Chapman et al., 2001).
- **De-identification of clinical text** (Dernoncourt et al., 2016).

## 3. Task and system

**Task.** Input: a call as a sequence of turns, each tagged HW (the health worker, or the show's side) or CG (the
caller). Output, for each of 23 three-way findings: a distribution over present, absent and not discussed for
*the patient*, meaning the person the caller asks about. Four quantities are also read as verbatim number
phrases: age, days of fever, measles-rubella vaccine doses and breathing rate. Numbers are parsed by code. The
findings come from the project's registry (`configs/`). They cover fever–rash triage signs: rash, eye and mouth
signs, breathing, dehydration, bleeding, lethargy and measles contact.

**Laya.** A non-autoregressive typed-decision model. We use the `multilingual` checkpoint of
`convaiinnovations/laya` (Convai Innovations, 2026) (mmBERT-base encoder, Marone et al., 2025; 321.9M parameters;
laya 0.3.11). It answers typed questions about
a text state with calibrated option probabilities. Its state window is about 768 tokens: 1,024 tokens minus 256
for the question head, per the model card. Longer states are truncated from the left.

**Language layer and smart reader** (`src/triage/bangla.py`, `smart.py`).
- The layer is a transparent lexicon of cues: spelling folds, inflection-tolerant matching, clause-scoped
  negation, hedges, and yes/no answers linked to the preceding question.
- The smart reader:
  - skips the model when there is no evidence and the finding was not asked about;
  - shows the model only the evidence turns;
  - averages over rotations of the option order;
  - pools the model's distribution with the layer's.

**Fine-tuning** (`src/triage/finetune.py`).
- Soft cross-entropy, with the RLCD term off (`--rl-weight 0`).
- Mixed precision; batch 8 × gradient accumulation 4.
- Encoder learning rate 2.5e-5, head learning rate 1e-4, 2 epochs.
- Best epoch by development NLL; one temperature fitted on development data.
- Training items come in both reader formats, with randomized option order.
- Each model is exported with a manifest of hashes.

## 4. Training data

### 4.1 Template calls
A grammar writes 6,000 training calls (`data/synth/train.jsonl`; 31,949 training items, one per finding question), with phrase lists split so that held-out phrasings
appear only in the test split. Labels are known by construction.

### 4.2 LLM-written calls (`src/triage/gen_pool.py`)

**Specification by code.** For each call, code samples:
- **Variety:** 20 slots cycled over 10 varieties. Standard Bangladeshi Bangla, code-mixed, Banglish and
  Kolkata, then the Chittagonian, Sylheti, Noakhali, Barishal, Mymensingh and Rajshahi dialects.
- **Pattern:** plain, negation, correction, sibling distractor, numbers or hedge.
- **Findings and states:** the least-used (finding, state) cells first.
- **Caller and patient:** relation, child's age and sex.
- **Shape:** number of turns, messiness (fillers, false starts) and quantities.

**Writing.** gpt-4.1-mini (Azure, version 2025-04-14) writes the call under a strict JSON schema: turns, plus
evidence links of the form (finding, turn, state).

**Checks**, in order; a call failing any of them is discarded:
1. Every evidence link points at a caller answer. An evidence link on the health worker's question is repaired
   to the next caller turn.
2. Every finding ends in its specified state, and a specified correction actually happens.
3. The share of the required script is high enough.
4. No finding outside the specification is mentioned, judged by the lexicon.
5. Quantities parse.

**Judge 1 (cross-family).** A judge reads the call without its specification and states all 23 findings. A call
is kept only if all 23 match. The judge was Gemini 3.5 Flash Lite (free tier, synthetic text only) until its
daily limit, then Llama 3.3 70B (Azure).

**Judge 2 (stronger).** gpt-oss-120b (Azure) re-reads the calls judge 1 kept, with the same rule.

| Stage | Calls | Source |
|---|---|---|
| Generation attempts (seed 10) | 4,913 | `data/train_bn/manifest.json` |
| Passed the generator's checks | 2,124 | same |
| Kept by judge 1 | 971 (Gemini 467 of 899; Llama 504 of 1,225) | same |
| Kept by judge 2: the final pool | **800** (727 train, 73 development) | same |

- **Judge 2's disputes** are mostly near-synonym pairs: breathing difficulty (22 disputes), unable to drink or
  breastfeed (21), vomiting everything (20), persistent vomiting (17).
- **Judge 2's value, from a 20-call check.** It caught a call labelled "measles contact: absent" that only
  discussed dengue contact. It also caught an unlisted runny nose. Judge 1 had passed both calls. Its own errors
  were misses of dialect chest-indrawing. Under the both-must-agree rule these only discard calls; they never
  admit a wrong label.
- **Cost.** Generation and both judges cost $8.04 in total (`data/train_bn/manifest.json`), out of a $30 cap
  enforced in code. The Gemini share ran on the free tier.
- **Varieties in the final pool** (800 calls): Bangladeshi colloquial 258, Banglish (Latin script) 133,
  code-mixed 88, Kolkata colloquial 80, and six regional dialects: Rajshahi 54, Sylheti 40, Mymensingh 38,
  Barishal 37, Chittagonian 36, Noakhali 36.
- **Patterns:** hedge 186, correction 180, negation 151, plain 150, numbers 99, sibling distractor 34.

### 4.3 Round 2: calls aimed at the errors on real dev-B
After choosing the round-1 model on dev-B (§6.3), we read its dev-B errors (§7) and wrote five new patterns
(`gen_pool.PATTERNS_V2`). Only the error categories crossed over; no real-call text reached the generator.
- **Host advice:** the doctor lists general warning signs, which stay *not discussed* for the patient.
- **Unanswered question:** the doctor asks about a finding and the caller never answers.
- **Other person:** an adult's own symptom (the caller, the father, a grandmother).
- **Paraphrase:** present findings described only by what the parent sees, never by name.
- **Near miss** (double share): phrases behind the most frequent invented findings, such as shivering with chills
  (not convulsions), refusing bitter medicine (not inability to drink), talk of appetite (not abdominal pain), a
  vaccine card (not measles contact) and toilet trips (not reduced urine).

For these patterns the generator's lexical check ignores the deliberately mentioned finding; both judges must
still read it as *not discussed*. Of 1,999 attempts, 911 passed the generator's checks, judge 1 kept 267 (Gemini
156, Llama 111) and judge 2 kept **199** (179 train, 20 development; near miss 87, host advice 39, paraphrase 34,
other person 22, unanswered 17), for about $1.97 (`data/train_bn/manifest_v2.json`). The judges dropped most
host-advice (159 → 39) and unanswered (130 → 17) calls; judge 1's disagreements were mostly a *not discussed*
finding read as absent or present.

### 4.4 Round 3: broadcast-style calls from both dev splits' errors
Round 2 tied with round 1 (§6.3): it was mostly *not discussed* talk, and the model traded real findings for
fewer invented ones. For round 3 we tallied the round-1 model's errors on both dev splits (262 errors of the plain
reader: 153 invented *present*, 67 missed *present*, 23 invented *absent*) and read sample calls behind the largest
groups. Only kinds of call crossed over (`gen_pool.PATTERNS_V3`), never real-call wording:
- **Adult patients** (half of round-3 specifications): many real callers ask about themselves, a spouse or a parent.
- **Monologue** (double share): one long caller turn with most findings, medicines, a test result and an older
  illness, with short doctor turns.
- **Persisting:** a present finding said with a negative verb ("it is not going away"); fever first. The round-1
  model read such fevers as absent.
- **Compound cold:** cough and runny nose named together with the everyday paired word, inside a long sentence.
- **General question:** the caller asks about prevention, tests or when to see a doctor; two findings are
  mentioned only in general terms and stay *not discussed*.
- **Blanket denial:** one "no, none of these" answers several findings the doctor asked about; nothing else is
  denied.
- **Near misses v3** (double share): chills or body aches (not convulsions), burning urine (not reduced urine), gas
  or constipation without pain (not abdominal pain), no taste or appetite (not inability to drink), a platelet
  count (not bleeding), weak but talking (not lethargic), fever in the area or a covid contact (not measles contact).
- Every round-3 call has two to four broadcast details (greeting and place, "turn down your TV", medicine brand
  names, a test result, a chronic illness). Findings are stated present 70% of the time and fever appears in 70% of
  calls, as in real call-ins.

The judge prompt for these calls names the patient as a child or an adult and excludes general talk. Of 2,600
attempts, 1,367 passed the generator's checks, judge 1 (Llama 3.3 70B; the free Gemini judge had reached its daily
limit) kept 753 and judge 2 kept **627** (554 train, 73 development; 356 with an adult patient), for about $5.79
(`data/train_bn/manifest_v3.json`).

### 4.5 Noisy transcription copies
Real calls are machine transcripts. Following work on training dialogue models to tolerate speech-recognition
errors (Wang et al., 2020), we keep the clean text and add noisy copies at mixed error rates: every generated training call gets two noisy copies at a word-error rate drawn from
5%, 10% and 20% (`experiments/noisy_copies.py`; 2,920 copies of 1,460 calls). Bangla recognisers still make many errors
on low-resource speech (Ridoy et al., 2025; Mridha et al., 2021). Our word-level errors swap letters that sound
alike (aspirated against unaspirated and voiced against voiceless consonants, dropped hasanta and visarga; the
pairs are our choice, not taken from a measured confusion table), and run words together, split, repeat or drop
them, without punctuation. Turn-level errors follow an analysis of one-channel interview transcripts in which a
commercial transcriber still made 27.3% speaker-diarization errors, mostly turns run together or put under the
wrong speaker (Wang et al., 2023): two turns merged, a wrong speaker tag, and a symptom-free fragment of another
generated call inserted as background speech. The confusion table is disjoint from the one behind the `asr-0.15` evaluation
condition (§5.2), so that condition stays an unseen noise type. Labels are unchanged; statement positions are
remapped when turns merge.

## 5. Evaluation data

### 5.1 Real call-ins
- 354 phone-in segments from 43 public TV and radio channels: Bangladesh 199, Kolkata 155. In total 4.68 h,
  median 38 s per call.
- Categories: seasonal fever 209, other fever 88, dengue 51, measles 6.
- Transcripts: Gemini transcription (331) and YouTube captions (23).
- Real calls are never training data. Only their aggregate statistics and, for rounds 2 and 3, the kinds of error
  the model made on the two dev splits informed the generator; no real-call text did, and the test split was never read.

**De-identification.** Six layers, described in full in `docs/DEIDENTIFICATION.md`:
1. drop identifying fields;
2. replace the record's own caller name and location;
3. self-introduction rules and phone numbers;
4. spread each detected name to every mention in the call;
5. a paid-LLM name-finder, whose suggestions code verifies verbatim before replacing them locally;
6. a manual check (not done; §8).

Symptom words, durations and numbers are protected from replacement. On the 354 calls, the local layers made
851 replacements (person 443, place 407, phone 1), and the name-finder added 160 (65 person, 88 place, 7 other).

An early processing step sent partially de-identified text to the same paid API. It is recorded in the
protocol's incident log, and the pipeline was re-run from the raw source.

**Turns.** Most transcripts do not mark speakers. gpt-4.1-mini placed turn boundaries and HW/CG tags on the
de-identified text. A split was accepted only if its joined turns equal the input once whitespace is removed:
344 of 354 calls passed. Speaker tags themselves were not verified (§8).

**Split by channel**, so that no show appears in two splits:

| Split | Calls | Contents |
|---|---|---|
| dev-A | 120 | DD Bangla, Kolkata |
| dev-B | 120 | Bangladesh Television plus other Bangladeshi channels; model choice |
| test | 114 | all other channels: 79 Bangladeshi, 35 Kolkata; run once |

With checked turns: dev-A 119, dev-B 115, test 110. 24 calls exceed the 768-token window: dev-A 3, dev-B 16,
test 5.

**Labels.** Three LLMs label every call: gpt-4.1-mini, Llama 3.3 70B and gpt-oss-120b, all on Azure, all reading
de-identified text only. Each finding takes the majority answer.

| Measure | Result |
|---|---|
| All three agree | 86.3% of cells |
| Two of three agree | 13.6% |
| No majority (left unscored) | 0.2%, 14 cells |
| Agreement, Llama 3.3 and gpt-oss-120b | 0.974 |
| Agreement, gpt-4.1-mini with either | about 0.87 |

Stated (non-"not discussed") labels per split: dev-A 184, dev-B 226, test 189. Real calls mention few of the 23
findings, because most are fever and dengue questions. Per-finding results are therefore reported only where
support allows.

### 5.2 Synthetic and probe sets
- **Template test split:** held-out phrasings.
- **`gen-dev`:** the 73 development calls of the LLM-written pool.
- **Probes v1 and v2:** hand-written development cases.
- **Probe v3:** 50 stated findings, held out and run once.
- **Simulated speech-recognition noise** at a 15% word rate: confusions, dropped characters and dropped words.

## 6. Experiments and results

**Readers.**
- Lexical layer alone.
- Laya zero-shot.
- Fine-tuned Laya (`laya-ft`), with and without the language layer (`-smart`).
- Jev, a hosted typed-decision model, with and without the layer. Its spend is capped at $1.
- Hosted general LLMs as references, each reading the call once with the labelling prompt and schema
  (`experiments/llm_readers.py`): Phi-4 (Azure), Claude Haiku 5.5, Qwen4 35B-A3B and DeepSeek V4.1 Flash with
  reasoning off (OpenRouter). Gemini 3.8 Flash and Qwen 3.8 27B (free tiers) hit daily limits or strict-JSON
  failures on a third of calls and are left out; a first DeepSeek configuration with reasoning on failed on a
  third of calls (output limit) and was replaced on every split.
- The three labelling LLMs are **not** run as readers on real calls, because they produced the labels.

**Metrics.**
- Macro-F1: every (call, finding) cell is pooled into one 3 × 3 confusion matrix; F1 is computed for present,
  absent and not discussed, and the three are averaged with equal weight (`evaluate.macro_f1`). Not discussed
  is about 91% of cells, so plain accuracy would hide missed and invented findings.
- Accuracy on stated findings.
- False-absent rate (not discussed but read as absent) and missed-present rate.
- Quantity accuracy; latency.
- CIs by call-level paired bootstrap with 2,000 resamples.

**Procedure.**
- Choose on dev-B only.
- Then run every reader **once** on the real test split and on probe v3.

### 6.1 Main comparison (real test split)
Presentable version with the full table and chart: `docs/paper/paper.pdf` (§6.1). Sources:
`runs/final-table-real-test.md`, `runs/final-table-real-test-vs-laya.md`, `runs/final-table-probe-v3.md`.

| Reader (clean) | Macro-F1 [95% CI] | vs Jev |
|---|---|---|
| Jev | 0.906 [0.855, 0.941] | reference |
| DeepSeek V4.1 Flash | 0.884 [0.796, 0.942] | −0.022 |
| Jev + layer | 0.842 [0.761, 0.903] | −0.064 |
| **Laya final** | **0.825 [0.750, 0.881]** | −0.080 [−0.155, −0.009] |
| Qwen4 35B-A3B | 0.794 | −0.119 |
| Phi-4 | 0.780 | −0.126 |
| Claude Haiku 5.5 | 0.734 | −0.172 |
| Laya final + layer | 0.730 | −0.176 |
| Lexical | 0.713 | −0.193 |
| Laya zero-shot | 0.205 | −0.701 |

asr-0.15: Jev 0.844, Jev + layer 0.840, Laya final 0.794 (−0.050 [−0.129, +0.029]), Laya + layer 0.773, lexical
0.742. Test confusion (3 seeds averaged): Laya finds 150 of 169 present (Jev 151), 14 of 20 absent (Jev 19), and
invents 43 present in 2,334 not-discussed cells (Jev 10). Probe v3: Laya 0.943 / 0.946 with layer, Jev 0.901 /
0.974, lexical 0.952.

### 6.2 How many generated calls? (E21, issue #3)
Nested sizes of 0, 250, 500 and all 727 generated calls on top of all template calls, 3 seeds each.
![Learning curve](figures/curve.png)

*Figure: macro-F1 against the number of generated training calls; mean over 3 seeds with min–max bars. Left:
gen-dev (73 LLM-written calls). Right: real dev-B (115 broadcast calls), Jev dotted. Source:
`experiments/curve_figure.py` over the issue #3 benches and the `laya-select` Kaggle run.*

| Generated calls | 0 | 250 | 500 | 727 |
|---|---|---|---|---|
| gen-dev, `laya-ft` | 0.634 | 0.859 | 0.893 | 0.899 |
| gen-dev, `laya-ft-smart` | 0.805 | 0.803 | 0.806 | 0.803 |
| real dev-B, `laya-ft` | 0.579 | 0.694 | 0.697 | 0.714 |
| real dev-B, `laya-ft-smart` | 0.777 | 0.781 | 0.774 | 0.786 |

- **Without the language layer, generated calls are what make the model usable.** On real dev-B they raise
  macro-F1 from 0.579 to 0.714; most of the gain comes from the first 250 calls.
- **With the layer, size barely matters** (0.774–0.786). The layer's gate already removes most invented findings,
  which is what the generated calls mainly fix.
- **Stopping rule met.** Doubling from 250 to 500 calls gains under one point on dev-B for both readers (+0.003
  and −0.007), so we did not generate more.
- **Averaging the 3 seeds' probabilities helps the plain reader.** At 727 calls it gives 0.757 against a per-seed
  mean of 0.714; with the layer, 0.787 against 0.786.

### 6.3 Training recipe (E23, issue #4)
Eight recipes on seed 0, varying one setting each from the base (2 epochs, all 727 generated calls): encoder
learning rate 1.5e-5 or 4e-5 (`lrenc15`, `lrenc40`), head learning rate 2e-4 (`lrhead2e4`), 3 epochs (`ep3`),
smart-format share 0.3 or 0.8 (`smart03`, `smart08`) and 12,000 template calls (`tpl12k`). The top two on gen-dev
(`ep3`, `smart03`) and the base got seeds 1 and 2; a third phase combined the two winners (`ep3smart03`).
Synthetic sets only (source: `experiments/synthetic_tables.py` over the issue #4 Kaggle results):

| Recipe | Seeds | gen-dev clean | gen-dev asr-0.15 | template test | probe, acc. stated |
|---|---|---|---|---|---|
| ep3smart03 | 3 | 0.922 [0.915–0.931] | 0.887 [0.886–0.888] | 0.914 [0.909–0.919] | 0.874 [0.822–0.911] |
| ep3 | 3 | 0.918 [0.907–0.925] | 0.868 [0.831–0.888] | 0.903 [0.896–0.911] | 0.852 [0.822–0.867] |
| tpl12k | 1 | 0.909 | 0.868 | 0.905 | 0.889 |
| lrenc40 | 1 | 0.908 | 0.862 | 0.905 | 0.867 |
| smart03 | 3 | 0.905 [0.890–0.913] | 0.869 [0.865–0.874] | 0.907 [0.902–0.910] | 0.911 [0.889–0.933] |
| base | 3 | 0.899 [0.898–0.900] | 0.854 [0.844–0.868] | 0.896 [0.891–0.899] | 0.874 [0.844–0.911] |
| lrhead2e4 | 1 | 0.887 | 0.857 | 0.910 | 0.867 |
| smart08 | 1 | 0.881 | 0.833 | 0.895 | 0.844 |
| lrenc15 | 1 | 0.870 | 0.784 | 0.886 | 0.933 |

`laya-ft` macro-F1 (probe: accuracy on stated findings), mean [min–max] over seeds. The spread between recipes
(0.870–0.922) is small next to the effect of the generated calls themselves (§6.2), and the probe column, with 45
stated findings, does not separate them.

**On real dev-B the recipes do not separate either** (`experiments/select_model.py`, `runs/select-real-dev-b.md`;
3-seed recipes with probabilities averaged, the others seed 0):
- with the layer, every recipe lies between 0.777 and 0.787;
- without it, between 0.694 and 0.757, led by the base recipe on all 727 calls (`curve-nall`, 0.757), then
  `ep3smart03` (0.741).

The gen-dev winner, `ep3smart03`, is not the best on real calls (0.780 with the layer). Rankings on LLM-written
calls did not transfer to broadcast calls. **Round-1 choice.** We kept the base recipe trained on all 727
generated calls (`curve-nall`, 3 seeds averaged): it is the best 3-seed arm on dev-B both with the layer (0.787) and
without it (0.757). It stayed the final model until round 3 (below).

**Round 2 did not beat it** (§4.3; base recipe plus the 179 round-2 training calls, 3 seeds, Kaggle `laya-round2`;
`experiments/select_model.py`). With the layer it ties: dev-B 0.788 against 0.787 (paired difference +0.001
[−0.001, +0.004]), dev-A 0.676 against 0.677. Without the layer it moves in both directions: dev-B 0.741 against 0.757,
dev-A 0.644 against 0.626. The targeted patterns did what they were written for: on dev-B the plain reader invents
66 findings instead of 93, and convulsions drop from 25 to 9. But it also finds 19 fewer real present findings
(138 against 157 of 195), and invented abdominal pain rises from 20 to 26. On synthetic sets round 2 is level
(gen-dev 0.901 against 0.899; probe with the layer 0.957 against 0.969). By the rule fixed before the test run (best
3-seed arm on dev-B with and without the layer), `curve-nall` stays the final model and round 2 is not run on test.

**Round 3 did** (§4.4–4.5; base recipe plus all generated training calls of rounds 1–3, 3 seeds, Kaggle `laya-r3`).
Without the layer it reaches 0.798 on dev-B against curve-nall's best arm (0.787): +0.011, above the 0.005 margin
of the rule, so **r3 is the final model**. With the layer it scores 0.781. On dev-A it also leads: 0.696 without
the layer and 0.684 with it, against 0.677. The plain reader invents 50 findings on dev-B instead of 93 (3 seeds
averaged) and still finds 156 of 195 present. Invented convulsions fall from 25 to 3, measles contact from 8 to 2
and unable to drink from 7 to 4; abdominal pain is unchanged (18 against 20). Synthetic sets: gen-dev 0.922
(plain), probe with the layer 0.977. These dev gains are optimistic: rounds 2 and 3 were designed from the dev
splits' error kinds (never their text), so only the test split measures them fairly.

A fourth arm adds the noisy copies of §4.5 (`laya-r3n`). Kaggle held both runs in its queue for four hours, and
`r3n`, three times larger, was still training when the paper had to be finished. On 2026-12-13, before any r3n
result existed, the PI removed it from the choice. It is reported later on dev only.

### 6.4 Language layer
On the template test split the layer currently lowers fine-tuned Laya: 0.759 with it against 0.859 without
(P5.1 run, `docs/HANDOFF.md` §2a). On real dev-B the picture reverses for the template-only model: the layer
raises macro-F1 from 0.583 to 0.793, because the model alone reads 204 never-mentioned findings as present (Jev:
10) and the layer's gate cuts these to 16. The cost is 31 of 195 real present findings lost, all with no lexicon
evidence (`experiments/error_analysis.py` on `runs/bench/p51s0--real-dev-b`). No fusion threshold recovers them
cheaply: letting the model's present through the gate at confidence 0.5 to 0.99 brings back 4 to 6 false present
for each true one. We therefore made no fusion change and decide with or without the layer per model on dev-B.


**Round-1 and final (round-3) models on real dev-B** (3 seeds averaged; `experiments/error_analysis.py` on
`runs/bench/final-avg--real-dev-b` and `runs/bench/r3-avg--real-dev-b`):

| | macro-F1 | acc. stated | true present (of 195) | true absent (of 31) | invented present (of 2,415 not discussed) |
|---|---|---|---|---|---|
| round 1 `laya-ft` | 0.757 | 0.796 | 157 | 23 | 93 |
| round 1 `laya-ft-smart` | 0.787 | 0.659 | 132 | 17 | 16 |
| **final `laya-ft`** | **0.798** | 0.788 | 156 | 22 | 50 |
| final `laya-ft-smart` | 0.781 | 0.659 | 133 | 16 | 18 |
| Jev | 0.852 | 0.823 | 160 | 26 | 10 |

The paragraph below describes the round-1 model; round 3 then targeted the findings it names.

The generated calls fixed most of the template model's weakness: on stated findings the plain reader is now close
to Jev (46 against 40 wrong of 226), and invented findings fell from 204 to 93. What remains is concentrated in a
few findings: convulsions (25), abdominal pain (20), measles contact (8), unable to drink (7). The layer still
trades recall for precision; the paired difference between the two arms is +0.030 [−0.036, +0.089] in the
layer's favour, not significant.

**A present threshold does not help.** Requiring p(present) ≥ t for t from 0.5 to 0.99 lowered macro-F1 on both
dev splits (dev-B 0.757 → 0.744–0.753 for t ≤ 0.95), because the invented findings are confident. This was
decided on dev data before the test run, and no threshold is used.

**Hosted general LLMs on the dev splits** (macro-F1 / accuracy on stated findings; `runs/bench/llm-*--real-dev-{a,b}`):

| Reader | dev-B | dev-A |
|---|---|---|
| Qwen4 35B-A3B | 0.893 / 0.777 | 0.912 / 0.836 |
| DeepSeek V4.1 Flash, reasoning off | 0.880 / 0.788 | 0.915 / 0.853 |
| Jev | 0.852 / 0.823 | 0.834 / 0.897 |
| Phi-4 | 0.823 / 0.774 | 0.745 / 0.815 |
| Claude Haiku 5.5 | 0.740 / 0.765 | 0.766 / 0.799 |
| Laya round 1, with layer | 0.787 / 0.659 | 0.677 / 0.832 |
| Laya final (round 3), without layer | 0.798 / 0.788 | 0.696 / 0.832 |

Two small open-weight models lead on macro-F1. Their lead comes from the *not discussed* cells (about 2,400 per
split): on dev-B Qwen4 reads 5 of them as present and 2 as absent, DeepSeek 7 and 3, Jev 10 and 15. On stated
findings Jev is more accurate. Claude Haiku's low score is mostly false absents (60 on dev-B) and Phi-4's is
invented findings (46). The general LLMs read the call with the same prompt and schema
the labellers used, which may favour them over the typed readers (§8).

### 6.5 Robustness
- **Kolkata calls (real dev-A, 119 calls, one channel) are harder for Laya.** Round-1 model with the layer 0.677,
  without 0.626 (final round-3 model: 0.684 and 0.696); Jev 0.834, lexical 0.650. Jev's lead is +0.156 [+0.007, +0.287], larger than on dev-B (+0.065).
  Accuracy on stated findings is closer (0.832 against 0.897). Generated calls helped the plain reader here too
  (0.566 with none, 0.626 with all 727; 3 seeds averaged), and the layer was flat (0.669–0.677).
  Test split (`runs/by-variant-real-test.md`): Laya final 0.810 on 76 Bangladeshi calls and 0.841 on 34 Kolkata
  calls; Jev 0.916 and 0.888; lexical 0.664 and 0.773. With asr-0.15: Laya 0.750 / 0.855, Jev 0.829 / 0.870.
- **By variety on gen-dev** (final recipe's seeds averaged, `experiments/by_variant.py`): 1 to 19 calls per
  variety, too few to rank dialects; plain-reader macro-F1 ranges from 0.880 (Barishal, 4 calls) to 0.958
  (Mymensingh, 5), with Banglish 0.893 (12) and Bangladeshi colloquial 0.936 (19), apart from a single
  Chittagonian call (0.556).
- A paired dialect-consistency test (Probe A) was planned but not built for this paper; future work.

### 6.6 Speed and cost
Kaggle T4, median per real test call and seed (final model): laya-ft 319–337 ms, laya-ft-smart 75–87 ms; three
seeds averaged triple the plain reader's time. CPU timing was not measured (Kaggle's two GPU sessions were in use). Jev on the 110 real test calls cost $0.0173 ($0.16 per 1,000 calls) and $0.0061 with the
language layer, which skips findings nobody asked about ($0.055 per 1,000; `runs/bench/baselines--real-test`).
Laya runs locally at no per-call cost.

### 6.7 English benchmark: Jev vs rules, supervised ML and LLMs (added 14 Dec 2026, PI decision)

Data: Davis et al. (2026), JAMIA Open 9(4) ooag134, github.com/lindvalllab/symptom-extraction-demo at commit
`da56adf`; 3,085 excerpts from 264 simulated interviews (task 1: any symptom mentioned), 2,087 with symptoms x 17
labels (task 2). LLM rows = the benchmark's released answers, re-scored by `experiments/lindvall/score.py` (reproduces
the paper's task-1 scores). Ours: medspaCy rules with and without ConText, TF-IDF + LR, Bio_ClinicalBERT (3 epochs,
lr 2e-5, max 256 tokens), 5-fold GroupKFold by interview (Kaggle kernel `lindvall-baselines`,
`experiments/lindvall/kaggle_baselines.py`). Jev (`typesafe/jev-1.13`, OpenRouter) via `experiments/lindvall/bench.py jev`;
post-hoc "mentioned" wording via `bench.py jev-mention`. CIs: 1,000 interview-bootstrap resamples.

All numbers: `runs/lindvall/results.md` (accuracy, latency, paired differences, per-label F1) and
`runs/lindvall/denials.md` (`experiments/lindvall/denials.py`, heuristic share of gold-positive excerpts that are
denials: constipation 77%, diarrhoea 66%, nausea 63%, vomiting 64%).

- Task 1 F1: Jev 0.940 [0.932, 0.946]; ClinicalBERT 0.981 (+0.041 [0.034, 0.049] vs Jev); rules 0.954 (+0.014);
  rules + ConText 0.931; TF-IDF 0.918; best LLM GPT-4.1 0.881 (Jev +0.059 [0.050, 0.068]).
- Task 2, 16 named symptoms: Jev "present" 0.653, LLMs 0.563-0.669, ClinicalBERT 0.639, rules 0.940; Jev "mentioned"
  (post hoc) 0.969 [0.964, 0.973], +0.029 [0.024, 0.034] vs rules; micro-F1 over 17 labels 0.953.
- Latency, median per excerpt, 100 excerpts, one at a time: Jev 324 / 311 ms and Azure Llama 3.3 70B 1,247 / 2,395 ms
  (laptop, network included); rules 30 ms, TF-IDF 1-3 ms (Kaggle CPU); ClinicalBERT 13 ms (T4), 184-197 ms (CPU).
- Caveats: rule lists ours; supervised baselines trained on the benchmark's labels; "mentioned" wording chosen after
  seeing results, LLMs not re-asked; Laya not run on this benchmark.

## 7. Error analysis
We sampled 30 dev-B errors of the round-1 model with the layer (`random.seed(0)`): 22 of its 77 stated-finding
errors and 8 of its 16 invented findings. Each was tagged with one cause after reading the whole de-identified
call. The tagger was an LLM assistant (Claude), a single annotator with no second check, so the counts are
indicative only (`runs/error_tags_dev_b.md`).

| Cause | Errors |
|---|---|
| Speaker or context: general advice from the host, another person's symptom, a question left unanswered | 10 |
| Synonym or paraphrase in standard Bangla (e.g. "can't lie down and sleep" for breathing difficulty) | 7 |
| Gold label looks wrong on reading | 6 |
| Lexical false match (a homograph; "can't take" said of medicine; weakness read as lethargy) | 3 |
| Negation | 2 |
| Correction | 1 |
| Dialect word (uncertain) | 1 |
| English or Banglish, hedge, truncation | 0 |

- **Context is the main failure, not dialect.** Several misses come from long calls where the host lists warning
  signs in general. The labellers marked these signs present, and the reader, rightly or not, did not.
- **Indirect descriptions are missed when the lexicon has no cue.** Only 4 of the 22 stated-finding errors had
  lexicon evidence, so these misses come from the layer's gate.
- **Label noise is material.** At least 6 of 30 errors have questionable gold labels. Three of the 8 "invented"
  findings are in fact mentioned but labelled not discussed (a father's fever, a sister's convulsions, repeated
  vomiting); whether they count for the patient is debatable. Label noise affects every reader, Jev included,
  and limits how finely differences on real calls can be measured.
- The zero counts for truncation and English are weak evidence of absence at n = 30.

## 8. Limitations and ethics

- **No human labels.** Test labels are a three-LLM majority. One labeller, gpt-4.1-mini, also wrote the training
  calls, which could favour the fine-tuned reader. Mitigations:
  - the other two labellers agree with each other far more (0.974) than with it (about 0.87), so it is usually
    the one outvoted;
  - no labeller is evaluated as a reader.

  Human labels remain future work. A stronger single labeller (a Claude Opus-class model reading the
  transcripts with a written guideline, `experiments/prompts/opus_labeller.md`) was prepared but not run.
- **Dev scores are optimistic for the later rounds.** Rounds 2 and 3 were designed from the kinds of error the
  model made on both dev splits, and the final model was chosen on dev-B. Only the test split, read once after the
  choice, measures the final model fairly.
- **No clinician** wrote or checked the findings, cues or labels. The task is reading what was said, not
  diagnosis. No decision-level outcome is claimed.
- **Dialect calls in training are LLM-styled, not native.**
- **The transcripts are machine transcripts** of broadcast audio. Speaker tags come from a model and are
  unverified.
- **Broadcast calls are public but personal.** We de-identified them under a written protocol, sent only
  de-identified text to a paid API, whose terms say prompts and completions "are not used to train, retrain, or
  improve the base models" (Microsoft, 2026), and to a private Kaggle dataset for GPU benches, kept audio local and never stored the removed strings. The hosted reference readers of §6.4 received the same de-identified text through OpenRouter. One early step sent
  partially de-identified text to the same paid API, as logged in the protocol. Residual risk is described in
  `docs/DEIDENTIFICATION.md` §7.
- **Simulated ASR noise** overlaps the lexicon's spelling folds by design. Real-speech results with the local
  recogniser (Bhatiyali) were not run for this paper; future work.
- The system is research decision support, not a medical device.

## 9. Reproducibility

- Every model call is cached with its request and logged, including its cost.
- Every run writes a manifest: versions, seeds, data hashes and weight hashes.
- The local de-identification step is deterministic, checked by hash.
- The training pool, its manifest and all code are in the repository. Real-call data is not released. Benches on
  real calls ran on Kaggle GPUs from a private dataset holding only the de-identified turns and labels
  (`experiments/kaggle_push.sh`, job files with `"real"` set).
- Kaggle job files reproduce every training run (`experiments/kaggle_jobs/`).

## References

- Bhattacharjee, A., Hasan, T., Ahmad, W., Mubasshir, K. S., Islam, M. S., Iqbal, A., Rahman, M. S. and Shahriyar, R. (2022). BanglaBERT: Language Model Pretraining and Benchmarks for Low-Resource Language Understanding Evaluation in Bangla. Findings of NAACL 2022, pp. 1318–1327. https://aclanthology.org/2022.findings-naacl.98/
- Chapman, W. W., Bridewell, W., Hanbury, P., Cooper, G. F. and Buchanan, B. G. (2001). A simple algorithm for identifying negated findings and diseases in discharge summaries. Journal of Biomedical Informatics 34(5), 301–310. DOI: 10.1006/jbin.2001.1029.
- Convai Innovations (2026). Laya, model card, Hugging Face. https://huggingface.co/convaiinnovations/laya (accessed 2026-12-12).
- Dernoncourt, F., Lee, J. Y., Uzuner, Ö. and Szolovits, P. (2016). De-identification of Patient Notes with Recurrent Neural Networks. arXiv:1606.03475. https://arxiv.org/abs/1606.03475
- Mahjabin, N., Ruhan, A. S., Chowdhury, M. H., Fahim, M. and Hossain, M. A. (2025). Human–LLM Benchmarks for Bangla Dialect Translation: Sylheti and Chittagonian on the BanglaCHQ-Summ Corpus. Proceedings of the Second Workshop on Bangla Language Processing (BLP-2025), pp. 223–236. https://aclanthology.org/2025.banglalp-1.18/
- Marone, M., Weller, O., Fleshman, W., Yang, E., Lawrie, D. and Van Durme, B. (2025). mmBERT: A Modern Multilingual Encoder with Annealed Language Learning. arXiv:2509.06888. https://arxiv.org/abs/2509.06888
- Microsoft (2026). Data, privacy, and security for Azure OpenAI. Microsoft Learn, updated 2026-06-05. https://learn.microsoft.com/en-us/azure/foundry/responsible-ai/openai/data-privacy (accessed 2026-12-12).
- Mridha, M. F., Ohi, A. Q., Hamid, M. A. and Monowar, M. M. (2021). Challenges and Opportunities of Speech Recognition for Bengali Language. Artificial Intelligence Review (accepted). arXiv:2109.13217. https://arxiv.org/abs/2109.13217
- Obeidat, M. S., Al Nahian, M. S. and Kavuluru, R. (2025). Do LLMs Surpass Encoders for Biomedical NER? arXiv:2504.00664. https://arxiv.org/abs/2504.00664
- Ridoy, M. S. I., Akter, S. and Rahman, M. A. (2025). Adaptability of ASR Models on Low-Resource Language: A Comparative Study of Whisper and Wav2Vec-BERT on Bangla. arXiv:2507.01931. https://arxiv.org/abs/2507.01931
- Saha, A. K., Chatterjee, G. and Hazra, S. C. (2014). Clinicohematological profiles of hospitalized patients with dengue in Kolkata in 2012 epidemic, West Bengal. Iranian Journal of Medical Sciences 39(5), 471–475. https://pmc.ncbi.nlm.nih.gov/articles/PMC4164896/
- Wang, L., Fazel-Zarandi, M., Tiwari, A., Matsoukas, S. and Polymenakos, L. (2020). Data Augmentation for Training Dialog Models Robust to Speech Recognition Errors. 2nd Workshop on NLP for ConvAI, ACL 2020. arXiv:2006.05635. https://arxiv.org/abs/2006.05635
- Wang, S., Liu, Y., Xu, Y., Zhu, C. and Zeng, M. (2021). Want To Reduce Labeling Cost? GPT-3 Can Help. Findings of EMNLP 2021. arXiv:2108.13487. https://arxiv.org/abs/2108.13487
- Wang, Z., Keyes, N., Crawford, T. and Choi, J. D. (2023). InterviewBot: Real-Time End-to-End Dialogue System to Interview Students for College Admission. Information 14, 460. arXiv:2303.15049. https://arxiv.org/abs/2303.15049
- World Health Organization (2026). Measles – Bangladesh. Disease Outbreak News, 23 April 2026 (DON598). https://www.who.int/emergencies/disease-outbreak-news/item/2026-DON598
- Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E. and Stoica, I. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS 2023 Datasets and Benchmarks Track. arXiv:2306.05685. https://arxiv.org/abs/2306.05685
