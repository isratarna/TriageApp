# Laya accuracy: measurement, label noise and power (costed plan)

Date: 14 Dec 2026. Scope: how much of Laya's measured gap is label or sampling noise, what gains are detectable, and how to make the evaluation trustworthy at near-zero cost. Counts only. No call text, quotes or case IDs appear here. All arithmetic was run in Python (scipy 1.18, numpy 2.4) unless marked "estimate" or "from memory".

## 0. Inputs and what is missing on disk

| Item | Value | Source |
|---|---|---|
| Test (110 checked calls) | 2,523 cells: present 169, absent 20, not discussed 2,334 | README |
| r3n test confusion (rows gold P/A/N, cols pred P/A/N) | [[148,3,18],[2,12,6],[25,2,2307]] | README worked example |
| r3n test macro-F1 | 0.8327 (per state 0.8605 / 0.6486 / 0.9891) | recomputed; README 0.833 |
| Dev-B (115 checked calls): gold present 195, absent 31, not discussed 2,415 | 2,641 cells | diagnosis note; paper §5.1 |
| Plain Laya seed 0, dev-B confusion | [[145,5,45],[1,20,10],[47,10,2358]], macro 0.777 | internal_error_diagnosis.md §2; recomputed |
| Dev-A | 3 gold-absent cells only | internal_error_diagnosis.md §1 |
| Paired test CI, Jev minus Laya r3n | −0.073 [−0.165, +0.008] | README |
| Paired dev-B CI, Jev minus Laya curve-nall | +0.065 [−0.010, +0.149] | issue1 log |

**Not on disk (checked with Glob and Python `os.path.exists`):**
- `doctor patient convo dataset/annotated_using_claude/annotations.jsonl`: absent. T1 is blocked until it is read.
- `doctor patient convo dataset/work/local_asr.csv` and `work/local_asr/`: absent.
- The sibling folder has a `work/` directory of logs and `.env.bak` files, plus a `venv/`. The `.env.bak*` files may hold keys. Do not open or publish them.
- Per the instruction, nothing was pulled. A read-only option that leaves the working tree alone: `git show origin/main:annotated_using_claude/annotations.jsonl > <scratch file>`, after the PI agrees. This is a PI decision, not a default.

**Inconsistency to resolve before scoring:** `issue1` says cells where all three labellers differ "are left out of scoring", but the README scores 2,523 cells and reports 86.3% full agreement. Confirm whether the all-differ cells are in the 2,523. If they are not, the README cell counts are not the scored set.

## 1. How much of the "gap" can be label error?

### 1a. Literature (verified in this session unless marked)

- **Northcutt, Athalye, Mueller 2021**, "Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks", NeurIPS Datasets and Benchmarks. Across the test sets of 10 common CV, NLP and audio datasets, about 3.3 to 3.4% of labels are wrong. Confident-learning candidates were 54% true errors on human check. Overall rankings mostly survived correction, but on noisy data a lower-capacity model can win in practice. The paper's point is that a model choice made on a noisy test can be misleading. Source: https://arxiv.org/abs/2103.14749
- **Pangakis, Wolken, Fasching 2023**, "Automated Annotation with Generative AI Requires Validation" (arXiv 2306.00176, preprint). Any LLM annotation must be validated against human labels; performance varies by task, prompt and text, so one global accuracy is not enough. Source: https://arxiv.org/pdf/2306.00176
- **Card, Henderson, Khandelwal, Jia, Mahowald, Jurafsky 2020**, "With Little Power Comes Great Responsibility", EMNLP 2020. Many NLP test sets are underpowered; the paper gives power-analysis practice. Source: https://aclanthology.org/2020.emnlp-main.745/
- **Opitz 2024**, "A Closer Look at Classification Evaluation Metrics...", TACL. Macro-F1 depends on class prevalence and is often used without a stated purpose. Source: https://aclanthology.org/2024.tacl-1.46/
- From memory, not verified in this session: Gilardi, Alizadeh, Kubli 2023 (PNAS), crowd workers vs ChatGPT on annotation; Dietterich 1998 (McNemar for one test-set comparison); Feinstein and Cicchetti 1990 (kappa paradox under high prevalence of one category); Bouthillier et al. 2021 (seed and data-split variance in ML benchmarks).

**Implication for this repo.** The gold is a majority of three LLMs, never checked by a human. Northcutt's ~3% error rate is an external prior from human-labelled benchmarks. It does not transfer to LLM-majority labels, which can be wrong in correlated ways. Pangakis says the LLM labels themselves need a validation step, and none has been done. So the label error rate here is unknown, not small by default.

### 1b. What a label-error bound says here

Let e = fraction of gold cells that are wrong. On test, 2,523 cells, the r3n errors number 56 (3 + 18 + 2 + 6 + 25 + 2 = 56, i.e. 2.2% of cells; 8 on absent gold rows, 21 on present). If gold error were 3% on the 189 non-N cells, that is about 6 cells, and most of them would be on present or absent. Each present or absent gold cell that flips moves macro-F1 by about 0.007 to 0.012 (table 2). So plausible label noise of 3 to 6 cells could move the reported macro-F1 by roughly 0.02 to 0.05. That is the same order as the effects being argued about.

Label-error decomposition is therefore a real question, not a footnote. It is answerable at near-zero cost on dev.

### 1c. Concrete measurements (all $0, no test read)

| # | Measurement | Split | Decision it informs | Test read? |
|---|---|---|---|---|
| M1 | Audit the 3 cells missed by both Laya and Jev, plus the 1 cell flagged uncertain in the error-tag file, by hand (counts only in the note) | dev-B | Whether gold is wrong on the cells that matter most | No |
| M2 | Cells where all 3 labellers agree (the unanimous subset) vs the full set: re-score cached dev readers on both | dev-A, dev-B | Sensitivity of rankings to the answer key | No |
| M3 | Opus-vs-3-LLM agreement per state (Cohen kappa, plus Gwet AC1 because N is 92% of cells) | dev-A, dev-B (and test after key is declared) | Whether the two label sources agree enough to be interchangeable | No on dev |
| M4 | Cells where every reader disagrees with gold | dev-A, dev-B first | Candidate label errors | No on dev |
| M5 | Re-score cached outputs against the Opus key on test | test | Key sensitivity on the test read already done | Not a new read, but it is a look at test results. Declare the key and both keys in one table before running. |

Rule for M5: report both keys side by side, pre-declared, regardless of which one favours Laya. Do not pick the key after seeing the outcome.

## 2. Power and minimum detectable effects (computed)

### 2a. Cell arithmetic: effect of one corrected cell on macro-F1

Macro = mean of F1 over 3 states. For one cell fixed from wrong to right:

| Cell moved (test, r3n) | Δ macro-F1 |
|---|---|
| absent gold, predicted N → A | +0.0119 |
| absent gold, predicted P → A | +0.0127 |
| present gold, predicted A or N → P | +0.0071 (A) / +0.0012 (N) |
| not-discussed gold, predicted P → N | +0.0009 |

Dev-B, plain Laya seed 0: one absent cell fixed moves absent F1 from 0.606 to 0.627, so macro +0.007.

Formula: F1_s = 2TP / (2TP + FP + FN). A fix that turns one FN into a TP changes F1 by (2TP+2)/(2TP+2+FP+FN−1) − 2TP/(2TP+FP+FN); the table values are this evaluated exactly, not a linearisation.

**Translation:**
- +0.02 macro on test ≈ 2 net absent cells. +0.05 ≈ 4 to 5 net absent cells.
- On dev-B ≈ 3 net absent cells for +0.02, ≈ 7 for +0.05.
- Two seeds of the same recipe differ by about 2 absent cells on dev-B (recall 20/31 vs 18/31), i.e. about 0.015 macro. A +0.02 change is at the level of seed noise on dev-B.

### 2b. Exact McNemar on discordant pairs (two-sided 0.05)

Power for n discordant cells when a share pi of discordance favours the better reader:

| n discordant | pi = 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|
| 6 | 0.05 | 0.12 | 0.26 | 0.53 |
| 10 | 0.05 | 0.15 | 0.38 | 0.74 |
| 15 | 0.09 | 0.30 | 0.65 | 0.94 |
| 20 | 0.13 | 0.42 | 0.80 | 0.99 |
| 30 | 0.18 | 0.59 | 0.94 | 1.00 |

Smallest n for 80% power: pi 0.9 → 12; pi 0.8 → 20; pi 0.75 → 30; pi 0.7 → 49.

Applied to absent: dev-B has only 31 gold-absent cells. Jev vs Laya on those cells is 8 vs 2 discordant (pi = 0.8, n = 10), power 0.38, p ≈ 0.11 (matches the diagnosis note). Even perfect 4:1 discordance needs 20 discordant absent cells, which is most of the 31. **Paired McNemar cannot resolve absent differences on dev-B unless the change is huge.**

Wilson 95% for absent recall: 12/20 on test [0.39, 0.78]; 20/31 on dev-B [0.47, 0.79]; Jev 26/31 on dev-B [0.67, 0.93].

### 2c. Paired cluster-bootstrap power by simulation (estimate)

Simulated 110 test calls with the exact r3n cell counts. Random call assignment, so clustering is ignored. That makes these **optimistic** lower bounds on MDE. Call-level bootstrap, B = 500, 300 sims.

| Scenario (B = A plus changes) | Power |
|---|---|
| Fix 2 cells (any wrong cell) | 0.00 |
| Fix 4 cells (any wrong cell) | 0.89 |
| Fix 4 absent-gold errors only | 0.91 |
| Fix 10 absent-gold errors, break 3 correct cells | 1.00 |
| Fix 15 random, break 5 random | 0.20 |
| Fix 20 absent-only, break 6 | 0.70 |

Reading: a handful of net corrections on absent cells is detectable on test if the changes are truly paired and few. But a change that also breaks correct cells on present or absent is much harder to see, because the breaks cancel the fixes. Power depends on which cells move, not just how many.

### 2d. Realistic MDE for comparing two different readers (uses existing CIs)

The Jev-vs-Laya paired CI on test has half-width about 0.088, so the paired SE is about 0.045. Dev-B plain vs Jev: half-width about 0.08, SE about 0.04.

MDE at 80% power, two-sided 5%: about 2.8 × SE ≈ **0.12 macro-F1** on test, and about 0.11 on dev-B.

So with a cross-architecture comparison on test or dev-B, **+0.02 and +0.05 are not detectable.** Only the paired, few-discordant-cell situation of §2c can detect them.

### 2e. Sample sizes

**Seeds (estimate).** Per-seed macro SD ≈ 0.011 (from the 2-cell seed spread; estimated from 2 seeds, so highly uncertain). Seeds fix training noise only. The call-sampling SE does not shrink with seeds.

Seeds per arm for a paired comparison of seed-averaged models, 80% power, 5% two-sided: n = 2·(2.8)²·σ²/Δ².
- Δ = 0.02: n ≈ 5 seeds per arm.
- Δ = 0.05: n ≈ 1 to 2 seeds per arm.

**Calls (estimate).** Paired SE scales with 1/√n. At the current discordance (SE 0.045 on 110 calls):
- Δ = 0.02 needs SE ≤ 0.0071 → n ≈ 110 × (0.045/0.0071)² ≈ 4,400 calls.
- Δ = 0.05 needs SE ≤ 0.018 → n ≈ 690 calls.

A change to the same architecture with few discordant cells would have a much smaller SE, so these are upper bounds.

**Conclusion for §2:** the planned "+0.02" and "+0.05" claims cannot be made on this test or on dev-B with the current cells. Dev-B can screen for changes that move the continuous score. Only a fresh held-out set of about 700 calls could confirm +0.05 on call-level noise, and about 4,400 calls for +0.02.

## 3. Metric and reporting choices (honest options)

| Option | What it fixes | Cost | Pros | Cons |
|---|---|---|---|---|
| Keep macro-F1 (pre-declared headline) | Matches README and paper | $0 | Comparable across papers; already reported | Volatile with 20 absent cells (one cell = 0.012); Opitz 2024: prevalence-dependent |
| Per-state F1 with call-cluster bootstrap CIs | Shows absent is the volatile part | $0 | Already in `final_table.py`; no new metric | Still 20 cells |
| Report absent and present counts (TP/FP/FN) beside F1 | Lets readers see the ±1-cell effect | $0 | Most honest; trivial | Less headline-friendly |
| Cohen kappa and Gwet AC1 vs gold | Chance-corrected agreement; AC1 avoids the kappa prevalence paradox with 92% N | $0 | Standard in annotation studies | Two numbers to explain; not comparable to F1 |
| Micro-F1 / accuracy | Simple | $0 | Easy | Dominated by N (accuracy of all-N = 0.925); do not use as headline |
| Dev-B continuous score (mean p(A) on gold-absent cells, or AUPRC on absent) | Selection signal that is not discrete | $0 | Not limited to 31 discrete cells | Not a classification metric; must be declared as selection signal |

**Recommendation.** Headline stays macro-F1 with call-cluster CIs, as already published. Add the count table (TP/FP/FN per state) and the paired per-state CIs. Add AC1 for label agreement. Use the continuous dev-B score for selection, pre-declared. Do not change the headline because of test results; any new metric is labelled post-hoc.

## 4. Cheap ways to enlarge the dev signal

| Action | Cost | Time | Test read? | Needs PI approval? |
|---|---|---|---|---|
| Use dev-A + dev-B together with cross-validation over calls (not seeds) for selection | $0 | ~1 h analyst (script on cached rows) | No | No |
| 2 more r3n seeds on dev (Kaggle) | $0 cash; ~2 × 1–3 GPU-h (estimate from issue notes) | ~3–6 h wall clock | No | Yes (Kaggle hours) |
| Extra dev-only label source: 4th cross-family LLM (Azure llama33 / gptoss120) on dev calls only | see §5 | ~1 h to run | No | Yes (Azure spend) |
| ~650 rejected-but-fever calls as extra dev | Labels ~$0.2 to $1 per 100 calls (§5) + Laya inference (local, $0) | ~1 day incl. de-identification | No | **Yes, decision.** Not assumed. Needs de-identification check, and the PI must agree they are not used as test. |
| Label audit M1 on 4 cells | $0 | ~half day | No | No |

## 5. Cost of an extra label source (dev only), $ per 100 calls

**Assumptions (estimates, not measured):**
- Input about 2,500 tokens per call (prompt about 800 + transcript; real calls are mostly over 2,000 characters). Output about 400 tokens (23 compact labels, no quotes).
- If labels include Bangla quotes, output rises by roughly 3 to 5 times (~1,000 to 2,000 tokens): roughly 2 to 4 times the cost below.
- Prices per 1M tokens (input / output) are from `docs/PLAN_V2.md` where stated, else assumed and to be checked at deploy time.

| Source | Price in/out per 1M | Cost per 100 calls (est.) | Notes |
|---|---|---|---|
| GPT-6 Luna | $0.10 / $0.50 | ~$0.05 | PLAN_V2 figure; third-party tracker |
| DeepSeek V4.1 Flash | $0.30 / $1.20 | ~$0.12 | PLAN_V2; cross-family |
| Llama 3.3 70B or gpt-oss-120b on Azure | **not in repo; assumed $0.70 / $1.50** | ~$0.24 | Verify on the Azure price page |
| GPT-4.1 (reference) | $2 / $8 | ~$0.82 | PLAN_V2 |
| GPT-6.1 Sol | $2 / $10 | ~$0.90 | PLAN_V2 |
| Gemini paid (any model) | not allowed for real calls (PI decision 2026-12-11; no paid key) | — | Dev-only needs a PI exception |
| Opus 5.5 labels, all 354 calls | **unknown** (not in repo) | — | PI to confirm amount spent |

Dev-only cost: the dev set is 235 calls (115 + 120 with checked turns, roughly). One source at $0.12 per 100 is about $0.30 for dev. The entire 4th-source plan is under $1 at the cheapest tier and under $3 at the most expensive. Within the Azure credit, which PLAN_V2 says has about $11 left without Claude, and the PI's $30 cap in code.

The Claude Haiku figure in the diagnosis note ($0.85 per 1,000 calls at 1k in / 1.5k out, standard) is also cheap, but the Claude family is the same family as the Opus labels and the Claude reader, so it adds less independence.

## 6. Which actions need a logged test read

| Action | Reads test? | Log in `docs/issues/`? | Notes |
|---|---|---|---|
| Re-score cached outputs against Opus or any key | No new read (cached rows) | Yes, declare key before running | Looking at test results to choose a key is goalpost-moving. Declare first, report both keys. |
| Power and MDE tables | No | No | Done here |
| Dev audit M1–M4, seeds, CV on dev | No | Optional | — |
| Extra label source on dev only | No | Optional | — |
| Re-run any reader on test (including Jev, extra seeds, new prompts) | **Yes** | **Yes, before running** | Count as a new read |
| T2 (real offline ASR on test) | **Yes** | **Yes, PI go-ahead** | PLAN_V2 already requires this |
| T5 English-trained ablation evaluated on test | **Yes** | **Yes** | PLAN_V2 asks for a PI decision |
| T5b BERT baselines evaluated on test | **Yes** | **Yes** | Log before run; label as baseline |
| Any metric change after seeing test | — | Mark **post-hoc** | Report order of events, as the paper already does for r3n |

## 7. Recommended order (near-zero cost, one per session)

1. **Declare, before running anything:** the scoring keys (3-LLM vote with the all-differ handling confirmed; unanimous subset; Opus if pulled), the headline metric, and the dev-B selection score. Log this in `docs/issues/`. $0.
2. **Dev-only label audit and agreement (M1–M4)**, plus AC1 on dev. $0, half a day.
3. **Dev re-scoring with CIs for all cached readers under each declared key** (M2). $0.
4. **Decision for the PI:** approve or refuse the ~650 rejected-but-fever calls as extra dev, and approve 2 more r3n seeds on Kaggle. Both have cost and privacy implications; neither is assumed.
5. **Report with the count table and both CIs.** The paper should state that a +0.02 change is inside seed and call noise on the available data.

## 8. Caveats

- Every power number here is an estimate from current cell counts. Clustering by call would widen all CIs; the simulation ignores it, so it is optimistic.
- Opus labels and the ASR CSV are not on disk. Opus-based agreement numbers are not computed here.
- The gold labels are not human-verified (README). No clinician or annotator is used, per the no-clinician rule. Label error rates here are unknown; Northcutt's 3% figure is an external prior from human-labelled benchmarks, not a measurement.
- Two unverified literature items (Gilardi 2023, Dietterich 1998) are marked from memory.
