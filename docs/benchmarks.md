# Benchmarks

Every benchmark this project runs or has considered, with its tables. New benchmarks and tables go here.
`runs/` is git-ignored, so this file is the tracked copy. It holds aggregate numbers only: no call text, and test-split numbers only from reads already logged.

## Index

| Benchmark | Language | What it measures | Where the tables are |
|---|---|---|---|
| Real test split (110 calls, read once 13 Dec 2026) | Bangla | Laya vs Jev, hosted LLMs, lexical baseline on 23 findings | [README.md, "Results on the real test split"](../README.md#results-on-the-real-test-split) |
| **Final test read (17 Dec 2026)**: final mmBERT-small and all baselines | Bangla | 110 test calls, clean, garbled and real recogniser text, both keys | [below](#final-test-read-the-final-model-and-all-baselines-110-test-calls-17-dec-2026) |
| Same test split + dev-A/dev-B under the Opus 5.5 answer key (T1) | Bangla | Saved outputs re-scored, no new read | [below](#t1-the-same-saved-outputs-under-a-second-answer-key-claude-opus-55) |
| Calibration of every reader (T7) | Bangla | ECE, Brier from saved probabilities | [below](#t7-calibration-of-every-reader-saved-probabilities-gold--3-llm-vote) |
| Cost per 1,000 calls and latency (T8) | Bangla | Fees and per-call latency, local vs hosted | [below](#t8-cost-per-1000-calls-and-latency-per-call-bangla-readers) |
| Held-out findings: can Laya answer an untrained finding? (T20) | Bangla | fever, cough, runny nose never trained, dev sets | [below](#t20-does-laya-answer-a-finding-it-was-never-trained-on) |
| Data audit: training text vs real calls, split leakage | Bangla | n-gram overlap, shared videos/channels | [below](#data-audit-does-the-training-text-resemble-the-real-calls-16-dec-2026) |
| Real offline speech recognition on the test split (T2, second test read) | Bangla | Laya r3n, lexical; clean vs real ASR text, both keys | [below](#t2-real-offline-speech-recognition-on-the-test-split-second-test-read-approved-and-logged) |
| Why real speech recognition hurts, and the recogniser's error rate (T24) | Bangla | Lost word vs model miss; WER against a second machine transcript; dev sets | [below](#t24-why-the-offline-recogniser-costs-accuracy-and-its-error-rate-dev-sets) |
| Which offline recogniser keeps the symptoms (T24 recognisers) | Bangla | 4 other open recognisers, speaker separation; dev sets | [below](#t24-recognisers-which-offline-speech-recogniser-keeps-the-symptoms-dev-sets) |
| Which new training data goes into the final model (C8) | Bangla | mmBERT-small, six data arms against a control; dev sets | [below](#c8-mmbert-small-accuracy-arms-dev-sets) |
| Does English training data help the final model (T5) | Bangla | mmBERT-small with 196 English dialogues, as they are or translated; dev sets | [below](#t5-does-english-training-data-help-the-final-model-dev-sets) |
| How urgent is the call (T6) | Bangla | Findings into code rules, an LLM, a plain classifier; Opus urgency labels; dev sets | [below](#t6-how-urgent-is-the-call-three-routes-against-the-opus-urgency-labels-dev-sets) |
| int8 quantisation and smaller files: Laya r3n, mmBERT-small (T12) | Bangla | accuracy drop, same-state share, latency | [below](#t12-int8-quantisation-of-laya-r3n-seed-0-laptop-cpu) |
| Speed and memory on ordinary CPUs (T13) | Bangla | mmBERT-small in PyTorch and ONNX, 1 to 16 threads | [below](#t13-speed-on-ordinary-cpus-mmbert-small) |
| New Laya (0.6.0) and long calls (T21) | Bangla | Does r3n reproduce; long calls; confidence gate; dev sets | [below](#t21-the-new-laya-060-and-long-calls-dev-sets) |
| Probe v3 / v2, live scripts (hand-written) | Bangla | Early reader comparison, 2026-10-04 | [MODEL_COMPARISON.md](MODEL_COMPARISON.md) |
| Lindvall-lab symptom detection (Davis et al. 2026) | English | Jev vs rules, TF-IDF, ClinicalBERT, 9 published LLMs; latency; robustness to recognition errors and lay wording | [below](#lindvall-lab-symptom-detection-benchmark-english) |
| T5b plain encoders (BanglaBERT, XLM-R) | Bangla | Same training data as Laya r3n, dev sets | [below](#t5b-plain-encoders-banglabert-xlm-r-base-trained-on-exactly-laya-r3ns-data) |
| T22 plain mmBERT-small and -base (gate G2) | Bangla | Same training data as Laya r3n, 1,024 tokens, dev sets | [below](#t22-plain-mmbert-small-and-mmbert-base-trained-on-exactly-laya-r3ns-data-gate-g2) |
| T11 / final model: numbers, calibration, review cut-off | Bangla | mmBERT-small against Laya r3n, dev sets | [below](#t11--final-model-number-answers-calibration-and-review-cut-off-mmbert-small-dev-sets) |

## External benchmarks considered (December 2026)

From the research report `reports/Conversational symptom benchmark datasets.md`. Numbers are as published, not
re-run by us, except Lindvall. Most were read from web pages by research agents; check each against its PDF
before citing it in the paper.

| Dataset | Language | Labels | Published results | Used? |
|---|---|---|---|---|
| Lindvall-lab symptom detection ([JAMIA Open 9(4) ooag134](https://academic.oup.com/jamiaopen/article/9/4/ooag134/8732327)) | English | 3,085 OSCE excerpts; any symptom + 16 symptoms; labels mean "mentioned" (denials included) | 9 zero-shot LLMs; GPT-4.1 best, F1 0.88 | **Yes**, primary English benchmark |
| CliniKnote ([arXiv 2408.14568](https://arxiv.org/html/2408.14568v2)) | English | 1,200 simulated dialogues; PRESENT/ABSENT/FAMILY/UNKNOWN spans | BioBERT 0.735, PubMedBERT 0.685, BERT 0.653, Llama2-7b 0.752 (keyword F1, unit undefined) | No: download and licence unverified |
| Fareez et al. ([Scientific Data](https://www.nature.com/articles/s41597-022-01423-1)) | English | 272 OSCE transcripts, no symptom labels | none | No: it is the source of Lindvall |
| IMCS-21 ([arXiv 2204.08997](https://arxiv.org/html/2204.08997v3)) | Chinese | 4,116 real dialogues; positive/negative/not-sure | BERT-MTL F1 91.62 (symptom label inference) | No: not English, licence not stated |
| MTMedDialog ([arXiv 2505.19630](https://arxiv.org/html/2505.19630)) | English | Translated dialogues, no status labels | none for status | No |
| Liu et al. 2019 nurse–patient calls ([N19-2004](https://aclanthology.org/N19-2004/)) | English | Real calls | >80% F1 | No: not released |
| US Triage Bench, AcuityBench, CARE-Bench, ALLMTS, EMSDialog | English | Urgency / disposition | various | No: different task |
| i2b2 2010 assertion ([arXiv 2503.17425](https://arxiv.org/html/2503.17425)) | English | Clinical notes; present/absent/... | BFSC weighted F1 0.957, AssertionDL 0.907, GPT-4o 0.901, NegEx absent F1 0.897 | No: notes, not conversations; data use agreement |

## Final test read: the final model and all baselines (110 test calls, 17 Dec 2026)

The last read of the test split, logged and approved before any run (`docs/issues/issue5_final_test_read.md`, gate G5). Run once on B's laptop
CPU. The split had been read before (13 and 15 Dec, with other models); the final model was chosen on dev calls only, before this read. **Two stages:** clean, garbled and `local-asr` text on 17 Dec; the text of the test audio from Indic-Transcribe and the current recogniser on 18 Dec ([stage 2](#stage-2-the-test-audio-through-indic-transcribe-and-the-current-recogniser-18-dec-2026)).

Rows: `runs/bench/final-{mmbsfin,bbert,xlmr}-s{0,1,2}--real-test`; baselines from the saved rows of the earlier reads. Command: `python -m triage bench --set
real-test --readers bert --checkpoint <dir> --conditions clean asr-0.15 local-asr`, then `final_table.py --set real-test --ref final`, with reader names made
distinct in copied rows (`runs/final-test/`, tables in `tables.md` and `tables4.md`). Macro-F1 [95% CI, 2,000 call resamples], seeds averaged. The answer keys are
model labels, not human ones.

### Clean transcripts

| Reader | Seeds | Vote key | Minus final model | Missed present | Opus key | Minus final model |
|---|---|---|---|---|---|---|
| Jev (hosted) | 1 | 0.906 [0.855, 0.941] | +0.048 [-0.014, +0.115] | 0.107 | 0.842 [0.751, 0.902] | +0.019 [-0.037, +0.072] |
| DeepSeek V4.1 Flash (hosted) | 1 | 0.884 [0.796, 0.942] | +0.026 [-0.044, +0.091] | 0.083 | 0.892 [0.792, 0.949] | +0.070 [+0.004, +0.138] |
| **mmBERT-small, final model** | 3 | **0.858 [0.790, 0.901]** | reference | 0.148 | **0.823 [0.721, 0.896]** | reference |
| DeepSeek V4.1 Flash, reasoning (hosted) | 1 | 0.856 [0.727, 0.948] | -0.002 [-0.134, +0.115] | 0.154 | 0.848 [0.642, 0.961] | +0.071 [-0.016, +0.169] |
| XLM-R | 3 | 0.841 [0.775, 0.893] | -0.017 [-0.049, +0.020] | 0.112 | 0.819 [0.720, 0.890] | -0.003 [-0.030, +0.025] |
| Laya r3n | 2 | 0.833 [0.747, 0.897] | -0.025 [-0.089, +0.037] | 0.124 | 0.801 [0.708, 0.869] | -0.022 [-0.085, +0.042] |
| BanglaBERT | 3 | 0.824 [0.750, 0.878] | -0.034 [-0.088, +0.021] | 0.095 | 0.821 [0.739, 0.875] | -0.002 [-0.054, +0.050] |
| Qwen4 35B-A3B (hosted) | 1 | 0.794 [0.699, 0.918] | -0.071 [-0.162, +0.055] | 0.125 | 0.805 [0.701, 0.941] | -0.025 [-0.126, +0.110] |
| Phi-4 (hosted) | 1 | 0.780 [0.707, 0.843] | -0.078 [-0.134, -0.017] | 0.154 | 0.755 [0.667, 0.827] | -0.067 [-0.141, +0.008] |
| Claude Haiku 5.5 (hosted) | 1 | 0.734 [0.670, 0.861] | -0.123 [-0.199, +0.012] | 0.130 | 0.759 [0.683, 0.907] | -0.064 [-0.159, +0.104] |
| Lexical layer only | 1 | 0.713 [0.642, 0.782] | -0.144 [-0.214, -0.078] | 0.213 | 0.702 [0.618, 0.779] | -0.121 [-0.200, -0.042] |
| Laya before fine-tuning | 1 | 0.205 [0.181, 0.227] | -0.653 [-0.706, -0.585] | 0.598 | 0.205 [0.180, 0.228] | -0.618 [-0.695, -0.515] |

DeepSeek with reasoning answered 1,652 of 2,523 cells and Qwen4 2,500; their differences are over the cells they answered.

**The two comparisons fixed in the plan (clean, vote key). Neither is shown:**
- Final model minus Laya r3n: **+0.025 [-0.037, +0.089]**.
- Final model minus Jev: **-0.048 [-0.115, +0.014]**.

### 15% of words garbled (simulated)

| Reader | Seeds | Vote key | Minus final model | Missed present | Opus key | Minus final model |
|---|---|---|---|---|---|---|
| Jev (hosted) | 1 | 0.844 [0.780, 0.893] | +0.005 [-0.060, +0.074] | 0.130 | 0.797 [0.707, 0.859] | +0.010 [-0.047, +0.070] |
| **mmBERT-small, final model** | 3 | **0.840 [0.773, 0.886]** | reference | 0.172 | **0.786 [0.701, 0.850]** | reference |
| BanglaBERT | 3 | 0.826 [0.743, 0.890] | -0.014 [-0.082, +0.048] | 0.112 | 0.800 [0.719, 0.859] | +0.014 [-0.034, +0.062] |
| Laya r3n | 2 | 0.825 [0.743, 0.887] | -0.015 [-0.077, +0.043] | 0.154 | 0.781 [0.690, 0.850] | -0.005 [-0.052, +0.044] |
| XLM-R | 3 | 0.819 [0.753, 0.873] | -0.020 [-0.055, +0.021] | 0.118 | 0.777 [0.688, 0.844] | -0.009 [-0.041, +0.024] |
| Lexical layer only | 1 | 0.742 [0.670, 0.806] | -0.098 [-0.157, -0.037] | 0.213 | 0.731 [0.648, 0.797] | -0.056 [-0.122, +0.005] |
| Laya before fine-tuning | 1 | 0.179 [0.155, 0.201] | -0.661 [-0.712, -0.591] | 0.438 | 0.179 [0.155, 0.203] | -0.607 [-0.675, -0.520] |

### Real offline recogniser (`local-asr`, saved text as in T2)

| Reader | Seeds | Vote key | Minus final model | Missed present | Opus key | Minus final model |
|---|---|---|---|---|---|---|
| **mmBERT-small, final model** | 3 | **0.757 [0.657, 0.828]** | reference | 0.290 | **0.730 [0.614, 0.806]** | reference |
| Laya r3n | 2 | 0.696 [0.625, 0.753] | -0.061 [-0.105, -0.018] | 0.296 | 0.673 [0.598, 0.730] | -0.057 [-0.095, -0.010] |
| Lexical layer only | 1 | 0.677 [0.594, 0.746] | -0.079 [-0.135, -0.026] | 0.325 | 0.693 [0.588, 0.780] | -0.037 [-0.112, +0.032] |

Jev and the hosted LLMs have no row: this text is not de-identified.

### The final model on its own

| Text | Vote key | Minus clean | Missed present | Opus key | Minus clean |
|---|---|---|---|---|---|
| clean | 0.858 [0.790, 0.901] | reference | 0.148 | 0.823 [0.721, 0.896] | reference |
| 15% garbled | 0.840 [0.773, 0.886] | -0.018 [-0.048, +0.009] | 0.172 | 0.786 [0.701, 0.850] | -0.036 [-0.088, +0.005] |
| real recogniser | 0.757 [0.657, 0.828] | **-0.101 [-0.180, -0.038]** | 0.290 | 0.730 [0.614, 0.806] | **-0.093 [-0.187, -0.012]** |

Single seeds 0, 1, 2 (vote key): clean 0.850, 0.833, 0.845; garbled 0.829, 0.849, 0.832; real recogniser 0.724, 0.716, 0.739. Seed 1 (`mmbsfin-s1`) is the one file on
the page and the phone: clean 0.833 [0.770, 0.885], missed present 0.201. The average is better than any single run.

F1 per state and calibration (`per_state_f1.py`, `calibration.py`), vote key:

| Text | Model | Present | Absent | Not discussed | ECE | Brier |
|---|---|---|---|---|---|---|
| clean | final | 0.886 | 0.696 | 0.991 | 0.011 | 0.031 |
| clean | Laya r3n | 0.860 | 0.649 | 0.989 | 0.007 | 0.040 |
| 15% garbled | final | 0.862 | 0.667 | 0.991 | 0.011 | 0.034 |
| 15% garbled | Laya r3n | 0.836 | 0.650 | 0.988 | 0.005 | 0.042 |
| real recogniser | final | 0.772 | 0.514 | 0.984 | 0.021 | 0.057 |
| real recogniser | Laya r3n | 0.751 | 0.356 | 0.982 | 0.017 | 0.067 |

Sending unsure answers to a person, with the limit fixed on dev-A (0.990) and the three seeds averaged:

| Text | Answers kept | Vote key: all answers | Vote key: kept answers | Opus key: all answers | Opus key: kept answers |
|---|---|---|---|---|---|
| clean | 93.4% | 0.858 | 0.962 | 0.823 | 0.906 |
| 15% garbled | 93.4% | 0.840 | 0.945 | 0.786 | 0.894 |
| real recogniser | 92.7% | 0.757 | 0.753 | 0.730 | 0.769 |

### Reading

- **On clean text no difference from the other fine-tuned local models or from Jev is shown.** The final model has the highest score of the local models under
  both keys, but every difference from Laya r3n, BanglaBERT and XLM-R has an interval that includes 0.
- **On real recogniser text it beats Laya r3n:** +0.061 [+0.018, +0.105] (vote) and +0.057 [+0.010, +0.095] (Opus). This was not one of the two
  comparisons fixed in the plan, so treat it as a finding to confirm.
- **Real recognition errors still cost about 0.10.** The model then misses 29% of present findings, against 15% on clean text.
- **It misses a little more than the larger encoders on clean text:** 14.8% of present findings, against 9.5% (BanglaBERT) and 11.2% (XLM-R); no interval was computed for these.
- **The cut-off works on clean text and not on recogniser text.** On clean text the 6.6% of answers it sends to a person hold 63 of the 169 present findings. On recogniser text
  the model is as sure as before while it is wrong more often, so its confidence does not catch those errors.
- **DeepSeek V4.1 Flash (hosted, without reasoning) is ahead under the Opus key** (+0.070 [+0.004, +0.138]) and not clearly under the vote key.
- With 20 absent cells (16 under Opus), one cell moves the macro-F1 by about 0.01.

### Stage 2: the test audio through Indic-Transcribe and the current recogniser (18 Dec 2026)

C transcribed the test audio once with the two recognisers of #18 (Indic-Transcribe, the winner, and the current recogniser re-run on the same
clips), without speaker labels, in a private Kaggle dataset (PR #46). The readers ran on B's laptop CPU. **108 of the 110 scored calls:**
`DHNwK8N74wE_01` and `YyJqiOCUBYg_01` have no audio in the dataset repo. That was decided before this stage ran (plan, "Deviations"), and every
paired difference below uses the same 108 calls. Checks: the laptop gives Kaggle's answers for Laya r3n seed 0 on all 2,641 dev-B cells, and
on the two calls without audio (run with their saved `local-asr` text, rows deleted before scoring) every reader gives exactly its stage-1 rows.
Rows: `runs/bench/final-{mmbsfin-s0,1,2, r3n-s0,1, lexical}-{indic,current}--real-test`; tables in `runs/final-test/stage2_*.md`.

| Text | Reader | Seeds | Vote key | Minus final model | Missed present | Opus key | Minus final model |
|---|---|---|---|---|---|---|---|
| Indic-Transcribe | **mmBERT-small, final model** | 3 | **0.759 [0.672, 0.824]** | reference | 0.215 | **0.744 [0.640, 0.827]** | reference |
| Indic-Transcribe | Laya r3n | 2 | 0.725 [0.644, 0.798] | -0.033 [-0.066, -0.000] | 0.227 | 0.702 [0.617, 0.779] | -0.042 [-0.100, +0.007] |
| Indic-Transcribe | Lexical layer only | 1 | 0.722 [0.646, 0.787] | -0.037 [-0.067, -0.007] | 0.245 | 0.714 [0.622, 0.796] | -0.030 [-0.067, +0.003] |
| current, re-run | **mmBERT-small, final model** | 3 | **0.724 [0.640, 0.792]** | reference | 0.325 | **0.716 [0.630, 0.780]** | reference |
| current, re-run | Laya r3n | 2 | 0.745 [0.654, 0.818] | +0.021 [-0.022, +0.066] | 0.276 | 0.711 [0.613, 0.793] | -0.005 [-0.068, +0.059] |
| current, re-run | Lexical layer only | 1 | 0.674 [0.599, 0.739] | -0.050 [-0.105, -0.002] | 0.337 | 0.706 [0.606, 0.792] | -0.010 [-0.073, +0.052] |

The upper bound of Laya r3n minus the final model on Indic-Transcribe text, vote key, is -0.00001.

The final model in every text (the clean, garbled and `local-asr` rows are in the table above; the paired differences here use the 108 calls):

| Text | Vote key | Minus clean | Minus current re-run | Opus key | Minus clean | Minus current re-run |
|---|---|---|---|---|---|---|
| clean (110 calls) | 0.858 [0.790, 0.901] | reference | +0.134 [+0.074, +0.202] | 0.823 [0.721, 0.896] | reference | +0.105 [+0.041, +0.176] |
| Indic-Transcribe | 0.759 [0.672, 0.824] | **-0.099 [-0.166, -0.047]** | **+0.035 [+0.004, +0.068]** | 0.744 [0.640, 0.827] | -0.077 [-0.166, -0.002] | +0.028 [-0.027, +0.074] |
| current, re-run | 0.724 [0.640, 0.792] | **-0.134 [-0.202, -0.074]** | reference | 0.716 [0.630, 0.780] | -0.105 [-0.176, -0.041] | reference |

F1 per state, calibration and the review cut-off (limit 0.990 from dev-A, three seeds averaged), vote key:

| Text | Model | Present | Absent | Not discussed | ECE | Brier | Answers kept | F1 all | F1 kept |
|---|---|---|---|---|---|---|---|---|---|
| Indic-Transcribe | final | 0.834 | 0.455 | 0.988 | 0.020 | 0.048 | 93.5% | 0.759 | 0.795 |
| Indic-Transcribe | Laya r3n | 0.800 | 0.391 | 0.985 | 0.013 | 0.056 | | | |
| current, re-run | final | 0.759 | 0.429 | 0.984 | 0.024 | 0.059 | 93.6% | 0.724 | 0.803 |
| current, re-run | Laya r3n | 0.766 | 0.485 | 0.983 | 0.016 | 0.061 | | | |

Under the Opus key the final model keeps the same share of answers; F1 kept is 0.802 (Indic-Transcribe) and 0.789 (current).

**Reading of stage 2**
- **Indic-Transcribe text is better for the final model than the current recogniser's text on the same clips:** +0.035 [+0.004, +0.068] (vote key);
  under the Opus key +0.028 [-0.027, +0.074], not shown. It mostly finds more present findings: it misses 21.5% of them, against 32.5%.
- **Real recognition still costs about 0.10 with the better recogniser** (-0.099 against clean text).
- **The final model is ahead of Laya r3n on Indic-Transcribe text** (-0.033 for r3n, interval just excluding 0 under the vote key, not under the
  Opus key), **but not on the current recogniser's re-run** (r3n +0.021 [-0.022, +0.066]). The stage-1 `local-asr` gap (+0.061) used text that
  covers more audio than the call; on the same clips the gap is smaller and not consistent. Neither comparison was fixed in advance.
- **The review cut-off helps a little on recogniser text** (0.759 to 0.795 on the kept answers), less than on clean text (0.858 to 0.962).

## T1: the same saved outputs under a second answer key (Claude Opus 5.5)

No reader was run again (saved rows re-scored, `experiments/rescore_opus.py`), so this is not a new test read. Opus labelled all 354 calls in the dataset repo (`annotated_using_claude/annotations.jsonl`). Agreement with the 3-LLM vote, Cohen's kappa (raw agreement): test 0.863 (0.981), dev-A 0.828 (0.980), dev-B 0.851 (0.978). Cell counts present/absent/not discussed, test: vote 169/20/2,334, Opus 163/16/2,344. Caveat: Opus and the Claude Haiku reader are the same model family. Macro-F1 [95% CI, 2,000 call resamples]; 'vs Jev' = reader minus Jev, paired.

### Test split (110 calls), Laya r3n (2 seeds averaged) and baselines

| Reader | Condition | n runs | Vote key F1 | vs Jev | Opus key F1 | vs Jev |
|---|---|---|---|---|---|---|
| jev | clean | 1 | 0.906 [0.855, 0.941] | reference | 0.842 [0.751, 0.902] | reference |
| laya-ft | clean | 2 | 0.833 [0.747, 0.897] | -0.073 [-0.165, +0.008] | 0.801 [0.708, 0.869] | -0.041 [-0.111, +0.035] |
| jev-smart | clean | 1 | 0.842 [0.761, 0.903] | -0.064 [-0.149, +0.014] | 0.797 [0.684, 0.878] | -0.045 [-0.138, +0.040] |
| laya-ft-smart | clean | 2 | 0.773 [0.689, 0.847] | -0.133 [-0.224, -0.045] | 0.769 [0.672, 0.855] | -0.073 [-0.170, +0.024] |
| lexical | clean | 1 | 0.713 [0.642, 0.782] | -0.193 [-0.272, -0.112] | 0.702 [0.618, 0.779] | -0.140 [-0.218, -0.057] |
| jev-smart | asr-0.15 | 1 | 0.840 [0.753, 0.908] | -0.005 [-0.093, +0.074] | 0.814 [0.703, 0.894] | +0.017 [-0.067, +0.094] |
| jev | asr-0.15 | 1 | 0.844 [0.780, 0.893] | reference | 0.797 [0.707, 0.859] | reference |
| laya-ft-smart | asr-0.15 | 2 | 0.786 [0.700, 0.862] | -0.058 [-0.150, +0.034] | 0.784 [0.683, 0.866] | -0.013 [-0.098, +0.073] |
| laya-ft | asr-0.15 | 2 | 0.825 [0.743, 0.887] | -0.020 [-0.103, +0.058] | 0.781 [0.690, 0.850] | -0.015 [-0.076, +0.047] |
| lexical | asr-0.15 | 1 | 0.742 [0.670, 0.806] | -0.102 [-0.181, -0.024] | 0.731 [0.648, 0.797] | -0.066 [-0.141, +0.012] |

### Test split, hosted LLM readers and zero-shot Laya

| Reader | Condition | n runs | Vote key F1 | vs Jev | Opus key F1 | vs Jev |
|---|---|---|---|---|---|---|
| llm-deepseek-v4.1-flash-noreason | clean | 1 | 0.884 [0.796, 0.942] | -0.022 [-0.120, +0.058] | 0.892 [0.792, 0.949] | +0.050 [-0.023, +0.124] |
| llm-deepseek-v4.1-flash | clean | 1 | 0.856 [0.727, 0.948] | +0.015 [-0.076, +0.109] | 0.848 [0.642, 0.961] | +0.042 [-0.040, +0.136] |
| jev | clean | 1 | 0.906 [0.855, 0.941] | reference | 0.842 [0.751, 0.902] | reference |
| llm-qwen4-35b-a3b | clean | 1 | 0.794 [0.699, 0.918] | -0.119 [-0.216, +0.017] | 0.805 [0.701, 0.941] | -0.043 [-0.135, +0.089] |
| jev-smart | clean | 1 | 0.842 [0.761, 0.903] | -0.064 [-0.149, +0.014] | 0.797 [0.684, 0.878] | -0.045 [-0.138, +0.040] |
| llm-claude-haiku-5.5 | clean | 1 | 0.734 [0.670, 0.861] | -0.172 [-0.244, -0.037] | 0.759 [0.683, 0.907] | -0.083 [-0.165, +0.078] |
| llm-phi4 | clean | 1 | 0.780 [0.707, 0.843] | -0.126 [-0.198, -0.052] | 0.755 [0.667, 0.827] | -0.086 [-0.148, -0.014] |
| lexical | clean | 1 | 0.713 [0.642, 0.782] | -0.193 [-0.272, -0.112] | 0.702 [0.618, 0.779] | -0.140 [-0.218, -0.057] |
| laya | clean | 1 | 0.205 [0.181, 0.227] | -0.701 [-0.748, -0.644] | 0.205 [0.180, 0.228] | -0.637 [-0.704, -0.541] |
| laya | asr-0.15 | 1 | 0.179 [0.155, 0.201] | - | 0.179 [0.155, 0.203] | - |

### Dev-A

| Reader | Condition | n runs | Vote key F1 | vs Jev | Opus key F1 | vs Jev |
|---|---|---|---|---|---|---|
| jev | clean | 1 | 0.834 [0.632, 0.937] | reference | 0.779 [0.595, 0.888] | reference |
| jev-smart | clean | 1 | 0.814 [0.618, 0.958] | -0.019 [-0.188, +0.155] | 0.763 [0.586, 0.890] | -0.016 [-0.171, +0.115] |
| laya-ft | clean | 2 | 0.676 [0.590, 0.800] | -0.157 [-0.300, -0.007] | 0.657 [0.574, 0.776] | -0.122 [-0.255, +0.014] |
| laya-ft-smart | clean | 2 | 0.692 [0.608, 0.815] | -0.142 [-0.283, +0.008] | 0.655 [0.572, 0.775] | -0.124 [-0.259, +0.007] |
| lexical | clean | 1 | 0.650 [0.595, 0.737] | -0.183 [-0.302, -0.023] | 0.621 [0.562, 0.704] | -0.158 [-0.275, -0.014] |

### Dev-B

| Reader | Condition | n runs | Vote key F1 | vs Jev | Opus key F1 | vs Jev |
|---|---|---|---|---|---|---|
| jev | clean | 1 | 0.852 [0.801, 0.894] | reference | 0.844 [0.796, 0.888] | reference |
| jev-smart | clean | 1 | 0.799 [0.727, 0.857] | -0.052 [-0.133, +0.021] | 0.805 [0.725, 0.869] | -0.039 [-0.121, +0.031] |
| laya-ft | clean | 2 | 0.810 [0.757, 0.855] | -0.042 [-0.114, +0.023] | 0.801 [0.739, 0.855] | -0.043 [-0.121, +0.025] |
| laya-ft-smart | clean | 2 | 0.777 [0.702, 0.838] | -0.074 [-0.157, -0.002] | 0.782 [0.706, 0.845] | -0.062 [-0.144, +0.008] |
| lexical | clean | 1 | 0.745 [0.673, 0.805] | -0.107 [-0.188, -0.031] | 0.749 [0.673, 0.813] | -0.095 [-0.173, -0.022] |

Note: `llm-deepseek-v4.1-flash` (reasoning on) answered only 1,652 of 2,523 test cells; its F1 is on those cells. Files: `runs/t1/*.md`, `runs/final-table-real-test-r3n.md`.

## T7: calibration of every reader (saved probabilities, gold = 3-LLM vote)

`experiments/calibration.py`. ECE = expected calibration error on the top-class confidence, 15 bins; Brier = multi-class Brier score; both per cell (call x finding), seeds averaged. About 93% of cells are 'not discussed', so these numbers mostly reflect easy cells. Hosted LLMs answer in text and get confidence 1.0; Jev returns probabilities but 80% of its cells are at >= 0.99; Laya r3n is graded (54-67% at >= 0.99) and has the lowest ECE on test. Figure: `docs/figures/calibration_test.png`.

### Test split

| Reader | Condition | Cells | ECE | Brier | Mean confidence | Accuracy | Cells with confidence >= 0.99 |
|---|---|---|---|---|---|---|---|
| laya-ft | asr-0.15 | 2523 | 0.005 | 0.042 | 0.973 | 0.975 | 54% |
| laya-ft | clean | 2523 | 0.007 | 0.040 | 0.977 | 0.978 | 67% |
| llm-deepseek-v4.1-flash-noreason | clean | 2523 | 0.012 | 0.024 | 1.000 | 0.988 | 100% |
| llm-deepseek-v4.1-flash | clean | 1652 | 0.012 | 0.024 | 1.000 | 0.988 | 100% |
| jev | clean | 2523 | 0.012 | 0.023 | 0.975 | 0.987 | 80% |
| jev | asr-0.15 | 2523 | 0.015 | 0.033 | 0.968 | 0.980 | 75% |
| llm-qwen4-35b-a3b | clean | 2500 | 0.024 | 0.048 | 1.000 | 0.976 | 100% |
| laya-ft-smart | asr-0.15 | 2523 | 0.026 | 0.040 | 0.955 | 0.978 | 0% |
| jev-smart | asr-0.15 | 2523 | 0.027 | 0.031 | 0.957 | 0.984 | 3% |
| lexical | asr-0.15 | 2523 | 0.028 | 0.048 | 0.957 | 0.975 | 0% |
| laya-ft-smart | clean | 2523 | 0.028 | 0.039 | 0.954 | 0.978 | 0% |
| jev-smart | clean | 2523 | 0.029 | 0.032 | 0.957 | 0.984 | 3% |
| lexical | clean | 2523 | 0.029 | 0.050 | 0.957 | 0.974 | 0% |
| llm-phi4 | clean | 2523 | 0.032 | 0.064 | 1.000 | 0.968 | 100% |
| llm-claude-haiku-5.5 | clean | 2523 | 0.034 | 0.067 | 1.000 | 0.966 | 100% |
| laya | clean | 2523 | 0.189 | 0.740 | 0.519 | 0.330 | 0% |
| laya | asr-0.15 | 2523 | 0.260 | 0.799 | 0.533 | 0.273 | 0% |

### Dev-B

| Reader | Condition | Cells | ECE | Brier | Mean confidence | Accuracy | Cells with confidence >= 0.99 |
|---|---|---|---|---|---|---|---|
| jev | clean | 2641 | 0.007 | 0.039 | 0.972 | 0.975 | 79% |
| laya-ft | clean | 2641 | 0.015 | 0.063 | 0.971 | 0.962 | 61% |
| jev-smart | clean | 2641 | 0.016 | 0.061 | 0.956 | 0.967 | 3% |
| lexical | clean | 2641 | 0.016 | 0.076 | 0.957 | 0.960 | 0% |
| laya-ft-smart | clean | 2641 | 0.017 | 0.063 | 0.955 | 0.964 | 0% |
| llm-qwen3.8-27b | clean | 1722 | 0.019 | 0.037 | 1.000 | 0.981 | 100% |
| llm-qwen4-35b-a3b | clean | 2618 | 0.022 | 0.044 | 1.000 | 0.978 | 100% |
| llm-deepseek-v4.1-flash-noreason | clean | 2641 | 0.022 | 0.044 | 1.000 | 0.978 | 100% |
| llm-deepseek-v4.1-flash | clean | 1769 | 0.023 | 0.045 | 1.000 | 0.977 | 100% |
| llm-phi4 | clean | 2641 | 0.039 | 0.077 | 1.000 | 0.961 | 100% |
| llm-claude-haiku-5.5 | clean | 2641 | 0.046 | 0.092 | 1.000 | 0.954 | 100% |
| llm-gemini-3.8-flash | clean | 482 | 0.052 | 0.104 | 1.000 | 0.948 | 100% |

## T8: cost per 1,000 calls and latency per call (Bangla readers)

Cost: `experiments/cost_table.py` (`runs/cost-table.md`): Jev billed on the 110 test calls; hosted LLMs = logged tokens x
listed price, averaged over all their logged calls; Laya has no per-call fee. Latency per call (all 23 findings), median and
p90: Laya and Jev from the test-split bench `metrics.json` (`engineering`); hosted LLMs from `logs/calls.jsonl`
(client wall clock, network included, cache hits excluded, all logged calls). Laya timings are on a Kaggle T4 GPU;
laptop-CPU timings come with T13.

| Reader | Runs on | USD per 1,000 calls | Median ms per call | p90 ms |
|---|---|---|---|---|
| Lexical layer | local CPU | 0 | 20 | 45 |
| Laya r3n + lexical layer (`laya-ft-smart`) | local, T4 GPU | 0 | 71 | 186 |
| Laya r3n (`laya-ft`) | local, T4 GPU | 0 | 297 | 562 |
| Jev + layer (`jev-smart`) | hosted (OpenRouter) | 0.055 | 395 | 584 |
| Jev | hosted (OpenRouter) | 0.157 | 368 | 820 |
| DeepSeek V4.1 Flash, no reasoning | hosted (OpenRouter) | 0.171 | 1,531 | 2,206 |
| Qwen4 35B-A3B | hosted (OpenRouter) | 0.133 | 3,260 | 7,687 |
| Claude Haiku 5.5 | hosted (OpenRouter) | 0.565 | 3,883 | 6,193 |
| Phi-4 | hosted (Azure) | 0.283 | 7,256 | 7,872 |

Laya zero-shot (no fine-tuning) took a median 20 s per call on the T4 (`zeroshot--real-test`).

## T5b: plain encoders (BanglaBERT, XLM-R base) trained on exactly Laya r3n's data

Kaggle kernel `t5b-bert` (15 Dec 2026). Same training calls as r3n (6,000 template calls, all three LLM rounds, noisy copies), 3 seeds each, first-token vector + 23 x 3 head, whole call left-cut at 512 tokens, 5 epochs, best epoch by dev NLL (the 5th for all six runs, so longer training might still help). Dev sets only; no test read. Macro-F1 [95% CI, 2,000 call resamples], seeds averaged per cell; 'vs Laya' = reader minus Laya r3n (`laya-ft`), paired. Training on one T4: BanglaBERT 19 min, XLM-R 23 min per seed (Laya r3n: 76-80 min). Latency per call on the T4: BanglaBERT 12-13 ms, XLM-R 15-16 ms (Laya r3n 297 ms, T8).

### Dev-B (model-choice set), 3-LLM vote key

| Reader | Runs | Macro-F1 [95% CI] | vs Laya r3n [95% CI] |
|---|---|---|---|
| jev | 1 | 0.852 [0.801, 0.894] | +0.042 [-0.023, +0.114] |
| banglabert | 3 | 0.818 [0.758, 0.872] | +0.009 [-0.037, +0.060] |
| xlm-r-base | 3 | 0.811 [0.759, 0.854] | +0.001 [-0.048, +0.052] |
| laya-ft | 2 | 0.810 [0.757, 0.855] | reference |
| jev-smart | 1 | 0.799 [0.727, 0.857] | -0.010 [-0.069, +0.048] |
| laya-ft-smart | 2 | 0.777 [0.702, 0.838] | -0.032 [-0.096, +0.025] |
| lexical | 1 | 0.745 [0.673, 0.805] | -0.065 [-0.131, -0.003] |

### Dev-B, Opus key

| Reader | Runs | Macro-F1 [95% CI] | vs Laya r3n [95% CI] |
|---|---|---|---|
| jev | 1 | 0.844 [0.796, 0.888] | +0.043 [-0.025, +0.121] |
| banglabert | 3 | 0.827 [0.760, 0.887] | +0.026 [-0.020, +0.081] |
| jev-smart | 1 | 0.805 [0.725, 0.869] | +0.004 [-0.052, +0.058] |
| laya-ft | 2 | 0.801 [0.739, 0.855] | reference |
| xlm-r-base | 3 | 0.788 [0.739, 0.828] | -0.013 [-0.068, +0.046] |
| laya-ft-smart | 2 | 0.782 [0.706, 0.845] | -0.019 [-0.076, +0.035] |
| lexical | 1 | 0.749 [0.673, 0.813] | -0.052 [-0.113, +0.007] |

### Dev-A, 3-LLM vote key

| Reader | Runs | Macro-F1 [95% CI] | vs Laya r3n [95% CI] |
|---|---|---|---|
| jev | 1 | 0.834 [0.632, 0.937] | +0.157 [+0.007, +0.300] |
| jev-smart | 1 | 0.814 [0.618, 0.958] | +0.138 [+0.007, +0.299] |
| banglabert | 3 | 0.699 [0.606, 0.839] | +0.023 [-0.029, +0.087] |
| laya-ft-smart | 2 | 0.692 [0.608, 0.815] | +0.016 [-0.048, +0.073] |
| xlm-r-base | 3 | 0.683 [0.596, 0.806] | +0.006 [-0.048, +0.060] |
| laya-ft | 2 | 0.676 [0.590, 0.800] | reference |
| lexical | 1 | 0.650 [0.595, 0.737] | -0.026 [-0.110, +0.021] |

### Dev-A, Opus key

| Reader | Runs | Macro-F1 [95% CI] | vs Laya r3n [95% CI] |
|---|---|---|---|
| jev | 1 | 0.779 [0.595, 0.888] | +0.122 [-0.014, +0.255] |
| jev-smart | 1 | 0.763 [0.586, 0.890] | +0.106 [-0.007, +0.248] |
| banglabert | 3 | 0.663 [0.574, 0.787] | +0.006 [-0.037, +0.058] |
| laya-ft | 2 | 0.657 [0.574, 0.776] | reference |
| laya-ft-smart | 2 | 0.655 [0.572, 0.775] | -0.002 [-0.056, +0.046] |
| xlm-r-base | 3 | 0.652 [0.569, 0.772] | -0.005 [-0.050, +0.038] |
| lexical | 1 | 0.621 [0.562, 0.704] | -0.037 [-0.111, +0.005] |

### Generated dev calls (gen-dev)

| Reader | Runs | Macro-F1 [95% CI] | vs Laya r3n [95% CI] |
|---|---|---|---|
| banglabert | 3 | 0.975 [0.960, 0.989] | +0.015 [-0.002, +0.033] |
| xlm-r-base | 3 | 0.968 [0.953, 0.983] | +0.008 [-0.008, +0.025] |
| laya-ft | 2 | 0.961 [0.942, 0.976] | reference |
| laya-ft-smart | 2 | 0.849 [0.817, 0.880] | -0.112 [-0.141, -0.083] |

**Reading.** On the model-choice set (dev-B) BanglaBERT and XLM-R base trained on the same synthetic calls match Laya r3n: every difference is within ±0.03 and every CI includes 0, under both answer keys. So most of Laya's real-call accuracy comes from the synthetic training data, not from Laya itself; Laya's remaining case is flexibility (a new finding needs only a new question; typed probabilities; numbers), while the plain encoders are 20x faster. Files: `runs/t5b/*.md`.

## T22: plain mmBERT-small and mmBERT-base trained on exactly Laya r3n's data (gate G2)

Kaggle kernel `t22-mmbert` (15 Dec 2026), job file `experiments/kaggle_jobs/t22_mmbert.json`. Same 10,380 training calls as r3n, first-token vector + 23 x 3 head, whole call left-cut at 1,024 tokens (Laya's limit), 5 epochs, 3 seeds each. mmBERT-small used batch 16; mmBERT-base used batch 8, because 16 ran out of memory on a T4 in the pilot. Best epoch by dev NLL: the 5th for five runs, the 4th for `mmbb-s1`. Dev sets only; no test read. Macro-F1 [95% CI, 2,000 call resamples], seeds averaged per cell; 'vs Laya' = reader minus Laya r3n, paired. BanglaBERT and XLM-R are T5b's saved rows. Run folders: `runs/kaggle-t22-mmbert`, `runs/kaggle-laya-r3n`, `runs/kaggle-t5b-bert`, `runs/bench/baselines--real-dev-a|b`.

**Result.** The rule was fixed in issue #8 before any run: plain mmBERT becomes the main model only if its dev-B macro-F1 beats Laya r3n with the paired 95% CI above 0, checked again on the Opus key. **Neither size meets it.** The better one on dev-B, mmBERT-small, is +0.013 [-0.021, +0.047] on the vote key and +0.013 [-0.020, +0.044] on the Opus key. By the rule, the main model is the new Laya, retrained (B4).

### Dev-B (model-choice set), 3-LLM vote key

| Reader | Runs | Macro-F1 [95% CI] | Missed present | vs Laya r3n [95% CI] |
|---|---|---|---|---|
| jev | 1 | 0.852 [0.801, 0.894] | 17.9% | +0.042 [-0.023, +0.114] |
| mmbert-small | 3 | 0.823 [0.764, 0.872] | 24.6% | +0.013 [-0.021, +0.047] |
| banglabert | 3 | 0.818 [0.758, 0.872] | 19.5% | +0.009 [-0.037, +0.060] |
| xlm-r-base | 3 | 0.811 [0.759, 0.854] | 23.6% | +0.001 [-0.048, +0.052] |
| mmbert-base | 3 | 0.811 [0.750, 0.860] | 24.1% | +0.001 [-0.041, +0.041] |
| laya-ft | 2 | 0.810 [0.757, 0.855] | 27.2% | reference |
| jev-smart | 1 | 0.799 [0.727, 0.857] | 32.8% | -0.010 [-0.069, +0.048] |
| laya-ft-smart | 2 | 0.777 [0.702, 0.838] | 32.3% | -0.032 [-0.096, +0.025] |
| lexical | 1 | 0.745 [0.673, 0.805] | 37.9% | -0.065 [-0.131, -0.003] |

### Dev-B, Opus key

| Reader | Runs | Macro-F1 [95% CI] | Missed present | vs Laya r3n [95% CI] |
|---|---|---|---|---|
| jev | 1 | 0.844 [0.796, 0.888] | 9.9% | +0.043 [-0.025, +0.121] |
| banglabert | 3 | 0.827 [0.760, 0.887] | 12.3% | +0.026 [-0.020, +0.081] |
| mmbert-small | 3 | 0.814 [0.750, 0.866] | 17.3% | +0.013 [-0.020, +0.044] |
| jev-smart | 1 | 0.805 [0.725, 0.869] | 22.2% | +0.004 [-0.052, +0.058] |
| laya-ft | 2 | 0.801 [0.739, 0.855] | 16.7% | reference |
| mmbert-base | 3 | 0.800 [0.733, 0.858] | 16.7% | -0.001 [-0.039, +0.037] |
| xlm-r-base | 3 | 0.788 [0.739, 0.828] | 17.3% | -0.013 [-0.068, +0.046] |
| laya-ft-smart | 2 | 0.782 [0.706, 0.845] | 21.6% | -0.019 [-0.076, +0.035] |
| lexical | 1 | 0.749 [0.673, 0.813] | 28.4% | -0.052 [-0.113, +0.007] |

### Dev-A, 3-LLM vote key

| Reader | Runs | Macro-F1 [95% CI] | Missed present | vs Laya r3n [95% CI] |
|---|---|---|---|---|
| jev | 1 | 0.834 [0.632, 0.937] | 10.5% | +0.157 [+0.007, +0.300] |
| jev-smart | 1 | 0.814 [0.618, 0.958] | 14.9% | +0.138 [+0.007, +0.299] |
| mmbert-base | 3 | 0.712 [0.605, 0.856] | 16.0% | +0.036 [+0.006, +0.099] |
| mmbert-small | 3 | 0.699 [0.604, 0.838] | 16.6% | +0.023 [-0.026, +0.089] |
| banglabert | 3 | 0.699 [0.606, 0.839] | 12.2% | +0.023 [-0.029, +0.087] |
| laya-ft-smart | 2 | 0.692 [0.608, 0.815] | 14.9% | +0.016 [-0.048, +0.073] |
| xlm-r-base | 3 | 0.683 [0.596, 0.806] | 14.4% | +0.006 [-0.048, +0.060] |
| laya-ft | 2 | 0.676 [0.590, 0.800] | 21.0% | reference |
| lexical | 1 | 0.650 [0.595, 0.737] | 20.4% | -0.026 [-0.110, +0.021] |

### Dev-A, Opus key

| Reader | Runs | Macro-F1 [95% CI] | Missed present | vs Laya r3n [95% CI] |
|---|---|---|---|---|
| jev | 1 | 0.779 [0.595, 0.888] | 11.0% | +0.122 [-0.014, +0.255] |
| jev-smart | 1 | 0.763 [0.586, 0.890] | 13.1% | +0.106 [-0.007, +0.248] |
| mmbert-base | 3 | 0.677 [0.577, 0.815] | 13.1% | +0.020 [-0.005, +0.067] |
| mmbert-small | 3 | 0.669 [0.578, 0.797] | 13.1% | +0.012 [-0.030, +0.063] |
| banglabert | 3 | 0.663 [0.574, 0.787] | 9.7% | +0.006 [-0.037, +0.058] |
| laya-ft | 2 | 0.657 [0.574, 0.776] | 15.2% | reference |
| laya-ft-smart | 2 | 0.655 [0.572, 0.775] | 13.8% | -0.002 [-0.056, +0.046] |
| xlm-r-base | 3 | 0.652 [0.569, 0.772] | 11.0% | -0.005 [-0.050, +0.038] |
| lexical | 1 | 0.621 [0.562, 0.704] | 19.3% | -0.037 [-0.111, +0.005] |

### Generated dev calls (gen-dev)

| Reader | Runs | Macro-F1 [95% CI] | Missed present | vs Laya r3n [95% CI] |
|---|---|---|---|---|
| mmbert-base | 3 | 0.982 [0.969, 0.992] | 3.0% | +0.021 [+0.010, +0.034] |
| banglabert | 3 | 0.975 [0.960, 0.989] | 4.5% | +0.015 [-0.002, +0.033] |
| mmbert-small | 3 | 0.970 [0.955, 0.983] | 3.8% | +0.010 [-0.006, +0.026] |
| xlm-r-base | 3 | 0.968 [0.953, 0.983] | 6.0% | +0.008 [-0.008, +0.025] |
| laya-ft | 2 | 0.961 [0.942, 0.976] | 5.3% | reference |
| laya-ft-smart | 2 | 0.849 [0.817, 0.880] | 30.8% | -0.112 [-0.141, -0.083] |

### Training time and GPU speed

Training: `training_manifest.json` of each seed. Reading time: median per dev-B call on the Kaggle GPU, `metrics.json` of each seed.

| Model | Training per seed | Time per call |
|---|---|---|
| mmBERT-small | 31.3 to 32.9 min | 21 to 22 ms |
| mmBERT-base | 61.9 to 65.2 min | 30 to 32 ms |
| Laya r3n | not compared here | 380 to 435 ms |

The whole run and both pilots used 3.10 Kaggle GPU-hours (`kaggle quota`; budget 5).

**Reading.** On real calls every plain encoder trained on these calls matches Laya within noise on dev-B, as in T5b, and mmBERT-base is no better than the half-size mmBERT-small there. So the encoder is not what limits accuracy on real calls. The one mmBERT-Laya difference on real calls whose CI excludes 0 is mmBERT-base on dev-A with the vote key (+0.036 [+0.006, +0.099]); it does not hold on the Opus key, and dev-A is not the model-choice set. mmBERT answers all 23 findings in one pass, so it reads a call more than 10 times faster than Laya, which reads the call again for each question. Speed is not part of the rule.

## C8: mmBERT-small accuracy arms (dev sets)

Issue #27. Which new training data should go into the final model? **Only one of six files passes: the English dialogues
translated into Bangla** (`data/train_en/en_bn.jsonl`). Dev-A and dev-B only, no test read.

Each arm = the control's data (the T22 recipe) plus one file, seeds 0-2, probabilities averaged. The gates were fixed in the issue
before any result. On dev-B, vote key, against the control: macro-F1 falls by at most 0.005; mean p(absent) on gold-absent cells
rises; absent AUPRC does not fall; present F1 falls by at most 0.01; invented presents rise by at most 10% (14 to 15.4). Dev-A
macro-F1 falls by at most 0.01. The recogniser arm must also raise dev-B macro-F1 on the recogniser's text.

Command, from the folder that holds `runs/`: `python experiments/arms_table.py <arm>=<bench folder>`. Folders:
`runs/kaggle-c8-mmbs` (control), `runs/kaggle-t24-mmbs-asr` (control on the recogniser's text), `runs/kaggle-c8-asrtts`,
`runs/kaggle-c8-round4`, `runs/kaggle-c8-english`; each arm folder has its printed tables in `arms.md`. Job files:
`experiments/kaggle_jobs/c8_*.json`.

**3-LLM vote key (decides).** Gates that fail are in bold.

| Arm (file added) | Calls added | Dev-B F1 | Single runs | Minus control [95% CI] | Mean p(absent) | Absent AUPRC | Present F1 | Invented presents | Dev-A F1 | Dev-B F1, recogniser's text | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| control | | 0.807 | 0.786 / 0.783 / 0.813 | reference | 0.602 | 0.633 | 0.814 | 14 | 0.685 | 0.758 | |
| Recogniser-like text (`pool_asrtts`) | 1,335 | 0.813 | 0.775 / 0.797 / 0.817 | +0.006 [-0.022, +0.038] | 0.635 | 0.693 | 0.818 | **16** | 0.694 | **0.744** | fails |
| Denial twins (`pool_v4_denial`) | 417 | **0.800** | 0.791 / 0.781 / 0.805 | -0.007 [-0.034, +0.020] | 0.635 | 0.661 | 0.812 | **16** | 0.702 | 0.721 | fails |
| Hard negatives (`pool_v4_hardneg`) | 122 | 0.816 | 0.770 / 0.794 / 0.788 | +0.009 [-0.016, +0.041] | 0.622 | 0.665 | **0.798** | **21** | 0.767 | 0.744 | fails |
| Long calls (`pool_v4_long`) | 32 | 0.821 | 0.758 / 0.805 / 0.811 | +0.014 [-0.022, +0.051] | **0.584** | 0.643 | **0.788** | 12 | 0.697 | 0.744 | fails |
| English dialogues (`en_asis`) | 196 | 0.806 | 0.770 / 0.807 / 0.808 | -0.001 [-0.039, +0.039] | 0.617 | 0.672 | 0.818 | **16** | 0.729 | 0.737 | fails |
| The same in Bangla (`en_bn`) | 196 | 0.836 | 0.828 / 0.809 / 0.792 | +0.029 [-0.002, +0.065] | 0.667 | 0.707 | 0.814 | 14 | 0.688 | 0.767 | **passes** |

**Opus key (check):** dev-B macro-F1 is 0.809 for the control, then 0.817, 0.793, 0.795, 0.814, 0.818 and 0.825 in the order of
the table. The Bangla arm passes every gate on this key too; so do the recogniser and English arms.

**Combined run: not needed.** The issue asks for all passing arms together, and there is only one.

**Reading**
- **No difference on clean dev-B is clear of chance.** Every interval there includes 0. The control's recipe was trained five
  times, and averages of three of those runs go from 0.807 to 0.831 (`runs/kaggle-c8-mmbs`, `runs/kaggle-c8-mmbs-repeat`). The
  control used here, fixed before the repeats, is the lowest of these ten averages. Single runs overlap too: 0.792 to 0.828 for
  the passing arm, 0.783 to 0.813 for the control's five. With six arms tried, 0.836 could also be luck.
- **Two of the files made against a known error did not remove it.** Hard negatives were written to stop invented presents, and
  these went up from 14 to 21. Denial twins raised p(absent), but not macro-F1.
- **Denial twins hurt on the recogniser's text:** -0.037 [-0.073, -0.004] on dev-B.
- **The long-call arm hardly tests long calls.** It has 32 calls, and with the 1,024-token cut the model sees the words of only 16
  of their 119 labels.

## T5: does English training data help the final model? (dev sets)

Issue #21. Yes, when it is translated into Bangla; not as English. Each arm is the C8 control (mmBERT-small, the T22 recipe) plus
one file of 196 MTS-Dialog dialogues (`data/train_en/`, made as described in `docs/decisions.md`), seeds 0-2, probabilities
averaged. Dev sets only; the arms' test score is not read here.

Runs: `runs/kaggle-c8-english` (job file `experiments/kaggle_jobs/c8_english.json`), control `runs/kaggle-c8-mmbs` and, on the
recogniser's text, `runs/kaggle-t24-mmbs-asr`. Output: `runs/kaggle-c8-english/arms.md`. Command, with
`R=runs/kaggle-c8-english/runs/bench`: `python experiments/arms_table.py enasis=$R enbn=$R`.

**3-LLM vote key (decides)**

| Arm | Dev-B F1 | Minus control [95% CI] | Single seeds | Mean p(absent) on absent | Absent AUPRC | Present F1 | Invented presents | Dev-A F1 | Dev-B F1, recogniser's text |
|---|---|---|---|---|---|---|---|---|---|
| control | 0.807 | reference | 0.786 / 0.783 / 0.813 | 0.602 | 0.633 | 0.814 | 14 | 0.685 | 0.758 |
| + English as it is | 0.806 | -0.001 [-0.039, +0.039] | 0.770 / 0.807 / 0.808 | 0.617 | 0.672 | 0.818 | 16 | 0.729 | 0.737 |
| + the same, translated into Bangla | 0.836 | +0.029 [-0.002, +0.065] | 0.828 / 0.809 / 0.792 | 0.667 | 0.707 | 0.814 | 14 | 0.688 | 0.767 |

**Opus key (check):** dev-B 0.809 for the control, 0.818 with English (+0.009 [-0.032, +0.047]) and 0.825 with Bangla (+0.016
[-0.014, +0.052]).

**Verdict by the rules fixed in #27.** The translated arm passes every gate on both keys. The English arm fails one on the vote
key: 16 invented presents, against a limit of 15.4 (14 plus 10%).

**How sure is this? Not very.** Both intervals of the translated arm include 0. The control's recipe was trained five
times; averages of three of those runs go from 0.807 to 0.831 (`runs/kaggle-c8-mmbs`, `runs/kaggle-c8-mmbs-repeat`; comment on
#27). The control here is the lowest of these, and 0.836 is only just above the highest. The gain in "absent" answers (mean p(absent)
0.602 to 0.667) is the clearest sign, and it is what the data was chosen for. The translations were not checked by a person.

## T11 / final model: number answers, calibration and review cut-off (mmBERT-small, dev sets)

**Final model: Kaggle kernel `t11-mmbs-final`** (16 Dec 2026, job file `experiments/kaggle_jobs/t11_mmbs_final.json`), 3 seeds (`mmbsfin-s0/1/2`), 33 to 35 min of training each: the T22 recipe, plus a head that answers the 4 number questions, plus the one data file that passed C8 (`data/train_en/en_bn.jsonl`, 196 translated dialogues). An earlier run without that file, `t11-mmbs-num` (`mmbsnum-s0/1/2`), is kept below for comparison. Dev sets only; no test read.

Run folders: `runs/kaggle-t11-mmbs-final/results/runs/bench/mmbsfin-s*` (final), `runs/kaggle-t11-mmbs-num/results/runs/bench/mmbsnum-s*` (number head, no new data), `runs/kaggle-t22-mmbert/results/runs/bench/mmbs-s*` (T22: neither), `runs/kaggle-laya-r3n/runs/bench/r3n-s*` (Laya r3n, reader `laya-ft`, 2 seeds), `runs/opus-key/` (the same rows under the Opus key, from `experiments/rescore_opus.py`). Printed tables: `runs/t11/final2-*.md`.

### Number answers: pass

Right answers in each run's `quantities.json`. The pass rule was fixed before the run (`docs/decisions.md`): a mean per seed of at least 21.0 of 23 on gen-dev and 4.0 of 6 on probe.

| Set | Laya r3n, seeds 0, 1 | `mmbsnum`, seeds 0, 1, 2 | Final, seeds 0, 1, 2 | Mean, final | Needed |
|---|---|---|---|---|---|
| gen-dev (23) | 22, 21 | 23, 22, 23 | 23, 22, 23 | 22.7 | 21.0 |
| probe (6) | 5, 4 | 5, 5, 5 | 5, 5, 5 | 5.0 | 4.0 |

Both runs miss the same two calls, always on days of fever: `gen-10-03082` (seed 1) and `v2-asr-01` (every seed). Real calls have no number labels, so this says nothing about numbers in real calls, and the sets are small.

### The 23 findings

Macro-F1, seeds averaged per cell, 95% call-bootstrap CI. Reader names are made distinct in copied rows, then `python experiments/final_table.py --set <set> --ref <reader> <folders>`. In brackets: the mean of the three single runs.

| Set | Key | T22 (no number head) | `mmbsnum` (number head) | **Final** (number head + `en_bn`) | Final vs `mmbsnum` | Final vs T22 | Final vs Laya r3n |
|---|---|---|---|---|---|---|---|
| dev-B | vote | 0.823 (0.799) | 0.799 (0.798) | **0.824 [0.764, 0.871]** (0.811) | +0.025 [-0.017, +0.074] | +0.001 [-0.033, +0.032] | +0.014 [-0.029, +0.055] |
| dev-B | Opus | 0.814 (0.796) | 0.776 (0.780) | **0.820 [0.761, 0.869]** (0.816) | +0.044 [-0.001, +0.095] | +0.006 [-0.030, +0.038] | +0.019 [-0.026, +0.060] |
| dev-A | vote | 0.699 (0.684) | 0.678 (0.676) | 0.683 [0.596, 0.811] (0.687) | +0.005 [-0.025, +0.045] | -0.016 [-0.048, -0.001] | +0.007 [-0.047, +0.065] |
| dev-A | Opus | 0.669 (0.654) | 0.653 (0.650) | 0.660 [0.575, 0.779] (0.662) | +0.007 [-0.015, +0.038] | -0.009 [-0.037, +0.005] | +0.002 [-0.046, +0.049] |
| gen-dev | labels | 0.970 (0.953) | 0.964 (0.955) | 0.963 [0.946, 0.978] (0.945) | -0.001 [-0.018, +0.014] | -0.007 [-0.023, +0.007] | +0.002 [-0.014, +0.018] |

**Reading.** The final model replaces `mmbsnum` by the rule fixed before the run (`docs/decisions.md`). It is level with T22 and with Laya r3n on dev-B, and it also answers the numbers. No gain is proven: every dev-B interval includes 0, and retraining alone moves a three-run average by about 0.02 (#27). On dev-A (vote key) it is slightly under T22, with an interval that just excludes 0. It misses a little more: missed-present on dev-B is 0.267 (vote), against 0.246 for both earlier models.

### Calibration

`python experiments/calibration.py --set real-dev-b <the seeds' folders>`. ECE = expected calibration error on the top-class confidence, 15 bins. Ratios are of the rounded values.

| Set | Key | ECE, Laya r3n | ECE, mmBERT-small | Ratio | Brier, Laya r3n | Brier, mmBERT-small | Mean confidence / accuracy, mmBERT-small |
|---|---|---|---|---|---|---|---|
| dev-A | vote | 0.010 | 0.014 | 1.4 | 0.045 | 0.035 | 0.992 / 0.978 |
| dev-B | vote | 0.015 | 0.020 | 1.3 | 0.063 | 0.052 | 0.989 / 0.971 |
| dev-A | Opus | 0.010 | 0.018 | 1.8 | 0.047 | 0.044 | 0.992 / 0.975 |
| dev-B | Opus | 0.014 | 0.016 | 1.1 | 0.056 | 0.044 | 0.989 / 0.975 |

mmBERT-small stays under twice Laya's error (the limit in #11) on both sets and keys, closest on dev-A with the Opus key. It is too sure of itself: 93% of its dev-B answers have confidence 0.99 or more (Laya: 61%). Its Brier score is lower on every row.

### Sending uncertain answers to a person

`python experiments/review_cutoff.py runs/kaggle-laya-r3n/runs/bench/r3n runs/kaggle-t11-mmbs-final/results/runs/bench/mmbsfin` (vote key; `runs/opus-key/r3n runs/opus-key/mmbsfin` for the Opus key). As in T21: an answer is uncertain when its highest probability is under the limit. The limit for each target share is chosen on dev-A from confidence alone and applied unchanged to dev-B. Macro-F1 on the dev-B answers that are kept:

| Target kept (dev-A) | mmBERT-small limit | mmBERT-small: dev-B kept | Vote key | Opus key | Laya r3n limit | Laya r3n: dev-B kept | Vote key | Opus key |
|---|---|---|---|---|---|---|---|---|
| 100% | 0.000 | 100.0% | 0.824 | 0.820 | 0.000 | 100.0% | 0.810 | 0.801 |
| 95% | 0.990 | 93.0% | 0.878 | 0.868 | 0.980 | 91.6% | 0.904 | 0.884 |
| 90% | 0.997 | 86.5% | 0.911 | 0.898 | 0.987 | 85.0% | 0.906 | 0.906 |
| 80% | 0.998 | 76.7% | 0.899 | 0.877 | 0.989 | 73.9% | 0.923 | 0.923 |
| 70% | 0.999 | 67.6% | 0.927 | 0.936 | 0.990 | 63.6% | 0.922 | 0.903 |
| 50% | 0.999 | 49.0% | 0.974 | 0.930 | 0.991 | 44.8% | 0.946 | 0.908 |

- **The cut-off helps the final model.** Sending the 7% least sure dev-B answers to a person lifts macro-F1 on the rest from 0.824 to 0.878; sending 13.5% gives 0.911 (Laya r3n: 0.904 at 8% sent, 0.906 at 15%).
- **The size of the gain is uncertain.** With the same method, sending 8% to 9% changed T22's model from 0.823 to 0.805 and `mmbsnum` from 0.799 to 0.838. Do not read a single row as the expected gain.
- **Per whole call** (the same command prints these rows): 0.848 (vote) and 0.844 (Opus) on the kept calls when 9% of calls are sent to a person.
- These rows have no confidence intervals, and the kept sets differ in their mix of states, so macro-F1 on a small kept set rests on few "absent" and "present" answers.

## T20: does Laya answer a finding it was never trained on?

Kaggle kernel `t20-holdout` (15 Dec 2026). r3n's recipe and data, seed 0, with every training and dev item for the 3
findings with the most stated cells on dev-A + dev-B removed: **fever, cough, runny nose** (chosen from label counts
before training). Seed 1 ran out of GPU memory at the end of epoch 2 (same allocator fragmentation as r3n seed 2); the
effect below is far outside the CIs, so one seed is enough. Macro-F1 over the 3 states, on the held-out findings' cells
only (or the other 20), 3-LLM vote key, call-bootstrap CIs, paired against r3n seed 0 (trained on them). `-smart` =
with the lexical layer. Dev only.

| Dev-B | Held-out 3 findings | vs r3n | Other 20 findings | vs r3n |
|---|---|---|---|---|
| r3n seed 0 (trained on them) | 0.866 [0.806, 0.923] | reference | 0.622 [0.541, 0.682] | reference |
| Jev | 0.862 | -0.004 | 0.798 | +0.176 |
| Lexical layer alone | 0.752 | -0.114 | 0.659 | +0.037 |
| Held-out model + lexical layer | 0.731 | -0.135 | 0.663 | +0.041 |
| Zero-shot Laya (no fine-tuning) | 0.339 | -0.526 | 0.183 | -0.439 |
| **Held-out model (new question, never trained)** | **0.236 [0.222, 0.249]** | **-0.629** | 0.630 | +0.008 |

Dev-A agrees (held-out findings: 0.245 against 0.738 for r3n seed 0).

**Reading.** Laya does **not** answer a finding it was not trained on: on dev-B it called every held-out cell
"not discussed" except one (0 of 140 present cells found), worse than zero-shot Laya. Fine-tuning on 20 findings
taught it to say "not discussed" to any other question. Removing the 3 findings did not hurt the other 20 (+0.008).
The lift of the `-smart` row comes from the lexical layer, which knows all 23 findings. So the claim "a new finding is
only a new question" is **dropped**: like BanglaBERT, Laya needs training calls for every new finding. Files:
`runs/t20/`, `runs/kaggle-t20-holdout/`.

## T2: real offline speech recognition on the test split (second test read, approved and logged)

Logged before the run in `docs/issues/issue4_t2_local_asr_test.md` (PI go-ahead 15 Dec 2026). Input: the offline
Bangla Conformer transcripts of the 110 test calls (`work/local_asr/`, dataset repo), every segment as one caregiver
turn (the recogniser gives no speakers). Word error rate against the dataset transcript: **0.557** (too low: Bangla words
were counted in pieces, see [T24](#t24-recogniser-error-rate-against-a-second-machine-transcript); 107 calls; the
reference is itself a machine transcript, not a human one), median decode 6.5 s per call on the laptop CPU. Laya r3n
seeds 0 and 1 (run on the laptop, `runs/bench/t2-r3n-s{0,1}--real-test`), probabilities averaged per cell; clean rows
from the Kaggle r3n runs, lexical and Jev from `runs/bench/baselines--real-test`. Jev was **not** run on this text: it
is not de-identified (names), and Jev is hosted. Macro-F1 [95% call-bootstrap CI], paired difference against Laya r3n
on the clean transcript.

| Test, 110 calls | Vote key | vs Laya clean | Opus key | vs Laya clean | missed-present (vote) |
|---|---|---|---|---|---|
| Laya r3n, clean transcript | 0.833 [0.747, 0.897] | reference | 0.801 [0.708, 0.869] | reference | 0.124 |
| Laya r3n, simulated ASR 15% WER (from the first read) | 0.825 [0.743, 0.887] | - | - | - | 0.154 |
| **Laya r3n, real offline ASR** | **0.696 [0.625, 0.753]** | **-0.137 [-0.213, -0.066]** | **0.673 [0.598, 0.730]** | **-0.128 [-0.199, -0.062]** | 0.296 |
| Laya r3n + lexical layer (smart), clean | 0.773 [0.689, 0.847] | -0.060 [-0.137, +0.002] | 0.769 [0.672, 0.855] | -0.032 [-0.122, +0.045] | 0.166 |
| Laya r3n + lexical layer, real offline ASR | 0.719 [0.632, 0.791] | -0.114 [-0.202, -0.033] | 0.717 [0.608, 0.800] | -0.084 [-0.192, +0.014] | 0.308 |
| Lexical layer alone, clean | 0.713 [0.642, 0.782] | -0.119 [-0.196, -0.047] | 0.702 [0.618, 0.779] | -0.099 [-0.190, -0.020] | 0.213 |
| Lexical layer alone, real offline ASR | 0.677 [0.594, 0.746] | -0.155 [-0.234, -0.085] | 0.693 [0.588, 0.780] | -0.108 [-0.213, -0.005] | 0.325 |
| Jev, clean (not run on ASR text) | 0.906 [0.855, 0.941] | - | - | - | 0.107 |

**Findings.** Real recognition text costs Laya about 0.13 macro-F1 under both keys (CI excludes 0), against ~0.01 for
the simulated 15% WER: the simulation understated real speech by an order of magnitude (real WER is 0.56, not 0.15).
The loss is almost all missed present findings (missed-present 0.12 -> 0.30); invented absents stay near 0. With
recognition errors, the lexical layer helps instead of hurting (smart 0.719 vs 0.696), and the keyword rules lose least.
Caveats: no speaker labels in the ASR text; the WER reference is a machine transcript.

## T12: int8 quantisation of Laya r3n seed 0 (laptop CPU)

Laptop Intel i5-1145G7, 16 GB, PyTorch dynamic int8 (`TRIAGE_LAYA_QUANT`, encoder only; the decision head stays fp32).
`int8` = every Linear layer of the encoder; `int8-mlp` = only the 44 feed-forward Linear layers, attention in fp32.
Pass rule, fixed in docs/PLAN_V2.md before any run: dev-B macro-F1 drop <= 0.005 **and** >= 99.5% of cells keep the
same state (`experiments/quant_compare.py`). Vote key. Latency is the median per whole call, single runs on a laptop in
normal use (not controlled: other programs were open), so treat it as approximate.

| Set | Variant | Cells | Macro-F1 fp32 -> quantised | Drop | Same state | Median latency per call | Verdict |
|---|---|---|---|---|---|---|---|
| dev-B | int8 | 2,641 | 0.777 -> 0.763 | 0.014 | 96.5% | 15.9 -> 10.1 s | fail |
| dev-B | int8-mlp | 2,641 | 0.777 -> 0.743 | 0.034 | 96.6% | 15.9 -> 14.5 s | fail |
| dev-A | int8 | 2,734 | 0.668 -> 0.667 | 0.001 | 97.4% | 14.4 -> 7.5 s | fail (same-state rule) |
| probe v3 | int8 | 667 | 0.915 -> 0.871 | 0.045 | 97.9% | 4.1 -> 2.7 s | fail |

**Findings.** Both variants fail. The flips are mostly present -> not discussed (dev-B, int8: 145 -> 112 present cells
found; int8-mlp: 115), so quantisation makes Laya miss symptoms. Keeping attention in fp32 (int8-mlp) did not help: it
lost more and gained little speed.

**Same model through ONNX Runtime (16 Dec, AMD Ryzen 7 250, rehearsal).** dev-B, against Laya 0.6.0 fp32 (145 of 195
present cells found): ONNX fp32 100% same state, drop 0.0000 (1,288 MB); int8 everywhere 97.39%, +0.0188, 122 found
(923 MB); int8 with the second feed-forward layer (`mlp.Wo`) in fp32 99.24%, -0.0179, 141 found (981 MB), and on dev-A
99.71%, +0.0092. None passed. The cause it found, int8 ranges on the input of `mlp.Wo`, carried over to mmBERT below. The
Laya-only scripts are in this branch's history (commits `3baf9e8`, `f19fa3f`), not in the tree.

### The final model `mmbsfin-s1`: the file for phones and slow CPUs (issue #12)

Checkpoint: `mmbsfin-s1` (Kaggle kernel `t11-mmbs-final`, with the number head). Reference: PyTorch fp32 on the same laptop, which
gives the same scores as Kaggle (dev-B macro-F1 0.809, 137 of 195 present cells found; dev-A 0.676, 142 of 181). Vote key.

Rule fixed in issue #12 before any run: lossless = dev-B macro-F1 drop <= 0.005, >= 99.5% of cells keep their state, number
answers on gen-dev unchanged; ship the smallest lossless file. Which layers stay in fp32 is chosen first, on 166 generated calls only.

On the laptop (AMD Ryzen 7 250, which has the VNNI instructions for int8):

| File | Size | dev-B same state | dev-B drop | dev-B found (lost / won) | dev-A same state | dev-A drop | dev-A found (lost / won) | gen-dev number picks changed (of 292) | Stated numbers right, gen-dev / probe | Rule |
|---|---|---|---|---|---|---|---|---|---|---|
| ONNX fp32 | 562 MB | 100.00% | +0.0000 | 137 (0 / 0) | 100.00% | +0.0000 | 142 (0 / 0) | 0 | 22 of 23 / 5 of 6 | pass |
| fp32, trimmed table | 179 MB | 99.96% | -0.0012 | 138 (0 / 1) | 99.89% | -0.0012 | 143 (1 / 2) | 0 | 22 of 23 / 5 of 6 | pass |
| **fp32, trimmed int8 table (ships)** | **172 MB** | 99.96% | -0.0012 | 138 (0 / 1) | 99.89% | -0.0012 | 143 (1 / 2) | 0 | 22 of 23 / 5 of 6 | pass |
| mixed int8 (`mlp.Wo`, `mlp.Wi` in fp32), trimmed table | 140 MB | 99.66% | -0.0069 | 142 (1 / 6) | 99.74% | +0.0006 | 143 (2 / 3) | 0 | 22 of 23 / 5 of 6 | pass |
| mixed int8 (same), trimmed int8 table | 133 MB | 99.81% | +0.0018 | 138 (2 / 3) | 99.78% | -0.0080 | 144 (1 / 3) | 0 | 22 of 23 / 5 of 6 | pass here, smallest; **fails on Kaggle's CPU** |
| mixed int8 (`mlp.Wo` in fp32), trimmed table | 82 MB | 99.77% | -0.0080 | 141 (1 / 5) | 99.89% | -0.0085 | 143 (0 / 1) | 0 | 22 of 23 / 5 of 6 | passes, but layers not the chosen ones |
| mixed int8 (`mlp.Wo` in fp32), trimmed int8 table | 75 MB | 99.73% | -0.0037 | 140 (2 / 5) | 99.85% | -0.0059 | 143 (0 / 1) | 0 | 22 of 23 / 5 of 6 | passes, but layers not the chosen ones |

On Kaggle's CPU (AMD EPYC 7B12, no VNNI), the same command and checkpoint (`runs/kaggle-t13-mmbs-cpu`, kernel `t13-mmbs-cpu`):

| File | Size | dev-B same state | dev-B drop | dev-B found (lost / won) | dev-A same state | dev-A drop | gen-dev number picks changed (of 292) | Rule |
|---|---|---|---|---|---|---|---|---|
| **fp32, trimmed int8 table (ships)** | 172 MB | 99.96% | -0.0012 | 138 (0 / 1) | 99.89% | -0.0012 | 0 | pass |
| mixed int8 (`mlp.Wo`, `mlp.Wi` in fp32), trimmed table | 140 MB | 98.60% | +0.0216 | 138 (5 / 6) | 98.94% | +0.0177 | 0 | fail |
| mixed int8 (same), trimmed int8 table | 133 MB | 98.60% | +0.0269 | 136 (6 / 5) | 98.68% | +0.0314 | 0 | fail |
| mixed int8 (`mlp.Wo` in fp32), trimmed table | 82 MB | 96.52% | +0.0780 | 114 (28 / 5) | 96.85% | +0.0470 | 8 | fail |
| mixed int8 (`mlp.Wo` in fp32), trimmed int8 table | 75 MB | 96.40% | +0.0800 | 113 (30 / 6) | 96.63% | +0.0485 | 7 | fail |

**Verdict: the 172 MB file** (encoder in fp32, trimmed int8 token table), 562 -> 172 MB. It passes on both CPUs with the same scores
on both, and changes 1 of 2,641 dev-B cells. Every file with int8 in the encoder fails on Kaggle's CPU.

- **Why not the 133 MB file.** On the laptop alone the rule picks it. But the file is meant for slow and older CPUs, and on one
  without VNNI the same file loses 0.027 macro-F1. The likely cause is the known overflow of int8 sums on x86 CPUs without VNNI;
  the cause itself was not tested. "Lossless" is therefore read as: on every CPU we measured. This reading was chosen after seeing
  the Kaggle result (`docs/decisions.md`).
- **The 75 MB file** passes on the laptop and fails by far on Kaggle (30 present cells lost), so it is out too.
- **The earlier checkpoint gave the same answer.** On `mmbsnum-s2` (`runs/t12-onnx/mmbsnum-s2-run2`, laptop) every int8 file changed 1
  to 3 number picks, and this 172 MB file was the smallest that passed.
- **Trimmed token table, made without any real call.** It keeps 5,612 of 256,000 tokens: those in the checkpoint's own training and
  development text (synthetic and generated calls) and the special tokens. A token outside the list is read as the unknown token:
  220 of the 82,419 tokens of the real dev calls (0.27%). The dev scores above include that cost.
- **The number head is in the file** without phrase positions: the file gives one score per token and the reader averages them over the
  phrase, which is the same calculation because the head is linear. An app still has to find the number phrases
  (`numbers.located`) and their tokens itself; that code exists in Python only.
- **Number picks on real calls** have no labels. The 172 MB file changes 0 of 460 on dev-B and 2 of 476 on dev-A.
- **Not tried:** int8 with a reduced range, which is the usual way around the overflow, and the int8 files' answers on a phone (ARM).
  Either could make a smaller file possible. Nor were the 172 MB file's answers checked on a phone.

One command (693 seconds, 12 minutes, on this laptop, AMD Ryzen 7 250). It exports, builds, scores, applies the rule, writes the `.ort` file and checks it
against the `.onnx` file (identical here). It takes training files and their checksums from the checkpoint's manifest.

```
PYTHONPATH=src python experiments/export_mobile.py <checkpoint> <new folder> --data <folder with real/>
```

Environment: Python 3.12, torch 2.15.0, transformers 5.27.1, onnx 1.23.2, onnxruntime 1.32.0, onnxscript, scipy, jsonschema, pyyaml.
The script sees one CPU only: its "ship" line on the laptop says 133 MB.
Run folder (not in git): `runs/t12-onnx/mmbsfin-s1` (`verdict.json`, `rows/`).

### Rehearsal on T22's mmBERT-small seed 0 (no number head)

**Not the final model**; kept because it tried more variants. Its token table still included the real dev tokens, so it shows no cost
for unseen words. The script version with every variant is commit `87dc6f0`.

Rule fixed in issue #12 before any run: lossless = dev-B macro-F1 drop <= 0.005, >= 99.5% of cells keep their state, and
number answers on gen-dev unchanged; ship the smallest lossless variant. This checkpoint has no number head, so the third
part **cannot be checked yet**. Reference: PyTorch fp32 on the same laptop (dev-B macro-F1 0.809, as on Kaggle). Vote key.
"Lost / won" = present cells the variant stops finding / newly finds (fp32 finds 140 of 195 on dev-B, 152 of 181 on dev-A).

| Variant | Size | dev-B same state | dev-B drop | dev-B found (lost / won) | dev-A same state | dev-A drop | dev-A found (lost / won) | Checkable parts of the rule |
|---|---|---|---|---|---|---|---|---|
| ONNX fp32 | 562 MB | 100% | 0.0000 | 140 (0 / 0) | 100% | 0.0000 | 152 (0 / 0) | pass |
| fp32, trimmed token table | 179 MB | 100% | 0.0000 | 140 (0 / 0) | 100% | 0.0000 | 152 (0 / 0) | pass |
| fp32, trimmed int8 token table | 172 MB | 100% | 0.0000 | 140 (0 / 0) | 99.96% | -0.0009 | 152 (0 / 0) | pass |
| **mixed int8, trimmed token table** | **82 MB** | **99.81%** | **+0.0016** | **141 (0 / 1)** | 99.82% | -0.0071 | 153 (1 / 2) | **pass, smallest** |
| mixed int8, trimmed int8 token table | 75 MB | 99.77% | +0.0111 | 140 (0 / 0) | 99.89% | -0.0069 | 152 (1 / 1) | fail (drop) |
| mixed int8, full int8 token table (no trimming) | 171 MB | 99.77% | +0.0111 | 140 (0 / 0) | not run | not run | not run | fail (drop) |
| static mixed int8, trimmed int8 token table | 75 MB | 99.58% | +0.0238 | 141 (1 / 2) | 99.96% | +0.0009 | 152 (0 / 0) | fail (drop) |
| dynamic int8, trimmed token table | 53 MB | 98.79% | +0.0466 | 132 (9 / 1) | 99.34% | -0.0292 | 149 (7 / 4) | fail |
| dynamic int8, trimmed int8 token table | 46 MB | 98.67% | +0.0443 | 132 (10 / 2) | 99.16% | -0.0422 | 148 (9 / 5) | fail |
| static int8, trimmed token table | 53 MB | 98.56% | +0.0649 | 127 (15 / 2) | 98.94% | +0.0774 | 137 (18 / 3) | fail |
| static int8, trimmed int8 token table | 46 MB | 98.45% | +0.0656 | 127 (15 / 2) | 98.98% | +0.0742 | 139 (16 / 3) | fail |

**Verdict on this checkpoint:** mixed int8 with the trimmed fp32 token table is the smallest variant that passes the two
parts that can be checked: 562 MB to 82 MB. A second build from scratch gave the same
probabilities on dev-B. The margin is thin: it changes 5 of 2,641 dev-B cells and the 75 MB version,
which fails, changes 6. Macro-F1 averages over rare findings, so one cell can move it by about 0.01. Expect the order of
these two to change on the final checkpoint.

- **Mixed** = dynamic int8 on every MatMul except the 22 `mlp.Wo` layers. Chosen on 166 generated development calls only
  (3,818 cells), by a rule written in the script before the run (>= 99.9% same state, else the mix that keeps most). No mix
  reached 99.9%. Same state with the trimmed int8 table, by layer left in fp32: `mlp.Wo` 99.87% (chosen), `mlp.Wo` +
  `mlp.Wi` 99.84%, `mlp.Wi` 98.82%, `attn.Wo` 98.43%, `Wqkv` 98.48%, none 98.72%.
- **Static** ranges come from 100 generated training calls (min-max). Worse than dynamic here; a likely reason (not
  tested) is that one range per layer, stretched by outliers, leaves few steps for ordinary values.
- The `.ort` file gives exactly the same dev-B probabilities as the `.onnx` file on this laptop.

## T13: speed on ordinary CPUs (mmBERT-small)

Two checkpoints of the same size and shape: the final model `mmbsfin-s1`, then the rehearsal's T22 seed 0 for the other versions. Laptop: AMD Ryzen 7 250, 8 cores / 16 threads, 16 GB, Windows 11, normal use
(the live page was open with a reader in memory, idle unless someone sends a call). Text: 20 generated development calls joined and cut to the token
lengths of the real dev-B calls (117 to 1,024), no real call text. "Per caregiver turn" is one pass over the call so far, for
each of the 98 caregiver turns; that is what a live page waits for. Each number is the median (or p95) over calls or turns
of the median of 3 repeats, after a warm-up, in a new process per row. Spread = slowest / fastest repeat.

`mmbsfin-s1`, the file that ships and the 133 MB int8 file (`runs/t13-speed/mmbsfin-s1.jsonl`; the int8 file as `.ort`, 134 MB, the other as `.onnx`):

| File | Size | Threads | Per caregiver turn, median / p95 | Per whole call, median / p95 | Load | Peak memory | Repeat spread (turn / call) |
|---|---|---|---|---|---|---|---|
| mixed int8 (`mlp.Wo`, `mlp.Wi` in fp32), trimmed int8 table | 134 MB | 1 | 252 / 1,177 ms | 368 / 1,623 ms | 0.5 s | 339 MB | 1.03 / 1.03 |
| mixed int8 (`mlp.Wo`, `mlp.Wi` in fp32), trimmed int8 table | 134 MB | 2 | 146 / 680 ms | 234 / 1,011 ms | 0.5 s | 339 MB | 1.05 / 1.04 |
| mixed int8 (`mlp.Wo`, `mlp.Wi` in fp32), trimmed int8 table | 134 MB | 4 | 105 / 521 ms | 164 / 652 ms | 0.5 s | 339 MB | 1.02 / 1.01 |
| mixed int8 (`mlp.Wo`, `mlp.Wi` in fp32), trimmed int8 table | 134 MB | 8 | 81 / 399 ms | 128 / 612 ms | 0.5 s | 340 MB | 1.03 / 1.06 |
| mixed int8 (`mlp.Wo`, `mlp.Wi` in fp32), trimmed int8 table | 134 MB | 16 | 89 / 447 ms | 118 / 584 ms | 0.4 s | 341 MB | 1.20 / 1.02 |
| **fp32, trimmed int8 table (ships)** | 172 MB | 1 | 264 / 1,194 ms | 378 / 1,516 ms | 0.6 s | 363 MB | 1.03 / 1.02 |
| **fp32, trimmed int8 table (ships)** | 172 MB | 2 | 174 / 757 ms | 274 / 1,108 ms | 0.6 s | 364 MB | 1.16 / 1.07 |
| **fp32, trimmed int8 table (ships)** | 172 MB | 4 | 144 / 679 ms | 206 / 869 ms | 0.5 s | 364 MB | 1.11 / 1.03 |
| **fp32, trimmed int8 table (ships)** | 172 MB | 8 | 96 / 439 ms | 142 / 600 ms | 0.6 s | 365 MB | 1.04 / 1.02 |
| **fp32, trimmed int8 table (ships)** | 172 MB | 16 | 91 / 400 ms | 123 / 536 ms | 0.6 s | 367 MB | 1.14 / 1.16 |

The same model on Kaggle's CPU (AMD EPYC 7B12, 2 cores / 4 threads, 32 GB; `runs/kaggle-t13-mmbs-cpu`):

| Version | Size | Threads | Per caregiver turn, median / p95 | Per whole call, median / p95 | Load | Peak memory | Repeat spread (turn / call) |
|---|---|---|---|---|---|---|---|
| PyTorch fp32 | 562 MB | 1 | 318 / 1,314 ms | 452 / 1,624 ms | 11.5 s | 2,451 MB | 1.06 / 1.00 |
| PyTorch fp32 | 562 MB | 2 | 206 / 734 ms | 289 / 894 ms | 13.7 s | 2,516 MB | 1.00 / 1.00 |
| PyTorch fp32 | 562 MB | 4 | 223 / 829 ms | 313 / 1,005 ms | 11.4 s | 2,447 MB | 1.01 / 1.02 |
| ONNX fp32 | 562 MB | 1 | 288 / 1,298 ms | 421 / 1,721 ms | 1.3 s | 1,036 MB | 1.00 / 1.23 |
| ONNX fp32 | 562 MB | 2 | 179 / 704 ms | 223 / 899 ms | 1.4 s | 1,036 MB | 1.16 / 1.31 |
| ONNX fp32 | 562 MB | 4 | 177 / 745 ms | 255 / 967 ms | 2.2 s | 1,038 MB | 1.01 / 1.01 |
| **fp32, trimmed int8 table (ships)** | 172 MB | 1 | 290 / 1,298 ms | 417 / 1,639 ms | 0.5 s | 535 MB | 1.00 / 1.00 |
| **fp32, trimmed int8 table (ships)** | 172 MB | 2 | 171 / 704 ms | 249 / 896 ms | 0.5 s | 526 MB | 1.01 / 1.01 |
| **fp32, trimmed int8 table (ships)** | 172 MB | 4 | 173 / 743 ms | 245 / 982 ms | 0.5 s | 529 MB | 1.02 / 1.00 |

Rehearsal, T22 seed 0 (`runs/t13-speed/laptop.jsonl`):

| Version | Size | Threads | Per caregiver turn, median / p95 | Per whole call, median / p95 | Load | Peak memory | Repeat spread (turn / call) |
|---|---|---|---|---|---|---|---|
| PyTorch fp32 | 562 MB | 1 | 429 / 1,964 ms | 614 / 2,404 ms | 47.5 s | 1,556 MB | 1.03 / 1.01 |
| PyTorch fp32 | 562 MB | 2 | 360 / 1,434 ms | 459 / 1,672 ms | 14.1 s | 1,556 MB | 1.03 / 1.04 |
| PyTorch fp32 | 562 MB | 4 | 277 / 1,095 ms | 339 / 1,121 ms | 16.8 s | 1,556 MB | 1.04 / 1.09 |
| PyTorch fp32 | 562 MB | 8 | 152 / 556 ms | 211 / 711 ms | 15.4 s | 1,558 MB | 1.02 / 1.01 |
| PyTorch fp32 | 562 MB | 16 | 124 / 442 ms | 164 / 590 ms | 11.6 s | 1,560 MB | 1.02 / 1.01 |
| ONNX fp32 | 562 MB | 1 | 349 / 1,584 ms | 513 / 2,040 ms | 1.4 s | 1,023 MB | 1.00 / 1.01 |
| ONNX fp32 | 562 MB | 2 | 204 / 909 ms | 325 / 1,230 ms | 1.4 s | 1,023 MB | 1.06 / 1.11 |
| ONNX fp32 | 562 MB | 4 | 157 / 638 ms | 214 / 890 ms | 1.3 s | 1,024 MB | 1.03 / 1.02 |
| ONNX fp32 | 562 MB | 8 | 110 / 510 ms | 169 / 717 ms | 1.4 s | 1,025 MB | 1.00 / 1.02 |
| ONNX fp32 | 562 MB | 16 | 91 / 422 ms | 136 / 560 ms | 1.2 s | 1,026 MB | 1.05 / 1.19 |
| ONNX fp32, trimmed table | 179 MB | 1 | 368 / 1,624 ms | 524 / 2,116 ms | 0.7 s | 371 MB | 1.03 / 1.06 |
| ONNX fp32, trimmed table | 179 MB | 2 | 232 / 1,020 ms | 326 / 1,228 ms | 0.6 s | 372 MB | 1.03 / 1.12 |
| ONNX fp32, trimmed table | 179 MB | 4 | 184 / 833 ms | 267 / 1,072 ms | 0.6 s | 373 MB | 1.02 / 1.03 |
| ONNX fp32, trimmed table | 179 MB | 8 | 118 / 522 ms | 170 / 748 ms | 0.6 s | 374 MB | 1.02 / 1.01 |
| ONNX fp32, trimmed table | 179 MB | 16 | 136 / 520 ms | 179 / 764 ms | 0.7 s | 375 MB | 1.18 / 1.14 |
| **mixed int8, trimmed table (.ort)** | 82 MB | 1 | 192 / 1,036 ms | 300 / 1,389 ms | 0.4 s | 291 MB | 1.03 / 1.11 |
| **mixed int8, trimmed table (.ort)** | 82 MB | 2 | 138 / 712 ms | 236 / 978 ms | 0.8 s | 295 MB | 1.03 / 1.03 |
| **mixed int8, trimmed table (.ort)** | 82 MB | 4 | 102 / 505 ms | 149 / 657 ms | 0.5 s | 293 MB | 1.02 / 1.08 |
| **mixed int8, trimmed table (.ort)** | 82 MB | 8 | 84 / 370 ms | 116 / 542 ms | 0.5 s | 294 MB | 1.06 / 1.03 |
| **mixed int8, trimmed table (.ort)** | 82 MB | 16 | 76 / 339 ms | 100 / 534 ms | 0.4 s | 295 MB | 1.15 / 1.03 |
| dynamic int8 (fails accuracy) | 46 MB | 1 | 150 / 882 ms | 236 / 1,214 ms | 0.5 s | 257 MB | 1.02 / 1.02 |
| dynamic int8 (fails accuracy) | 46 MB | 2 | 93 / 524 ms | 145 / 699 ms | 0.5 s | 256 MB | 1.01 / 1.02 |
| dynamic int8 (fails accuracy) | 46 MB | 4 | 80 / 420 ms | 113 / 537 ms | 0.4 s | 258 MB | 1.03 / 1.09 |
| dynamic int8 (fails accuracy) | 46 MB | 8 | 66 / 333 ms | 96 / 495 ms | 0.4 s | 260 MB | 1.01 / 1.01 |
| dynamic int8 (fails accuracy) | 46 MB | 16 | 65 / 327 ms | 85 / 487 ms | 0.4 s | 261 MB | 1.15 / 1.10 |

- **Target of <= 1 s per caregiver turn, with the 172 MB file that ships:** met at the median on one thread on both machines (0.26 s
  laptop, 0.29 s Kaggle), and at p95 from two threads (0.76 s and 0.70 s; 1.19 s and 1.30 s on one). The slow turns are the late
  ones in the longest calls.
- **What int8 would save on the laptop:** almost nothing on one thread (252 against 264 ms), about a quarter of the time on four (105 against 144 ms).
- **Absolute times depend on what else the laptop does.** The same two kinds of file from the earlier checkpoint `mmbsnum-s2`, timed
  some hours before, took up to twice as long (133 MB: 370 / 1,728 ms per turn on one thread; `runs/t13-speed/mmbsnum-s2.jsonl`),
  although the model has the same size and its repeats agreed. Compare rows inside one table, not between tables.
- The shipped file needs about a quarter of PyTorch's memory on the laptop and a fifth on Kaggle. 8 threads (the physical cores) was the fastest
  steady setting on the laptop, 2 (also the physical cores) on Kaggle.
- In the rehearsal, 16 threads was fastest in the calmer runs but unstable: four of its five rows have a spread near or above 1.15 even after a
  second run. 8 threads (the physical cores) was steady. Rows with a spread above 1.15 were run twice; the table keeps the
  calmer run of each (smaller worst spread). Spread cannot show a load that lasts for the whole row: the second PyTorch run at
  2 threads was about 20% slower than the first although its repeats agreed.
- PyTorch load time includes reading the base model from the Hugging Face cache and importing the libraries.
- Kaggle job: `experiments/kaggle_jobs/issue12_cpu.json` (`"gpu": false`, so it uses no GPU quota).

Command: `python experiments/cpu_speed.py <checkpoint> <results.jsonl> <files> [torch] --threads 1 2 4 8 16`.

### Phone: Samsung Galaxy A34 (measured 17 Dec 2026)

The shipped 172 MB file of `mmbsfin-s1`, on Android 16 with 8 GB of memory, in the Termux app with ONNX Runtime 1.32.0, on battery, same
generated text and repeats as above. Chip: MediaTek Dimensity 1080, 2 Cortex-A78 cores at 2.6 GHz and 6 Cortex-A55 at 2.0 GHz
([GSMArena](https://www.gsmarena.com/samsung_galaxy_a34-12074.php)).

| Threads | Per caregiver turn, median / p95 | Per whole call, median / p95 | Load | Peak memory | Repeat spread (turn / call) |
|---|---|---|---|---|---|
| 1 | 842 / 3,873 ms | 1,125 / 4,425 ms | 1.1 s | 410 MB | 1.03 / 1.15 |
| 2 | 571 / 2,500 ms | 797 / 3,026 ms | 0.9 s | 409 MB | 1.05 / 1.14 |
| 4 | 645 / 2,653 ms | 965 / 3,326 ms | 1.2 s | 409 MB | 1.00 / 1.01 |
| 8 | 563 / 2,671 ms | 826 / 3,105 ms | 1.1 s | 410 MB | 1.05 / 1.01 |

- **The target of <= 1 s per caregiver turn is met for the typical turn (0.57 s on two threads) and missed at p95 (2.5 s).** The slow turns
  are the late ones in the longest calls. Every turn reads the whole call again, up to 1,024 tokens.
- **Use 2 threads.** The phone has two fast cores: 4 and 8 threads are not clearly faster.
- About 3 times slower than the laptop on the same number of threads, with about the same memory (410 MB).
- One run on one phone. Not checked: whether the answers on the phone equal the laptop's, an app outside Termux, heat or battery
  use over a long session, and cheaper phones.

Numbers: `runs/t13-speed/phone-a34.jsonl`, typed from screenshots of the phone. To repeat: copy `experiments/cpu_speed.py`, the `.ort` file and
the token file (`<results>.texts.json` of a laptop run, renamed `phone.texts.json`) to one folder in the phone's Download folder. In Termux
(from F-Droid), about 1.5 GB free:

```
termux-setup-storage
apt update
apt install -y libc++ python-onnxruntime
cd ~/storage/downloads/<folder>
python cpu_speed.py - phone.jsonl fp32-trim8.ort --threads 1 2 4 8
```

If `apt` reports "404", the mirror is out of date: put `deb https://packages.termux.dev/apt/termux-main stable main` in
`$PREFIX/etc/apt/sources.list`. If it cannot open `archives/partial`, run `mkdir -p ~/../../cache/apt/archives/partial`.

## T24: why the offline recogniser costs accuracy, and its error rate (dev sets)

Dev-A and dev-B only; no test call read. Two questions from issue #17: what goes wrong when a reader gets the offline
recogniser's text (T2), and how far that text is from a better transcript.

### T24 error analysis: is the word lost, or does the model miss it?

Every finding that is present, read correctly on the clean transcript and missed on the recogniser's text gets one
category. **Lost:** a cue word of the finding (`configs/bangla.yaml`) is in the clean transcript but not in the
recogniser's text. **Model:** a cue word is in the recogniser's text, but the reader missed the finding. **Unclear:** no
listed cue word in either. **Asked only:** in the clean transcript the cue word is only in the health worker's turns, so
the finding depends on who speaks, which the recogniser's text cannot show (it has no speakers).

**mmBERT-small (the final model)**

Seeds 0, 1 and 2 of the C8 control (`runs/kaggle-c8-mmbs`), probabilities averaged. Runs:
`runs/kaggle-t24-mmbs-asr/runs/bench/t24-mmbs-s{0,1,2}--real-dev-{a,b}` (job file `experiments/kaggle_jobs/issue17_mmbs.json`).
Output: `runs/t24/asr_errors_mmbs.md`. Command: `python experiments/asr_errors.py runs/kaggle-t24-mmbs-asr/runs/bench --per-finding bert`.
These seeds score 0.807 on clean dev-B, against 0.823 for T22's seeds of the same recipe; issue #27 looks into that gap.
The comparison here is within the same seeds, clean against recogniser text.

3-LLM vote key:

| Set | Reader | Clean F1 | Recogniser F1 | Difference [95% CI] | Missed-present, clean | Missed-present, recogniser |
|---|---|---|---|---|---|---|
| dev-A | mmbert-small | 0.685 | 0.676 | -0.009 [-0.056, +0.062] | 35/181 | 61/181 |
| dev-B | mmbert-small | 0.807 | 0.758 | -0.049 [-0.101, -0.004] | 51/195 | 77/195 |

| Set | Reader | Newly missed | lost | model | unclear | asked only | Calls affected | Newly found |
|---|---|---|---|---|---|---|---|---|
| dev-A | mmbert-small | 30 | 24 | 6 | 0 | 4 | 26 | 4 |
| dev-B | mmbert-small | 29 | 20 | 7 | 2 | 10 | 25 | 3 |

mmBERT-small, dev-A + dev-B, newly missed per finding:

| Finding | lost | model | unclear | total |
|---|---|---|---|---|
| fever | 22 | 5 | 1 | 28 |
| cough | 12 | 4 | 0 | 16 |
| runny_nose | 7 | 0 | 0 | 7 |
| rash | 0 | 2 | 0 | 2 |
| abdominal_pain | 0 | 1 | 0 | 1 |
| breathing_difficulty | 1 | 0 | 0 | 1 |
| convulsions | 0 | 1 | 0 | 1 |
| persistent_vomiting | 1 | 0 | 0 | 1 |
| red_eyes | 1 | 0 | 0 | 1 |
| unable_to_drink_or_breastfeed | 0 | 0 | 1 | 1 |

Opus key:

| Set | Reader | Clean F1 | Recogniser F1 | Difference [95% CI] | Missed-present, clean | Missed-present, recogniser |
|---|---|---|---|---|---|---|
| dev-A | mmbert-small | 0.660 | 0.654 | -0.007 [-0.046, +0.052] | 22/145 | 43/145 |
| dev-B | mmbert-small | 0.809 | 0.744 | -0.065 [-0.127, -0.014] | 31/162 | 51/162 |

| Set | Reader | Newly missed | lost | model | unclear | asked only | Calls affected | Newly found |
|---|---|---|---|---|---|---|---|---|
| dev-A | mmbert-small | 25 | 21 | 4 | 0 | 2 | 21 | 4 |
| dev-B | mmbert-small | 24 | 18 | 4 | 2 | 7 | 21 | 4 |

mmBERT-small, dev-A + dev-B, newly missed per finding:

| Finding | lost | model | unclear | total |
|---|---|---|---|---|
| fever | 20 | 3 | 1 | 24 |
| cough | 8 | 3 | 0 | 11 |
| runny_nose | 8 | 0 | 1 | 9 |
| breathing_difficulty | 1 | 0 | 0 | 1 |
| convulsions | 0 | 1 | 0 | 1 |
| persistent_vomiting | 1 | 0 | 0 | 1 |
| rash | 0 | 1 | 0 | 1 |
| red_eyes | 1 | 0 | 0 | 1 |

**Reading.** On the vote key, dev-B macro-F1 falls from 0.807 to 0.758 (-0.049 [-0.101, -0.004]) on the recogniser's text;
on dev-A the change is within noise. Of the 59 newly missed findings, the recogniser lost 44, the model missed 13, and 2 are
unclear (Opus key: 39, 8 and 2 of 49). Fever, cough and runny nose make up 51 of the 59. Knowing who speaks matters for at
most 14. This is the same picture as for Laya r3n below.

**Laya r3n and the lexical baseline**

Laya r3n, seeds 0 and 1 averaged, with the lexical baseline. Runs: `runs/kaggle-t24-asr-errors/runs/bench/t24-r3n-s{0,1}--real-dev-{a,b}`
(job file `experiments/kaggle_jobs/issue17_asr_errors.json`). Output: `runs/t24/asr_errors_r3n.md`. Macro-F1, 2,000 call resamples. Command:
`python experiments/asr_errors.py runs/kaggle-t24-asr-errors/runs/bench --per-finding laya-ft`.

**3-LLM vote key**

| Set | Reader | Clean F1 | Recogniser F1 | Difference [95% CI] | Missed-present, clean | Missed-present, recogniser |
|---|---|---|---|---|---|---|
| dev-A | laya-ft | 0.676 | 0.687 | +0.011 [-0.089, +0.151] | 38/181 | 72/181 |
| dev-A | laya-ft-smart | 0.692 | 0.638 | -0.054 [-0.118, +0.010] | 27/181 | 67/181 |
| dev-A | lexical | 0.650 | 0.598 | -0.053 [-0.090, -0.022] | 37/181 | 72/181 |
| dev-B | laya-ft | 0.810 | 0.735 | -0.075 [-0.135, -0.017] | 53/195 | 78/195 |
| dev-B | laya-ft-smart | 0.777 | 0.692 | -0.085 [-0.169, +0.000] | 63/195 | 72/195 |
| dev-B | lexical | 0.745 | 0.643 | -0.102 [-0.176, -0.020] | 74/195 | 75/195 |

| Set | Reader | Newly missed | lost | model | unclear | asked only | Calls affected | Newly found |
|---|---|---|---|---|---|---|---|---|
| dev-A | laya-ft | 37 | 28 | 8 | 1 | 4 | 34 | 3 |
| dev-A | laya-ft-smart | 44 | 38 | 5 | 1 | 3 | 33 | 4 |
| dev-A | lexical | 40 | 35 | 4 | 1 | 0 | 31 | 5 |
| dev-B | laya-ft | 32 | 20 | 11 | 1 | 11 | 29 | 7 |
| dev-B | laya-ft-smart | 29 | 26 | 3 | 0 | 1 | 23 | 20 |
| dev-B | lexical | 29 | 25 | 4 | 0 | 0 | 24 | 28 |

Laya r3n (`laya-ft`), dev-A + dev-B, newly missed per finding:

| Finding | lost | model | unclear | total |
|---|---|---|---|---|
| fever | 25 | 9 | 0 | 34 |
| cough | 10 | 3 | 0 | 13 |
| runny_nose | 9 | 1 | 0 | 10 |
| abdominal_pain | 1 | 2 | 1 | 4 |
| rash | 0 | 3 | 0 | 3 |
| bleeding | 1 | 0 | 0 | 1 |
| convulsions | 0 | 1 | 0 | 1 |
| persistent_vomiting | 1 | 0 | 0 | 1 |
| red_eyes | 1 | 0 | 0 | 1 |
| unable_to_drink_or_breastfeed | 0 | 0 | 1 | 1 |

**Opus key**

| Set | Reader | Clean F1 | Recogniser F1 | Difference [95% CI] | Missed-present, clean | Missed-present, recogniser |
|---|---|---|---|---|---|---|
| dev-A | laya-ft | 0.657 | 0.674 | +0.016 [-0.076, +0.143] | 22/145 | 49/145 |
| dev-A | laya-ft-smart | 0.655 | 0.618 | -0.037 [-0.091, +0.020] | 20/145 | 49/145 |
| dev-A | lexical | 0.621 | 0.582 | -0.039 [-0.073, -0.007] | 28/145 | 54/145 |
| dev-B | laya-ft | 0.801 | 0.723 | -0.077 [-0.147, -0.018] | 27/162 | 51/162 |
| dev-B | laya-ft-smart | 0.782 | 0.665 | -0.117 [-0.195, -0.036] | 35/162 | 50/162 |
| dev-B | lexical | 0.749 | 0.647 | -0.102 [-0.172, -0.020] | 46/162 | 52/162 |

| Set | Reader | Newly missed | lost | model | unclear | asked only | Calls affected | Newly found |
|---|---|---|---|---|---|---|---|---|
| dev-A | laya-ft | 30 | 23 | 7 | 0 | 3 | 28 | 3 |
| dev-A | laya-ft-smart | 33 | 28 | 5 | 0 | 1 | 26 | 4 |
| dev-A | lexical | 31 | 27 | 4 | 0 | 0 | 25 | 5 |
| dev-B | laya-ft | 29 | 20 | 9 | 0 | 8 | 27 | 5 |
| dev-B | laya-ft-smart | 27 | 23 | 4 | 0 | 1 | 23 | 12 |
| dev-B | lexical | 26 | 22 | 4 | 0 | 0 | 23 | 20 |

**Reading.** With Laya r3n on the vote key, 48 of the 69 newly missed findings were lost by the recogniser, 19 are model
misses and 2 are unclear (Opus key: 43, 16 and 0 of 59). Fever, cough and runny nose make up 57 of the 69. So the first
fix to try is a better recogniser (issue #18). Training on recogniser-like text and sound-alike spellings (issue #19) can
help with the model misses, and with lost words only where the garbled form is still recognisable. Knowing who speaks
matters for at most 15 of the 69. Limits: the category rests on our cue-word list, and a cue word elsewhere in the call
counts as "model" even if the decisive mention was garbled.

### T24 recogniser error rate against a second machine transcript

> **Correction (16 Dec, issue #18).** The 0.550 below is too high for the recogniser itself. The dataset's saved
> recogniser text covers more than the call: its audio was cut with 2 s added on each side and starts earlier, so it holds
> 1.15 times the reference words. The same recogniser, run on exactly the call's audio, differs from the Azure reference on
> **0.401** [0.378, 0.428] of the words (Bangladesh 0.364, Kolkata 0.458; `runs/t24/asr/current-rerun/`, command
> `python experiments/asr_reference.py wer current-rerun`). The "our recogniser" rows below, the error analysis above and
> T2's test result all used the saved text. The comparison of recognisers uses the call's own audio:
> [T24 recognisers](#t24-recognisers-which-offline-speech-recogniser-keeps-the-symptoms-dev-sets).

The reference is Azure Speech fast transcription (`bn-BD` for the 120 Bangladesh calls, `bn-IN` for the 120 Kolkata calls;
API version 2025-10-15) on member C's own Azure resource, under gate G1b. **It is a machine transcript, not a human one,
and not an LLM** (Azure's LLM speech is not offered in the regions open to the subscription). These are therefore
disagreement rates, not true error rates. 240 calls, 3.43 audio hours, $1.23 at $0.36 per hour. Transcripts:
`runs/t24/llm_ref/`; table: `runs/t24/wer.md`; command: `python experiments/asr_reference.py wer`. 95% CI: 2,000 call resamples.

| Calls | Transcript | Reference | n | Reference words | WER (pooled) [95% CI] | WER per call, median [IQR] |
|---|---|---|---|---|---|---|
| all dev | our recogniser | Azure reference | 240 | 27056 | 0.550 [0.514, 0.588] | 0.594 [0.463, 0.804] |
| all dev | dataset transcript | Azure reference | 240 | 27056 | 0.381 [0.351, 0.415] | 0.344 [0.276, 0.448] |
| all dev | our recogniser | dataset transcript | 240 | 27166 | 0.564 [0.519, 0.613] | 0.616 [0.480, 0.787] |
| Bangladesh | our recogniser | Azure reference | 120 | 16221 | 0.501 [0.462, 0.544] | 0.546 [0.448, 0.707] |
| Bangladesh | dataset transcript | Azure reference | 120 | 16221 | 0.362 [0.325, 0.406] | 0.333 [0.272, 0.416] |
| Bangladesh | our recogniser | dataset transcript | 120 | 15771 | 0.549 [0.491, 0.623] | 0.604 [0.468, 0.776] |
| Kolkata | our recogniser | Azure reference | 120 | 10835 | 0.622 [0.559, 0.688] | 0.623 [0.484, 0.860] |
| Kolkata | dataset transcript | Azure reference | 120 | 10835 | 0.410 [0.365, 0.464] | 0.367 [0.287, 0.502] |
| Kolkata | our recogniser | dataset transcript | 120 | 11395 | 0.584 [0.524, 0.639] | 0.634 [0.485, 0.796] |

Against the Azure reference, the recogniser differs on 0.550 of the words and the dataset's own transcript on 0.381, so the
recogniser is the further of the two. Its rate is higher on Kolkata calls (0.622) than on Bangladesh calls (0.501).

**T2's word error rate is too low.** T2 split text with `\w+`, which does not match Bangla vowel signs or the hasanta, so one
word becomes several pieces and the matching pieces lower the rate. On these dev calls T2's splitting gives 0.458 against
the dataset transcript, where whole words give 0.564. T2's 0.557 on the test calls has the same fault. It was not
recomputed, because that needs the test calls. T2's F1 results do not use this splitting. With T2's splitting:

| Calls | Transcript | Reference | n | Reference words | WER (pooled) [95% CI] | WER per call, median [IQR] |
|---|---|---|---|---|---|---|
| all dev | our recogniser | Azure reference | 240 | 53775 | 0.446 [0.409, 0.484] | 0.491 [0.372, 0.675] |
| all dev | dataset transcript | Azure reference | 240 | 53775 | 0.301 [0.270, 0.336] | 0.263 [0.208, 0.365] |
| all dev | our recogniser | dataset transcript | 240 | 55528 | 0.458 [0.415, 0.504] | 0.520 [0.376, 0.667] |

### T24 training text: generated calls as the recogniser would write them

Issue #19. Generated calls only; no real call is used. Every turn of 1,335 calls from pools v1 to v3 (all that are in Bengali
script; the 291 Banglish calls are left out because the voices read Bengali script) was read aloud by a synthetic voice and
written down by our recogniser. Labels stay those of the source call. File: `data/train_bn/pool_asrtts.jsonl` (1,198 train,
137 dev), manifest `data/train_bn/manifest_asrtts.json`.

- **Voices:** `sulabhkatiyar/indic-tiny-tts-bengali` (CC-BY-4.0), one voice for the health worker and the other for the caller.
- **Channel:** phone band for the caller, wider band for the health worker, other synthetic voices talking behind.
- **Choice of noise level, fixed before the pilot:** the level whose word error rate is nearest the real one, 0.401 (the same
  recogniser on the dev calls' own audio, against the Azure transcript; `runs/t24/asr/current-rerun/`). Pilot, 60 calls:

| Background voices, dB | none | 10 | 5 | 0 | -5 |
|---|---|---|---|---|---|
| Word error rate | 0.162 | 0.249 | **0.354** | 0.508 | 0.652 |

- **Full run at 5 dB: word error rate 0.375 [0.368, 0.383]** over 211,454 words, a little below the real 0.401. The two are
  not measured the same way: here the reference is the exact text read aloud, there it is another machine transcript.
- **Limit:** where the recogniser destroyed the symptom word, the label has no support left in the text. The copies are kept as
  they are; issue #27 decides whether this file helps.

**Sound-alike spellings: none added.** Aligning the source and recognised words gives 11 spellings of 6 symptom words that
pass the rule (seen at least 3 times, at least half of all their uses, and not another Bangla word). Adding them changes none of
the 5,282 dev-B answers of the lexical layer, so macro-F1 stays 0.643 on the recogniser's text and 0.745 on clean text. The rule
asks for a rise, so they were not added. On the dataset's saved recogniser text they occur 0 times in dev-B and 5 times in
dev-A: real errors rarely repeat one spelling. The rule also had to keep out real words. The recogniser wrote "khichuri" (a
food) for "khichuni" (convulsions), and reading it back would turn a meal into an emergency.

Runs: `runs/kaggle-t24-asr-tts-pilot-v2`, `runs/kaggle-t24-asr-tts`, `runs/bench/t24-spell-before`, `runs/bench/t24-spell-after`.
Kaggle CPU only, $0 and no GPU hours. Commands: `python experiments/asr_tts.py build runs/kaggle-t24-asr-tts 5
data/train_bn/pool_asrtts.jsonl data/train_bn/manifest_asrtts.json`; `python experiments/asr_spellings.py <sample.jsonl>
<pool.jsonl> --write`; `python -m triage bench --readers lexical --set real-dev-b --conditions clean local-asr`.

## T24 recognisers: which offline speech recogniser keeps the symptoms? (dev sets)

Issue #18, gate G1b: the 240 dev calls only, on member C's private Kaggle account; no test call. **This part was written
before any run.**

**Choice rule.** The winner is the recogniser whose text gives mmBERT-small the highest dev-B macro-F1 on the 3-LLM vote
key (the C8 control, seeds 0-2, probabilities averaged; issue #18 said Laya r3n, replaced by the PI's update of 16 Dec).
Word error rate against the Azure reference is reported and does not decide. Speaker labels are kept only if they raise
the winner's dev-B macro-F1 with the paired 95% CI above 0.

| Recogniser | Type | Licence | Why |
|---|---|---|---|
| `kazalbrur/bangla-asr-conformer-120m-dialects` (int8) | Conformer, CTC | Apache-2.0 | the current one; its saved text is used |
| `openai/whisper-large-v3` | Whisper, 1.5B | Apache-2.0 | the usual open reference |
| `OmiKhan/bangla-asr-whisper-medium` | Whisper medium, Bangla fine-tune | Apache-2.0 | a Bangla fine-tune of the same family |
| `ai4bharat/indic-conformer-600m-multilingual` | Conformer, RNN-T | MIT | built for Indian languages; small enough for a laptop |
| `bodhan-ai/indic-transcribe-core` | Conformer encoder + decoder, 1.2B | Indic Open Model License v1.0 | its card reports 4.3 on Bengali, against 9.5 for IndicConformer (its own error measure, not WER) |

Speaker separation: `pyannote/speaker-diarization-community-1` (CC-BY-4.0). An utterance goes to the speaker who overlaps
it most; the speaker with the highest share of question words is the health worker (HW), everyone else the caregiver (CG).

**Same conditions for every new recogniser.** The same utterances, cut by Silero voice detection with the current
recogniser's settings (0.3 s of silence, aim 20 s at most); greedy decoding; language fixed to Bangla; no prompt and no word
list. Script: `experiments/t24_recognisers.py`.

### T24 recognisers: results

**One change from the plan above:** the current recogniser was run again on the call's own audio (`current-rerun`) instead
of using its saved text. The saved text covers more than the call (see the correction in the T24 section), so it would
have been compared on different audio from the others.

Word error rate against the Azure machine transcript, 240 dev calls, whole words [95% CI, 2,000 call resamples]. Text:
`runs/t24/asr/<name>/`. Command: `python experiments/asr_reference.py wer current-rerun whisper-large-v3
whisper-medium-bn indic-conformer indic-transcribe`.

| Recogniser | All dev | Bangladesh | Kolkata | Seconds per audio minute |
|---|---|---|---|---|
| current (int8), call audio | 0.401 [0.378, 0.428] | 0.364 | 0.458 | 6.0 (Kaggle CPU, with loading the audio) |
| Whisper large-v3 | 1.066 [1.000, 1.138] | 1.054 | 1.083 | 15.4 (T4) |
| Whisper medium, Bangla fine-tune | 0.399 [0.371, 0.428] | 0.357 | 0.461 | 4.7 (T4) |
| IndicConformer 600M | 0.425 [0.397, 0.454] | 0.419 | 0.435 | 1.8 (T4) |
| **Indic-Transcribe 1.2B** | **0.313** [0.291, 0.337] | 0.277 | 0.366 | 5.9 (T4) |

Decoding time only, over 12,337 s of audio (`runs/kaggle-t24-recognisers-v1/log.json` to `-v5/log.json`; the current
one: log of Kaggle `t24-current-recogniser`). The current recogniser ran on a processor and the others on a graphics card, so its
time cannot be compared with theirs. Indic-Transcribe was not timed on a processor. Speaker separation adds 2.3 to 2.6 s per audio minute. It found 2 speakers in 194 calls, 1 in 36 and 3 or more in 10.

mmBERT-small on each text, seeds 0-2 averaged; "+ speakers" = turns marked HW / CG. Runs: `runs/kaggle-t24-recogniser-bench`
and `runs/kaggle-t24-recogniser-bench-2` (job files `experiments/kaggle_jobs/issue18_recognisers.json`, `issue18_indic.json`), both
copied into `runs/t24/bench-all`. Command: `python experiments/recogniser_table.py runs/t24/bench-all --ref current-rerun <name> ...`.

**Dev-B (decides), 3-LLM vote key**

| Text | Macro-F1 [95% CI] | Missed present | Minus current [95% CI] |
|---|---|---|---|
| current | 0.767 [0.691, 0.826] | 75/195 | reference |
| **Indic-Transcribe** | **0.792** [0.728, 0.839] | 57/195 | +0.025 [-0.012, +0.068] |
| Indic-Transcribe + speakers | 0.803 [0.736, 0.856] | 57/195 | +0.037 [+0.004, +0.074] |
| IndicConformer | 0.779 [0.712, 0.839] | 75/195 | +0.013 [-0.039, +0.067] |
| IndicConformer + speakers | 0.767 [0.702, 0.824] | 75/195 | +0.000 [-0.054, +0.056] |
| current + speakers | 0.768 [0.693, 0.827] | 74/195 | +0.001 [+0.000, +0.004] |
| Whisper medium, Bangla | 0.740 [0.677, 0.793] | 75/195 | -0.027 [-0.081, +0.028] |
| Whisper medium, Bangla + speakers | 0.730 [0.669, 0.784] | 76/195 | -0.037 [-0.097, +0.023] |
| Whisper large-v3 (same with speakers) | 0.434 [0.387, 0.492] | 169/195 | -0.332 [-0.407, -0.244] |

**Dev-B, Opus key, and dev-A** (macro-F1; difference from the current recogniser)

| Text | Dev-B, Opus key | Dev-A, vote key | Dev-A, Opus key |
|---|---|---|---|
| current | 0.770 | 0.669 | 0.652 |
| **Indic-Transcribe** | 0.788, +0.018 [-0.016, +0.061] | 0.673, +0.005 [-0.026, +0.034] | 0.652, -0.000 [-0.031, +0.027] |
| Indic-Transcribe + speakers | 0.800, +0.029 [-0.001, +0.067] | 0.673, +0.005 [-0.026, +0.034] | 0.652, -0.000 [-0.031, +0.027] |
| IndicConformer | 0.778, +0.008 [-0.044, +0.065] | 0.691, +0.023 [-0.001, +0.067] | 0.671, +0.019 [-0.002, +0.055] |
| IndicConformer + speakers | 0.765, -0.005 [-0.059, +0.054] | 0.690, +0.022 [-0.002, +0.066] | 0.670, +0.018 [-0.004, +0.054] |
| current + speakers | 0.772, +0.001 [+0.000, +0.005] | 0.669, no change | 0.652, no change |
| Whisper medium, Bangla | 0.747, -0.023 [-0.080, +0.039] | 0.646, -0.023 [-0.080, +0.014] | 0.624, -0.028 [-0.076, +0.002] |
| Whisper medium, Bangla + speakers | 0.737, -0.033 [-0.095, +0.035] | 0.638, -0.030 [-0.091, +0.006] | 0.618, -0.034 [-0.086, -0.002] |
| Whisper large-v3 (same with speakers) | 0.424, -0.346 [-0.411, -0.262] | 0.395, -0.274 [-0.418, -0.162] | 0.400, -0.252 [-0.389, -0.148] |

**Winner by the rule: Indic-Transcribe, without speaker labels.** Its text gives the highest dev-B macro-F1 on the vote key
(0.792; current recogniser 0.767) and also on the Opus key.

**Reading**
- **The lead is not proven.** The interval against the current recogniser includes 0 (+0.025 [-0.012, +0.068]), and on dev-A the
  two are level (+0.005 [-0.026, +0.034]).
- **It loses fewer symptoms.** Missed present findings fall from 75 to 57 of 195 on dev-B and from 59 to 38 of 181 on dev-A. Its
  word error rate is also the lowest, 0.313 against 0.401.
- **Speaker labels are not kept.** They raise the winner by +0.012 [+0.000, +0.028], but the lower limit is exactly 0, and the rule
  asks for above 0. The whole gain is two corrected dev-B answers; no dev-A answer changes
  (`runs/kaggle-t24-recogniser-bench-2/table-speakers.md`).
- **It is heavy.** The model is a 4.9 GB download with 1.2 billion parameters; the current one is a 65 MB file that runs on a
  processor. For a phone or a cheap computer the current recogniser stays the practical choice.
- **Licence.** Research use is free, with credit ("Built with Indic-Transcribe-core from Bodhan AI / AI4Bharat"). The licence says
  the model is not designed or validated for medical diagnosis or treatment, and offering it to others as a hosted service can need
  written approval.
- **One setting differs.** The voice detection left 12 of the 1,710 utterances over 30 s (20 s was the aim). Indic-Transcribe repeats
  itself on such clips, so its authors' own helper cuts them at pauses (`long_form.py`). The other models read them whole.

Output: `runs/kaggle-t24-recogniser-bench-2/table.md`. GPU time for the whole issue: 4.0 h, all of its budget.

## T21: the new Laya (0.6.0) and long calls, dev sets

Dev-A and dev-B only (234 calls, 5,375 answers). No test read, no GPU: laptop CPU.

**Does r3n work on the new Laya? Yes.** r3n seed 0 loads on laya 0.6.0 with no change and gives the same state as laya 0.3.11 for every answer. Largest probability shift: dev-A 0.007, dev-B 0.016; macro-F1 drop 0.0000 on both. The rule (at least 99.5% same state, drop at most 0.005) is met. Files: `runs/kaggle-laya-r3n/runs/bench/r3n-s0--real-dev-a|b` against `runs/t21/r3n-s0--laya06--real-dev-a|b` (`experiments/quant_compare.py`).

### Do long calls lose accuracy today? (r3n, 2 seeds averaged, laya 0.3.11, start of a long call cut)

Macro-F1 [95% CI, call bootstrap]. `experiments/long_calls.py`.

| Call length (tokens) | Calls | Vote key | Opus key |
|---|---|---|---|
| over 1,024 | 8 | 0.806 [0.543, 0.934] | 0.824 [0.650, 0.948] |
| 513 to 1,024 | 33 | 0.774 [0.664, 0.849] | 0.734 [0.596, 0.823] |
| over 512 | 41 | 0.784 [0.692, 0.849] | 0.760 [0.645, 0.839] |
| 512 or fewer | 193 | 0.796 [0.728, 0.852] | 0.775 [0.699, 0.840] |
| all | 234 | 0.799 [0.748, 0.845] | 0.779 [0.721, 0.830] |

No loss shows, but 8 calls over the limit are too few to rule one out.

### Long-call settings of laya 0.6.0 against the 1,024-token cut (r3n seed 0)

Only the 22 calls over 700 tokens were read again; shorter calls fit every setting. Difference = setting minus cut, paired call bootstrap. `experiments/laya06_tables.py`, folders `runs/t21/r3n-s0--laya06-2048|8192|long--real-dev-a|b`.

| Mode | Set | Calls | Answers changed | Vote key: F1 cut | Vote key: F1 mode | Vote key: Difference [95% CI] | Opus key: F1 cut | Opus key: F1 mode | Opus key: Difference [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| max_len 2048 | over 1,024 tokens | 8 | 11 of 182 | 0.789 | 0.757 | -0.032 [-0.132, +0.152] | 0.733 | 0.730 | -0.003 [-0.146, +0.247] |
| max_len 2048 | all dev | 234 | 12 of 5375 | 0.771 | 0.770 | -0.001 [-0.010, +0.009] | 0.758 | 0.759 | +0.002 [-0.007, +0.013] |
| max_len 8192 | over 1,024 tokens | 8 | 10 of 182 | 0.789 | 0.770 | -0.019 [-0.099, +0.163] | 0.733 | 0.751 | +0.018 [-0.094, +0.269] |
| max_len 8192 | all dev | 234 | 11 of 5375 | 0.771 | 0.771 | -0.000 [-0.009, +0.010] | 0.758 | 0.760 | +0.003 [-0.007, +0.013] |
| predict_long | over 1,024 tokens | 8 | 13 of 182 | 0.789 | 0.687 | -0.103 [-0.367, +0.044] | 0.733 | 0.729 | -0.004 [-0.301, +0.208] |
| predict_long | all dev | 234 | 19 of 5375 | 0.771 | 0.763 | -0.008 [-0.025, +0.006] | 0.758 | 0.753 | -0.005 [-0.020, +0.008] |

**None of them helps measurably:** every interval includes 0, so the 1,024-token cut stays. They are also slower. On the 7 dev-B calls over 1,024 tokens the median reading took 28.5 s with the cut, 34.4 s with `max_len=2048`, 42.8 s with `max_len=8192` and 88.6 s with `predict_long`. r3n never saw a training call over 277 tokens, so this does not say what long training calls (C5) would give.

### Sending uncertain answers to a person (r3n seed 0)

An answer is uncertain when its highest probability is under the limit (`min_confidence`). The limit for each target share was chosen on dev-A and applied unchanged to dev-B. "Calls": the whole call goes to a person if any of its answers is uncertain.

| Gate on | Target kept (dev-A) | min_confidence | dev-B kept | Vote key: dev-B F1 kept | Vote key: dev-B F1 sent to review | Opus key: dev-B F1 kept | Opus key: dev-B F1 sent to review |
|---|---|---|---|---|---|---|---|
| answers | 100% | 0.000 | 100.0% | 0.777 | none | 0.770 | none |
| answers | 95% | 0.983 | 92.1% | 0.864 | 0.538 | 0.852 | 0.530 |
| answers | 90% | 0.987 | 86.4% | 0.880 | 0.572 | 0.871 | 0.566 |
| answers | 80% | 0.989 | 76.4% | 0.899 | 0.615 | 0.898 | 0.604 |
| answers | 70% | 0.990 | 67.9% | 0.913 | 0.639 | 0.909 | 0.631 |
| answers | 50% | 0.991 | 46.0% | 0.945 | 0.672 | 0.923 | 0.673 |
| calls | 100% | 0.000 | 100.0% | 0.777 | none | 0.770 | none |
| calls | 95% | 0.569 | 91.3% | 0.780 | 0.766 | 0.784 | 0.483 |
| calls | 90% | 0.675 | 83.5% | 0.785 | 0.743 | 0.796 | 0.672 |
| calls | 80% | 0.841 | 65.2% | 0.783 | 0.746 | 0.794 | 0.717 |
| calls | 70% | 0.933 | 46.1% | 0.802 | 0.755 | 0.811 | 0.735 |
| calls | 50% | 0.971 | 36.5% | 0.913 | 0.741 | 0.831 | 0.740 |

- **Per answer, the gate finds the weak answers:** keeping 92.1% of dev-B answers raises macro-F1 on them from 0.777 to 0.864 (vote key) and from 0.770 to 0.852 (Opus key).
- **Per call it helps little** until most calls are sent to a person.
- Dev-B is less confident than dev-A, so fewer answers and calls pass than the target. A limit needs checking on the population it is used for.
- These rows have no confidence intervals, and the kept sets differ in their mix of states.

`abstain`, `unbound` and `route` could not be tested on r3n: in laya 0.6.0 they belong to a different model (Vega, 0.8B), not to mmBERT checkpoints. The confidence gate above is what laya 0.6.0 offers for r3n.

## T6: how urgent is the call? Three routes against the Opus urgency labels (dev sets)

Issue #22. Dev-A and dev-B only (234 calls with a transcript), no test call. **Read with care: the rules are placeholders
(`PENDING_CLINICIAN_REVIEW`), Opus 5.5's urgency is not clinical truth, and no clinician reviewed anything.** Only 14 calls
are emergencies, so every emergency recall has a very wide interval.

- **Rules on ...:** the reader's finding probabilities go through the code rules and safety checks (`configs/rules.yaml`,
  `src/triage/engine.py`). "Opus's own findings" is the ceiling: what the rules do when the findings match the key. The
  patient's age is not given to the rules.
- **gpt-oss-120b, urgency directly:** the model reads the call and names the level, with the definitions Opus had. It ran on
  member C's Azure resource under gate G1b, in place of GPT-6 Luna, which has no quota there. Cost $0.05.
- **TF-IDF + logistic regression:** character n-grams, trained on the 1,460 training calls of the generated pools (v1 to v3).
  Their level is what the code rules give for their labels, so this route can at best copy the rules.

Over-triage: share of non-emergency calls given a more urgent level than Opus. Under-triage: share of emergency and
see-a-doctor calls given a less urgent level, or "cannot tell". Calls that Opus marks "cannot tell" are not scored; the last
column shows what each route says on them. 95% CI: 2,000 call resamples.

**dev-B** (emergency 8, see_doctor_24h 72, home_care 25, cannot_tell 10)

| Route | Macro-F1 [95% CI] | Emergency recall [95% CI] | Over-triage [95% CI] | Under-triage [95% CI] | Answers on the 'cannot tell' calls |
|---|---|---|---|---|---|
| Always 'see a doctor in 24 h' | 0.271 [0.248, 0.290] | 0.000 [0.000, 0.000] | 0.258 [0.172, 0.343] | 0.100 [0.038, 0.171] | see_doctor_24h 10 |
| Rules on Opus's own findings | 0.535 [0.408, 0.618] | 0.625 [0.250, 1.000] | 0.258 [0.172, 0.343] | 0.037 [0.000, 0.086] | see_doctor_24h 10 |
| Rules on Jev | 0.359 [0.272, 0.439] | 0.625 [0.250, 1.000] | 0.412 [0.316, 0.510] | 0.037 [0.000, 0.086] | see_doctor_24h 10 |
| Rules on mmBERT-small (control, 3 seeds) | 0.391 [0.286, 0.488] | 0.500 [0.143, 0.875] | 0.330 [0.232, 0.424] | 0.050 [0.012, 0.104] | emergency 1, see_doctor_24h 9 |
| Rules on Laya r3n (2 seeds) | 0.292 [0.228, 0.357] | 0.500 [0.143, 0.875] | 0.495 [0.396, 0.592] | 0.050 [0.012, 0.104] | emergency 2, see_doctor_24h 8 |
| Rules on Lexical | 0.360 [0.255, 0.464] | 0.250 [0.000, 0.600] | 0.299 [0.208, 0.388] | 0.075 [0.024, 0.139] | see_doctor_24h 10 |
| gpt-oss-120b, urgency directly | 0.739 [0.594, 0.840] | 0.625 [0.250, 1.000] | 0.052 [0.010, 0.099] | 0.250 [0.157, 0.349] | see_doctor_24h 4, home_care 3, cannot_tell 3 |
| TF-IDF + logistic regression | 0.393 [0.262, 0.513] | 0.250 [0.000, 0.600] | 0.268 [0.179, 0.357] | 0.075 [0.025, 0.138] | emergency 1, see_doctor_24h 9 |

Confusion for three of the routes (rows: Opus; columns: the answer)

| Route | Opus | emergency | see_doctor_24h | home_care | cannot_tell |
|---|---|---|---|---|---|
| Rules on Opus's own findings | emergency | 5 | 3 | 0 | 0 |
| Rules on Opus's own findings | see_doctor_24h | 0 | 72 | 0 | 0 |
| Rules on Opus's own findings | home_care | 0 | 25 | 0 | 0 |
| Rules on mmBERT-small (control, 3 seeds) | emergency | 4 | 4 | 0 | 0 |
| Rules on mmBERT-small (control, 3 seeds) | see_doctor_24h | 7 | 65 | 0 | 0 |
| Rules on mmBERT-small (control, 3 seeds) | home_care | 2 | 23 | 0 | 0 |
| gpt-oss-120b, urgency directly | emergency | 5 | 3 | 0 | 0 |
| gpt-oss-120b, urgency directly | see_doctor_24h | 0 | 55 | 16 | 1 |
| gpt-oss-120b, urgency directly | home_care | 0 | 5 | 19 | 1 |

**dev-A** (emergency 6, see_doctor_24h 68, home_care 12, cannot_tell 33)

| Route | Macro-F1 [95% CI] | Emergency recall [95% CI] | Over-triage [95% CI] | Under-triage [95% CI] | Answers on the 'cannot tell' calls |
|---|---|---|---|---|---|
| Always 'see a doctor in 24 h' | 0.294 [0.277, 0.311] | 0.000 [0.000, 0.000] | 0.150 [0.076, 0.227] | 0.081 [0.026, 0.150] | see_doctor_24h 33 |
| Rules on Opus's own findings | 0.556 [0.425, 0.641] | 0.833 [0.442, 1.000] | 0.175 [0.099, 0.256] | 0.014 [0.000, 0.043] | see_doctor_24h 33 |
| Rules on Jev | 0.373 [0.280, 0.459] | 0.667 [0.200, 1.000] | 0.325 [0.225, 0.427] | 0.027 [0.000, 0.068] | emergency 3, see_doctor_24h 30 |
| Rules on mmBERT-small (control, 3 seeds) | 0.498 [0.299, 0.607] | 0.500 [0.000, 1.000] | 0.163 [0.086, 0.244] | 0.041 [0.000, 0.093] | see_doctor_24h 33 |
| Rules on Laya r3n (2 seeds) | 0.389 [0.284, 0.483] | 0.500 [0.000, 1.000] | 0.250 [0.159, 0.346] | 0.041 [0.000, 0.093] | emergency 4, see_doctor_24h 29 |
| Rules on Lexical | 0.412 [0.289, 0.512] | 0.500 [0.000, 1.000] | 0.225 [0.136, 0.313] | 0.041 [0.000, 0.093] | emergency 3, see_doctor_24h 30 |
| gpt-oss-120b, urgency directly | 0.665 [0.443, 0.795] | 0.500 [0.000, 1.000] | 0.025 [0.000, 0.064] | 0.297 [0.194, 0.405] | see_doctor_24h 10, home_care 12, cannot_tell 11 |
| TF-IDF + logistic regression | 0.397 [0.288, 0.505] | 0.333 [0.000, 0.755] | 0.188 [0.107, 0.272] | 0.054 [0.013, 0.110] | emergency 1, see_doctor_24h 32 |

Confusion for three of the routes (rows: Opus; columns: the answer)

| Route | Opus | emergency | see_doctor_24h | home_care | cannot_tell |
|---|---|---|---|---|---|
| Rules on Opus's own findings | emergency | 5 | 1 | 0 | 0 |
| Rules on Opus's own findings | see_doctor_24h | 2 | 66 | 0 | 0 |
| Rules on Opus's own findings | home_care | 0 | 12 | 0 | 0 |
| Rules on mmBERT-small (control, 3 seeds) | emergency | 3 | 3 | 0 | 0 |
| Rules on mmBERT-small (control, 3 seeds) | see_doctor_24h | 1 | 67 | 0 | 0 |
| Rules on mmBERT-small (control, 3 seeds) | home_care | 0 | 12 | 0 | 0 |
| gpt-oss-120b, urgency directly | emergency | 3 | 3 | 0 | 0 |
| gpt-oss-120b, urgency directly | see_doctor_24h | 0 | 49 | 16 | 3 |
| gpt-oss-120b, urgency directly | home_care | 0 | 2 | 10 | 0 |

**Reading.**
- **The rules never answer "home care" on these calls, even with Opus's own findings.** Symptoms nobody mentioned keep a
  base rate (10%, or 2% for danger signs), and the loss table counts too low a level three times as heavily as too high a one.
  Together they push every call to at least "see a doctor". This makes the rule routes' macro-F1 low by construction.
- **All 4 emergencies that the rules miss with Opus's own findings (3 in dev-B, 1 in dev-A) have breathing difficulty.** No
  urgency rule uses that finding, while Opus's definition counts it as a danger sign.
- gpt-oss-120b agrees best with Opus overall, but it finds no more of the emergencies than the rules do, and it sends 16 + 16
  "see a doctor" calls to home care. It also had Opus's definitions, which favours it.
- Both rule points are for the sourced rules (pull request #24) to settle. The rule routes are run again when those
  are merged.

Files: `runs/t6/results.md` (all tables), `runs/t6/answers.json`, `runs/t6/llm-gptoss120.jsonl`. Reader rows:
`runs/bench/baselines--real-dev-{a,b}`, `runs/kaggle-c8-mmbs`, `runs/kaggle-laya-r3n`. Commands:
`python experiments/triage_study.py llm`, then `... score`.

### T6 rerun on the sourced rules (pull request #24)

Same calls, same findings. Two things are varied: the rule for breathing difficulty (URG-PH-16, waiting for the PI's
approval), and how symptoms that nobody mentioned are treated. "As configured" is the system as merged: an unmentioned symptom
keeps its base rate (10%, or 2% for danger signs), and an unknown age meets each age rule with probability 0.5. "Only what the
call says" is a diagnostic added after seeing the first result, not a proposal: base rates 0, and an unknown age meets no age rule.

**dev-B**

| Rules | Findings from | Macro-F1 [95% CI] | Emergency recall | Over-triage | Under-triage |
|---|---|---|---|---|---|
| Placeholder rules (16 Dec, before #24) | Opus (ceiling) | 0.535 [0.408, 0.618] | 0.625 [0.250, 1.000] | 0.258 [0.172, 0.343] | 0.037 [0.000, 0.086] |
| Placeholder rules (16 Dec, before #24) | mmBERT-small | 0.391 [0.286, 0.488] | 0.500 [0.143, 0.875] | 0.330 [0.232, 0.424] | 0.050 [0.012, 0.104] |
| Sourced rules, as configured | Opus (ceiling) | 0.047 [0.019, 0.078] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] |
| Sourced rules, as configured | mmBERT-small | 0.047 [0.019, 0.078] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] |
| Sourced rules without URG-PH-16, as configured | Opus (ceiling) | 0.047 [0.019, 0.078] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] |
| Sourced rules without URG-PH-16, as configured | mmBERT-small | 0.047 [0.019, 0.078] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] |
| Sourced rules, only what the call says | Opus (ceiling) | 0.348 [0.249, 0.428] | 1.000 [1.000, 1.000] | 0.103 [0.043, 0.168] | 0.787 [0.693, 0.868] |
| Sourced rules, only what the call says | mmBERT-small | 0.247 [0.156, 0.325] | 0.625 [0.250, 1.000] | 0.175 [0.102, 0.253] | 0.762 [0.662, 0.851] |
| Sourced rules without URG-PH-16, only what the call says | Opus (ceiling) | 0.284 [0.185, 0.372] | 0.625 [0.250, 1.000] | 0.103 [0.043, 0.168] | 0.825 [0.739, 0.901] |
| Sourced rules without URG-PH-16, only what the call says | mmBERT-small | 0.247 [0.156, 0.325] | 0.625 [0.250, 1.000] | 0.175 [0.102, 0.253] | 0.762 [0.662, 0.851] |

**dev-A**

| Rules | Findings from | Macro-F1 [95% CI] | Emergency recall | Over-triage | Under-triage |
|---|---|---|---|---|---|
| Placeholder rules (16 Dec, before #24) | Opus (ceiling) | 0.556 [0.425, 0.641] | 0.833 [0.442, 1.000] | 0.175 [0.099, 0.256] | 0.014 [0.000, 0.043] |
| Placeholder rules (16 Dec, before #24) | mmBERT-small | 0.498 [0.299, 0.607] | 0.500 [0.000, 1.000] | 0.163 [0.086, 0.244] | 0.041 [0.000, 0.093] |
| Sourced rules, as configured | Opus (ceiling) | 0.043 [0.015, 0.076] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] |
| Sourced rules, as configured | mmBERT-small | 0.043 [0.015, 0.076] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] |
| Sourced rules without URG-PH-16, as configured | Opus (ceiling) | 0.043 [0.015, 0.076] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] |
| Sourced rules without URG-PH-16, as configured | mmBERT-small | 0.043 [0.015, 0.076] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] |
| Sourced rules, only what the call says | Opus (ceiling) | 0.297 [0.178, 0.384] | 1.000 [1.000, 1.000] | 0.087 [0.026, 0.156] | 0.838 [0.750, 0.918] |
| Sourced rules, only what the call says | mmBERT-small | 0.249 [0.119, 0.351] | 0.667 [0.200, 1.000] | 0.087 [0.026, 0.152] | 0.851 [0.771, 0.930] |
| Sourced rules without URG-PH-16, only what the call says | Opus (ceiling) | 0.270 [0.143, 0.365] | 0.833 [0.442, 1.000] | 0.087 [0.026, 0.156] | 0.851 [0.765, 0.931] |
| Sourced rules without URG-PH-16, only what the call says | mmBERT-small | 0.216 [0.094, 0.320] | 0.500 [0.000, 1.000] | 0.087 [0.026, 0.152] | 0.865 [0.787, 0.941] |

**Reading.**
- **As configured, the merged rules call all 234 dev calls an emergency**, whichever reader is used, with or without URG-PH-16.
  They also do so for all 1,460 generated training calls, and for a call in which nothing has been said yet
  (P(GO_NOW) 0.57, or 0.52 without URG-PH-16). 14 of the 15 sourced urgency rules now answer GO_NOW, so the base rates of
  many unmentioned symptoms add up to more than half, and the loss table then always picks GO_NOW.
- **URG-PH-16 does what it should.** Counting only what the call says, the rules find 14 of 14 emergencies from Opus's own
  findings with it, and 10 of 14 without it.
- **The middle level has almost disappeared.** Only one rule gives "see a doctor in 24 h" (fever under 6 months). Counting only
  what the call says, most calls that Opus marks "see a doctor" therefore fall to home care: under-triage is 0.79 on dev-B and
  0.84 on dev-A with Opus's own findings.
- So neither setting is usable yet. The values that decide this (`base_rates`, `loss_matrix`) and the missing middle level are
  for the PI. No rule or value was changed here.

**After the PI's decision (16 Dec, `docs/decisions.md`).** "Only what the call says" is now how the engine works, and URG-PH-16 is
approved. Rescored with the changed engine, every number equals the "Sourced rules, only what the call says" rows above
(`runs/t6/decided.md`, the same file as `runs/t6/sourced-said.md`; run where `runs/` is:
`python experiments/triage_study.py score decided`). The "as configured" rows describe the engine before that change (commit
0ae27ec). The under-triage remains: no rule was added, and one might be needed later.

Files: `runs/t6/{placeholder,sourced,sourced-no16,sourced-said,sourced-said-no16}.md` and `answers-*.json`. Commands:
`python experiments/triage_study.py score sourced`, `... sourced-no16 URG-PH-16`, `... sourced-said none said`,
`... sourced-said-no16 URG-PH-16 said`. The tables before this subsection used the rules of commit 1171b0c.

## Data audit: does the training text resemble the real calls? (16 Dec 2026)

Text overlap only: no reader was run, so this is not a test read. Training text = the 4,546 generated calls on disk
(`data/train_bn/pool.jsonl`, `pool_v2`, `pool_v3`, `pool_noisy`; the 6,000 template calls are built at training time and
not included). Real calls = `data/real/calls.jsonl` (344 with turns). Words = `\w+` tokens. Share of a real call's word
n-grams that also occur anywhere in the training text:

| n-gram | dev-A median / 90th / max | dev-B median / 90th / max | test median / 90th / max |
|---|---|---|---|
| 5 words | 0.163 / 0.260 / 0.386 | 0.181 / 0.269 / 0.403 | 0.190 / 0.295 / 0.606 |
| 8 words | 0.005 / 0.030 / 0.098 | 0.017 / 0.062 / 0.125 | 0.009 / 0.058 / 0.103 |

Reference: test calls share **0.184** of their 5-grams (median; 90th 0.337) with the dev calls, which come from other
channels, about the same as with the 12x larger training text. So 5-word overlap is ordinary conversational phrasing,
and no training call copies a real passage (8-word overlap about 1%). **Splits:** 226 videos and 43 channels, none
shared between dev-A, dev-B and test.

## Lindvall-lab symptom-detection benchmark (English)

Data: github.com/lindvalllab/symptom-extraction-demo at commit `da56adf9`. Code: `experiments/lindvall/`
(`bench.py` runs Jev and Azure Llama, `kaggle_baselines.py` runs rules / TF-IDF / ClinicalBERT, `noise_en.py` and
`lay_en.py` make the noisy copies, `score.py` scores). Everything between the markers below is regenerated by
`python experiments/lindvall/score.py` from `runs/lindvall/results.md`, `denials.md` and `lay_terms.md`; do not
edit it by hand.

<!-- lindvall:begin -->
Generated by `experiments/lindvall/score.py`. LLM rows are the benchmark's own published answers, re-scored here; rules, TF-IDF and ClinicalBERT are ours (5-fold, grouped by interview); Jev is ours. CIs: bootstrap over interviews (1,000). 'vs Jev' = method minus Jev on the same resamples. gpt-oss-120b (T4c, 15 Dec 2026): run by us on Azure with the benchmark's prompt, reasoning effort low (Azure gave no quota for GPT-6 Luna, DeepSeek V4.1 Flash or GPT-4.1); its answers that were not valid JSON (17% of task 1, mostly a stray 'final{' key) were asked once more with a strict JSON schema. Phi-4 (model version 7, 16 Dec 2026): same prompt and temperature 0, every answer parsed. Azure's content filter blocked the same 2 task-1 and 3 task-2 excerpts for both models on every try; they are dropped for these two rows only.

### Task 1, any symptom mentioned (3,085 excerpts)

| Method | n answered | Precision | Recall | Accuracy | F1 [95% CI] | F1 vs Jev [95% CI] |
|---|---|---|---|---|---|---|
| Jev (typed-decision) | 3085 | 0.898 | 0.986 | 0.914 | 0.940 [0.932, 0.946] | reference |
| Rules: medspaCy matching | 3085 | 0.934 | 0.974 | 0.936 | 0.954 [0.947, 0.960] | +0.014 [+0.006, +0.022] |
| Rules: medspaCy + ConText | 3085 | 0.947 | 0.917 | 0.909 | 0.931 [0.923, 0.939] | -0.008 [-0.018, +0.001] |
| TF-IDF + logistic regression | 3085 | 0.896 | 0.941 | 0.887 | 0.918 [0.910, 0.926] | -0.022 [-0.030, -0.012] |
| Bio_ClinicalBERT (fine-tuned) | 3085 | 0.979 | 0.983 | 0.974 | 0.981 [0.976, 0.985] | +0.041 [+0.034, +0.049] |
| GPT-4.1 | 3085 | 0.899 | 0.864 | 0.842 | 0.881 [0.870, 0.891] | -0.059 [-0.068, -0.050] |
| GPT-4.1 mini | 3085 | 0.853 | 0.892 | 0.823 | 0.872 [0.862, 0.882] | -0.068 [-0.076, -0.059] |
| GPT-4.1 nano | 3085 | 0.857 | 0.726 | 0.733 | 0.786 [0.772, 0.799] | -0.154 [-0.167, -0.141] |
| GPT-4o mini | 3085 | 0.842 | 0.836 | 0.783 | 0.839 [0.827, 0.850] | -0.101 [-0.112, -0.090] |
| Llama 3.3 70B | 3085 | 0.781 | 0.994 | 0.807 | 0.875 [0.866, 0.883] | -0.065 [-0.072, -0.057] |
| Llama 3.1 8B | 3085 | 0.689 | 1.000 | 0.694 | 0.816 [0.806, 0.825] | -0.124 [-0.134, -0.115] |
| Llama 3.2 3B | 3085 | 0.673 | 0.419 | 0.469 | 0.517 [0.496, 0.536] | -0.423 [-0.445, -0.402] |
| DeepSeek-V3 | 3085 | 0.834 | 0.864 | 0.791 | 0.848 [0.837, 0.859] | -0.091 [-0.102, -0.080] |
| Kimi K2 | 3085 | 0.819 | 0.894 | 0.795 | 0.855 [0.844, 0.866] | -0.085 [-0.095, -0.075] |
| gpt-oss-120b (Azure, run by us; reasoning low) | 3083 | 0.948 | 0.930 | 0.918 | 0.939 [0.931, 0.946] | -0.001 [-0.009, +0.006] |
| Phi-4 (Azure, run by us) | 3083 | 0.896 | 0.839 | 0.825 | 0.867 [0.855, 0.877] | -0.073 [-0.084, -0.062] |

### Task 2, which symptoms (2,087 excerpts x 17 labels; micro = pooled cells, macro = mean over labels)

| Method | n answered | Precision | Recall | Accuracy | F1 [95% CI] | Macro-F1 | F1, 16 named (no other) [95% CI] | F1 vs Jev [95% CI] |
|---|---|---|---|---|---|---|---|---|
| Jev (typed-decision) | 2087 | 0.880 | 0.576 | 0.917 | 0.696 [0.685, 0.708] | 0.481 | 0.653 [0.636, 0.669] | reference |
| Rules: medspaCy matching | 2087 | 0.928 | 0.919 | 0.975 | 0.924 [0.918, 0.930] | 0.860 | 0.940 [0.934, 0.945] | +0.228 [+0.215, +0.240] |
| Rules: medspaCy + ConText | 2087 | 0.934 | 0.837 | 0.963 | 0.883 [0.875, 0.891] | 0.824 | 0.898 [0.890, 0.907] | +0.186 [+0.174, +0.199] |
| TF-IDF + logistic regression | 2087 | 0.867 | 0.570 | 0.915 | 0.688 [0.675, 0.701] | 0.487 | 0.587 [0.568, 0.608] | -0.009 [-0.027, +0.011] |
| Bio_ClinicalBERT (fine-tuned) | 2087 | 0.803 | 0.636 | 0.914 | 0.710 [0.701, 0.720] | 0.526 | 0.639 [0.624, 0.653] | +0.014 [-0.004, +0.031] |
| GPT-4.1 | 2087 | 0.903 | 0.412 | 0.896 | 0.566 [0.552, 0.581] | 0.465 | 0.654 [0.636, 0.670] | -0.130 [-0.140, -0.121] |
| GPT-4.1 mini | 2087 | 0.929 | 0.402 | 0.896 | 0.561 [0.546, 0.577] | 0.456 | 0.654 [0.636, 0.671] | -0.135 [-0.146, -0.124] |
| GPT-4.1 nano | 2087 | 0.902 | 0.384 | 0.892 | 0.539 [0.524, 0.554] | 0.474 | 0.655 [0.640, 0.672] | -0.157 [-0.168, -0.146] |
| GPT-4o mini | 2087 | 0.888 | 0.408 | 0.894 | 0.560 [0.543, 0.575] | 0.468 | 0.666 [0.649, 0.683] | -0.137 [-0.147, -0.126] |
| Llama 3.3 70B | 2087 | 0.845 | 0.498 | 0.902 | 0.627 [0.614, 0.640] | 0.502 | 0.669 [0.653, 0.685] | -0.069 [-0.078, -0.060] |
| Llama 3.1 8B | 2087 | 0.768 | 0.438 | 0.885 | 0.558 [0.544, 0.572] | 0.499 | 0.667 [0.652, 0.682] | -0.138 [-0.151, -0.126] |
| Llama 3.2 3B | 2087 | 0.639 | 0.446 | 0.867 | 0.525 [0.510, 0.540] | 0.434 | 0.563 [0.547, 0.579] | -0.171 [-0.182, -0.161] |
| DeepSeek-V3 | 2087 | 0.900 | 0.404 | 0.894 | 0.558 [0.541, 0.574] | 0.475 | 0.667 [0.649, 0.685] | -0.138 [-0.149, -0.128] |
| Kimi K2 | 2087 | 0.903 | 0.480 | 0.906 | 0.627 [0.614, 0.639] | 0.495 | 0.662 [0.645, 0.680] | -0.070 [-0.077, -0.062] |
| gpt-oss-120b (Azure, run by us; reasoning low) | 2084 | 0.941 | 0.376 | 0.893 | 0.538 [0.521, 0.554] | 0.470 | 0.642 [0.624, 0.658] | -0.158 [-0.171, -0.147] |
| Phi-4 (Azure, run by us) | 2084 | 0.898 | 0.416 | 0.896 | 0.569 [0.554, 0.583] | 0.464 | 0.666 [0.648, 0.682] | -0.127 [-0.137, -0.118] |
| Jev, 'mentioned' wording (post-hoc) | 2087 | 0.950 | 0.956 | 0.984 | 0.953 [0.949, 0.957] | 0.928 | 0.969 [0.964, 0.973] | +0.257 [+0.245, +0.270] |

'Mentioned' Jev minus rules, F1 on the 16 named symptoms: +0.029 [+0.024, +0.034]

#### Per-label F1

| Label | n gold | Jev (typed-decision) | Rules: medspaCy matching | Rules: medspaCy + ConText | TF-IDF + logistic regression | Bio_ClinicalBERT (fine-tuned) | GPT-4.1 | GPT-4.1 mini | GPT-4.1 nano | GPT-4o mini | Llama 3.3 70B | Llama 3.1 8B | Llama 3.2 3B | DeepSeek-V3 | Kimi K2 | gpt-oss-120b (Azure, run by us; reasoning low) | Phi-4 (Azure, run by us) | Jev, 'mentioned' wording (post-hoc) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anxiety | 15 | 0.12 | 0.30 | 0.35 | nan | nan | 0.31 | 0.35 | 0.36 | 0.31 | 0.50 | 0.50 | 0.55 | 0.26 | 0.37 | 0.61 | 0.37 | 1.00 |
| concentration_problems | 6 | 0.53 | 0.12 | 0.10 | nan | nan | 0.67 | 0.59 | 0.55 | 0.60 | 0.67 | 0.55 | 0.67 | 0.80 | 0.71 | 0.71 | 0.50 | 0.43 |
| constipation | 116 | 0.07 | 1.00 | 0.92 | 0.22 | 0.54 | 0.07 | 0.07 | 0.10 | 0.07 | 0.06 | 0.22 | 0.11 | 0.07 | 0.07 | 0.07 | 0.07 | 1.00 |
| cough | 707 | 0.90 | 0.99 | 0.95 | 0.71 | 0.86 | 0.88 | 0.88 | 0.87 | 0.88 | 0.86 | 0.85 | 0.84 | 0.87 | 0.88 | 0.87 | 0.88 | 0.99 |
| diarrhea | 182 | 0.29 | 1.00 | 0.91 | 0.45 | 0.69 | 0.29 | 0.29 | 0.30 | 0.30 | 0.29 | 0.38 | 0.31 | 0.30 | 0.29 | 0.27 | 0.29 | 1.00 |
| fatigue | 215 | 0.77 | 0.83 | 0.84 | 0.06 | 0.02 | 0.74 | 0.80 | 0.81 | 0.76 | 0.71 | 0.65 | 0.41 | 0.81 | 0.80 | 0.80 | 0.79 | 0.94 |
| fever | 437 | 0.64 | 0.94 | 0.88 | 0.48 | 0.28 | 0.66 | 0.65 | 0.65 | 0.69 | 0.71 | 0.70 | 0.63 | 0.71 | 0.68 | 0.69 | 0.71 | 0.98 |
| headache | 248 | 0.60 | 0.99 | 0.97 | 0.12 | 0.05 | 0.60 | 0.59 | 0.63 | 0.58 | 0.58 | 0.58 | 0.37 | 0.60 | 0.59 | 0.58 | 0.59 | 0.99 |
| nausea | 219 | 0.24 | 1.00 | 0.98 | 0.57 | 0.85 | 0.24 | 0.23 | 0.37 | 0.27 | 0.25 | 0.36 | 0.23 | 0.24 | 0.25 | 0.24 | 0.24 | 1.00 |
| numbness_and_tingling | 93 | 0.44 | 0.97 | 0.91 | nan | nan | 0.45 | 0.47 | 0.55 | 0.47 | 0.51 | 0.52 | 0.45 | 0.51 | 0.45 | 0.42 | 0.44 | 0.97 |
| pain | 983 | 0.74 | 0.97 | 0.93 | 0.84 | 0.86 | 0.74 | 0.73 | 0.68 | 0.75 | 0.76 | 0.74 | 0.66 | 0.74 | 0.74 | 0.67 | 0.74 | 0.94 |
| poor_appetite | 138 | 0.56 | 0.88 | 0.84 | nan | nan | 0.57 | 0.58 | 0.53 | 0.58 | 0.60 | 0.68 | 0.39 | 0.58 | 0.59 | 0.59 | 0.57 | 0.92 |
| rash | 198 | 0.32 | 0.99 | 0.97 | 0.35 | 0.11 | 0.29 | 0.29 | 0.36 | 0.33 | 0.35 | 0.37 | 0.32 | 0.31 | 0.30 | 0.30 | 0.33 | 1.00 |
| shortness_of_breath | 520 | 0.78 | 0.90 | 0.83 | 0.61 | 0.38 | 0.75 | 0.76 | 0.78 | 0.78 | 0.76 | 0.75 | 0.74 | 0.77 | 0.76 | 0.74 | 0.76 | 0.98 |
| trouble_drinking_fluids | 27 | 0.20 | nan | nan | nan | nan | 0.24 | 0.11 | 0.24 | 0.30 | 0.25 | 0.31 | 0.10 | 0.23 | 0.23 | 0.11 | 0.24 | 0.74 |
| vomiting | 225 | 0.19 | 1.00 | 0.96 | 0.56 | 0.84 | 0.19 | 0.19 | 0.24 | 0.19 | 0.19 | 0.32 | 0.20 | 0.18 | 0.19 | 0.19 | 0.19 | 1.00 |
| other | 1527 | 0.81 | 0.87 | 0.83 | 0.87 | 0.85 | 0.22 | 0.19 | 0.03 | 0.10 | 0.48 | 0.02 | 0.38 | 0.09 | 0.51 | 0.12 | 0.17 | 0.90 |

### Robustness: quarter subset (66 of 264 interviews), clean vs noisy copies

Fixed before any result (docs/PLAN_V2.md, T4). Task 1: F1; task 2: F1 on the 16 named symptoms. Clean = the same subset rows unchanged (Jev: its full-run answers; ClinicalBERT: retrained per fold with the same settings; Llama 3.3 70B: re-run on our Azure deployment, not the published answers). Drop = clean minus noisy. 'vs Jev' = the method's drop minus Jev's drop (positive = loses more than Jev). CIs: 1,000 interview-bootstrap resamples of the subset.

#### Task 1, simulated recognition errors, 15% WER (noise_en.py)

| Method | n clean / noisy | Clean F1 [95% CI] | Noisy F1 [95% CI] | Drop [95% CI] | Drop vs Jev [95% CI] |
|---|---|---|---|---|---|
| Rules: medspaCy matching | 774 / 774 | 0.956 [0.943, 0.968] | 0.948 [0.935, 0.961] | +0.007 [+0.000, +0.015] | -0.001 [-0.013, +0.010] |
| Rules: medspaCy + ConText | 774 / 774 | 0.925 [0.909, 0.941] | 0.921 [0.905, 0.937] | +0.004 [-0.006, +0.013] | -0.004 [-0.016, +0.008] |
| Bio_ClinicalBERT (fine-tuned) | 774 / 774 | 0.983 [0.972, 0.991] | 0.970 [0.957, 0.982] | +0.013 [+0.005, +0.022] | +0.005 [-0.007, +0.015] |
| Jev (typed-decision) | 774 / 774 | 0.942 [0.927, 0.957] | 0.934 [0.918, 0.949] | +0.008 [+0.000, +0.017] | reference |
| Llama 3.3 70B (Azure, ours) | 773 / 773 | 0.864 [0.843, 0.883] | 0.858 [0.837, 0.877] | +0.006 [-0.002, +0.013] | -0.002 [-0.015, +0.009] |

#### Task 1, lay wording from the Consumer Health Vocabulary, patient turns (lay_en.py)

| Method | n clean / noisy | Clean F1 [95% CI] | Noisy F1 [95% CI] | Drop [95% CI] | Drop vs Jev [95% CI] |
|---|---|---|---|---|---|
| Rules: medspaCy matching | 774 / 774 | 0.956 [0.943, 0.968] | 0.950 [0.936, 0.963] | +0.006 [+0.002, +0.011] | +0.009 [+0.003, +0.015] |
| Rules: medspaCy + ConText | 774 / 774 | 0.925 [0.909, 0.941] | 0.918 [0.900, 0.934] | +0.007 [+0.002, +0.014] | +0.010 [+0.003, +0.018] |
| Bio_ClinicalBERT (fine-tuned) | 774 / 774 | 0.983 [0.972, 0.991] | 0.978 [0.967, 0.987] | +0.005 [+0.001, +0.009] | +0.008 [+0.002, +0.013] |
| Jev (typed-decision) | 774 / 774 | 0.942 [0.927, 0.957] | 0.945 [0.930, 0.958] | -0.003 [-0.006, +0.001] | reference |
| Llama 3.3 70B (Azure, ours) | 774 / 774 | 0.863 [0.842, 0.882] | 0.861 [0.840, 0.879] | +0.002 [-0.002, +0.007] | +0.005 [-0.001, +0.011] |

#### Task 2, simulated recognition errors, 15% WER (noise_en.py)

| Method | n clean / noisy | Clean F1 [95% CI] | Noisy F1 [95% CI] | Drop [95% CI] | Drop vs Jev [95% CI] |
|---|---|---|---|---|---|
| Rules: medspaCy matching | 522 / 522 | 0.942 [0.930, 0.952] | 0.872 [0.855, 0.887] | +0.070 [+0.059, +0.082] | +0.048 [+0.034, +0.062] |
| Rules: medspaCy + ConText | 522 / 522 | 0.891 [0.872, 0.908] | 0.825 [0.801, 0.846] | +0.066 [+0.055, +0.079] | +0.044 [+0.030, +0.059] |
| Bio_ClinicalBERT (fine-tuned) | 522 / 522 | 0.635 [0.606, 0.662] | 0.591 [0.560, 0.621] | +0.044 [+0.030, +0.061] | +0.022 [+0.006, +0.042] |
| Jev (typed-decision) | 522 / 522 | 0.658 [0.625, 0.690] | 0.636 [0.606, 0.666] | +0.022 [+0.012, +0.033] | reference |
| Jev, 'mentioned' wording (post-hoc) | 522 / 522 | 0.971 [0.963, 0.978] | 0.936 [0.926, 0.946] | +0.035 [+0.026, +0.044] | +0.013 [+0.000, +0.026] |
| Llama 3.3 70B (Azure, ours) | 520 / 520 | 0.683 [0.653, 0.712] | 0.678 [0.648, 0.705] | +0.005 [-0.007, +0.016] | -0.017 [-0.028, -0.005] |

#### Task 2, lay wording from the Consumer Health Vocabulary, patient turns (lay_en.py)

| Method | n clean / noisy | Clean F1 [95% CI] | Noisy F1 [95% CI] | Drop [95% CI] | Drop vs Jev [95% CI] |
|---|---|---|---|---|---|
| Rules: medspaCy matching | 522 / 522 | 0.942 [0.930, 0.952] | 0.921 [0.908, 0.933] | +0.021 [+0.015, +0.027] | +0.018 [+0.011, +0.025] |
| Rules: medspaCy + ConText | 522 / 522 | 0.891 [0.872, 0.908] | 0.877 [0.858, 0.895] | +0.014 [+0.008, +0.021] | +0.012 [+0.005, +0.018] |
| Bio_ClinicalBERT (fine-tuned) | 522 / 522 | 0.635 [0.606, 0.662] | 0.631 [0.602, 0.657] | +0.004 [-0.003, +0.013] | +0.001 [-0.008, +0.012] |
| Jev (typed-decision) | 522 / 522 | 0.658 [0.625, 0.690] | 0.656 [0.623, 0.687] | +0.003 [-0.002, +0.008] | reference |
| Jev, 'mentioned' wording (post-hoc) | 522 / 522 | 0.971 [0.963, 0.978] | 0.969 [0.960, 0.976] | +0.002 [-0.001, +0.005] | -0.000 [-0.006, +0.004] |
| Llama 3.3 70B (Azure, ours) | 520 / 520 | 0.683 [0.652, 0.712] | 0.685 [0.654, 0.714] | -0.002 [-0.008, +0.003] | -0.005 [-0.012, +0.002] |

Measured WER of the simulated recognition copies: 0.1504 (14035 edits / 93329 words, task-1 subset).

### Latency per excerpt (same 100 excerpts per task, one at a time)

Phi-4 was timed on 16 Dec 2026 from member C's laptop and Azure resource (Japan East); the other hosted rows were timed earlier from the PI's laptop. Network time differs, so compare Phi-4 with them only roughly.

| Method | Task | Where | Median ms | p90 ms | n |
|---|---|---|---|---|---|
| azure-gptoss120 | status | hosted API from the laptop (network included) | 1232 | 1730 | 100 |
| azure-gptoss120 | detail | hosted API from the laptop (network included) | 2002 | 2607 | 100 |
| azure-llama33 | status | hosted API from the laptop (network included) | 1247 | 1969 | 100 |
| azure-llama33 | detail | hosted API from the laptop (network included) | 2395 | 4539 | 100 |
| azure-phi4 | status | hosted API from the laptop (network included) | 1396 | 2139 | 100 |
| azure-phi4 | detail | hosted API from the laptop (network included) | 4318 | 5271 | 100 |
| jev | status | hosted API from the laptop (network included) | 324 | 593 | 100 |
| jev | detail | hosted API from the laptop (network included) | 311 | 392 | 100 |
| rules | status | Kaggle CPU | 30 | 32 | 100 |
| rules-context | status | Kaggle CPU | 30 | 32 | 100 |
| tfidf-lr | status | Kaggle CPU | 1 | 1 | 100 |
| clinicalbert | status | Kaggle GPU | 13 | 16 | 100 |
| clinicalbert | status | Kaggle CPU | 184 | 214 | 100 |
| rules | detail | Kaggle CPU | 30 | 32 | 100 |
| rules-context | detail | Kaggle CPU | 30 | 33 | 100 |
| tfidf-lr | detail | Kaggle CPU | 3 | 3 | 100 |
| clinicalbert | detail | Kaggle GPU | 13 | 16 | 100 |
| clinicalbert | detail | Kaggle CPU | 197 | 217 | 100 |

Spend recorded in runs/lindvall/cost.json (Jev + OpenRouter Llama timing): $0.3707
### Gold-positive Lindvall excerpts whose first mention of the symptom is a denial

Heuristic (experiments/lindvall/denials.py), not a manual count.

| Symptom | Gold-positive excerpts | Denied at first mention | Share |
|---|---|---|---|
| constipation | 116 | 89 | 77% |
| diarrhea | 182 | 120 | 66% |
| nausea | 219 | 138 | 63% |
| vomiting | 225 | 144 | 64% |

### Lay-wording terms per symptom (experiments/lindvall/lay_en.py)

Consumer Health Vocabulary, combined score >= 0.6, not disparaged; patient turns only. Excerpts changed: task 1 124 of 774, task 2 124 of 522.

| Symptom | Lay terms drawn from |
|---|---|
| diarrhea | bowel loose movements, bowels loose movement, loose bowel motion, loose bowel movement, watery stool, watery stools |
| fatigue | energy loss, fatiguing, lack of energy, lacking energy, loss of energy, time tired, tired all the time, tiredness, weariness |
| fever | elevated temperature, high body temperature, high temperature, increased body temperature, increases temperature, raised temperature, temperature elevation, temperature increase |
| headache | cranial pain, head ache, head pain, head pained, head pains, pain in head |
| nausea | feel sick, feeling sick |
| numbness and tingling | abnormal sensation, loss of sensation, sensation loss |
| poor appetite | anorexia |
| rash | spots |
| shortness of breath | breathing difficulties, breathing difficulty, difficult breathing, respiratory difficulty |
| vomiting | throw up, throwing up |
<!-- lindvall:end -->
