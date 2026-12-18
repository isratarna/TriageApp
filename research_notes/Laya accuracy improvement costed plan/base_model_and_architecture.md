# Base-model and architecture changes for Laya: ranked, costed options

Date: 2026-12-14. Scope: base model, context handling, head design, decoder LLMs, ensembling. No real-call text is copied here. Dev/test numbers are counts or macro-F1 from the repo's own reports. Every number marked "est." is an estimate; its basis is stated.

Sources used in this session: local repo files (`src/triage/finetune.py`, `src/triage/bert_baseline.py`, `src/triage/__main__.py`, `docs/finetune_laya.md`, `docs/model_cards.md`), the earlier notes in `research_notes/Improving Laya absent detection/` (architecture_and_context.md, truncation_check.md), and WebSearch result summaries. I did not open the primary pages for BanglaBERT, the Kaggle quota page, or the Qwen/Gemma model cards in this session. Items that rest only on search summaries are flagged "(search summary)".

---

## 0. What Laya is now (verified in repo and model card)

| Item | Value | Source |
|---|---|---|
| Base | `convaiinnovations/laya`, subfolder `multilingual`, built on **mmBERT-base** (jhu-clsp, ModernBERT-style, 22 layers, 256k Gemma-2 tokenizer) | `docs/model_cards.md`, Laya model card (search summary for the card's layer/vocab numbers) |
| Parameter count | Laya card: 322M total. mmBERT-base card: **307M total, 110M non-embedding**. The repo docs say 322M. The gap is probably the Laya head; not verified. | mmBERT card (search summary) |
| Max length | `max_len` 1024, `head_max_len` 256, so the state budget is **768 tokens**. Left-truncated. | `docs/model_cards.md`; `src/triage/adapters.py` L67-68, L118 |
| Head | DecisionModel: each (finding, state) question is scored at its own `[MASK]`, softmax per question. Repo `finetune.py` uses `head_layers` (1). Output is 23 findings x 3 states. | `src/triage/finetune.py` L176; Laya card |
| Loss | cross-entropy + Laya RLCD term (`--rl-weight`, default 1.0) | `docs/finetune_laya.md` |
| Training | 3 epochs, ~32k items, batch 8 x grad-accum 4, lr_encoder 3e-4 / lr_head 3e-4 (grammar run), fp16 optional | `src/triage/finetune.py` L429-432; `docs/finetune_laya.md` |
| Compute | 1x T4/L4: 1-2 h for 3 epochs (repo's own estimate) | `docs/finetune_laya.md` |
| Bangla control | `bert_baseline.py`: plain encoder, first-token -> linear 23x3, `max_len` 512. Already coded as the T5b baseline; default base `csebuetnlp/banglabert`. | `src/triage/bert_baseline.py` |

Important: the repo already has a plain-encoder baseline (`bert-train`) that can run BanglaBERT or XLM-R without writing new code. Use it before writing new architectures.

Current error picture (dev-B, from truncation_check.md, counts only): present recall is 49% on the 16 long calls (23/47) vs 80% on short calls (118/148). Absent misses are NOT mostly caused by truncation (7/8 found in long calls, 12/23 in short). So truncation fixes address present recall; absent needs a question-to-answer link fix.

---

## 1. Bangla / multilingual encoder candidates (ranked by expected fit)

### 1a. Keep mmBERT-base (current) — baseline
- HF id `jhu-clsp/mmBERT-base`; Apache-2.0 (est.: verify on card); 307M total; max context **8192**; 1800+ languages (paper: 1833).
- Bangla coverage: `ben` 6.5B pretraining tokens (0.33%), 3.9B mid-training, 12.8B total across phases (Table 9, arXiv 2509.06888).
- Published results: GLUE 86.3 vs XLM-R-base 83.3; XTREME 72.8 vs 70.4; MTEB v2 multilingual 54.1 vs 52.4 (arXiv 2509.06888). **No Bangla-specific result, and no result at 8k tokens.** Only South Asian eval is Hindi XNLI: base 71.1.
- Notes: ICML 2026 poster (icml.cc/virtual/2026/poster/62254). Architecture is ModernBERT, so SDPA attention; no FlashAttention on T4 (Turing).

### 1b. BanglaBERT-base / BanglaBERT-large (Bangla-only ELECTRA-style)
- HF id `csebuetnlp/banglabert` (base, ~110M); large is ~335M (repo README, search summary: "BanglaBERT (Large)"). License: check card (est.: CC-BY-NC or similar; not verified).
- Pretraining: ~27.5 GB Bangla text ("Bangla2B+"); introduced BLUB; Findings of NAACL 2022, arXiv 2101.00204.
- Published Bangla numbers (from the README as reported in search summaries; not opened directly):
  - BLUB supervised average: BanglaBERT base **77.09**, XLM-R large **76.79**, BanglaBERT large **78.43**.
  - XNLI-bn / BNLI accuracy: BanglaBERT base **82.80**, XLM-R large **82.40**, BanglaBERT large **83.41**.
  - Same paper, different dataset: BanglaBERT NLI 80.87 vs XLM-R 75.02 (arXiv v1).
- Max length: not verified in any opened source. The 512-token positional limit is the usual ELECTRA-style default (est.), so it would need chunking.
- Fit to this task: a Bangla-only tokenizer is likely to be efficient on Bangla text (est.; not measured here). Its strength is Bangla NLU in general, not long context.

### 1c. XLM-R large (560M)
- HF id `FacebookAI/xlm-roberta-large`. MIT. 512 positions. Bangla is in CC-100.
- Numbers: XNLI-bn 82.40 and BLUB 76.79 (BanglaBERT README comparison, search summary). No Laya-like task number.
- Fit: 560M params. Full fine-tune with AdamW in fp32 needs ~9 GB for weights, grads and optimizer state before activations. T4 16 GB at batch 8 x 512 is tight. Est.: needs grad checkpointing.
- Verdict: not worth it. Same XNLI-bn as BanglaBERT base, 5x the cost of mmBERT-base in the CPU budget. Do not run for Laya.

### 1d. mDeBERTa-v3-base (multilingual, 184M backbone + 98M embedding ~ 278M total, est.)
- HF id `microsoft/mdeberta-v3-base`. MIT. Relative positions, so longer inputs are possible in principle; 512 trained (est.).
- Published: XNLI zero-shot average **79.8**, English 88.2 (DeBERTaV3 paper, via search summary). Translate-train-all: mDeBERTa-v3-base 79.8 vs XLM-R-base 79.1 (same paper).
- Bangla: included in its 250k vocab; no Bangla-specific number found.
- Fit: slower than BERT per token (disentangled attention). Est.: 1.3-1.6x mmBERT-base step time on T4.
- Verdict: a second-family ensemble member, not a replacement.

### 1e. EuroBERT (210M / 610M / 2.1B, 8192 context)
- Trained on 15 languages (en, fr, de, es, zh, it, ru, pl, pt, ja, vi, nl, ar, tr, hi). **No Bengali.** Excluded for Bangla use. (Search summary of arXiv 2503.05500.)

### 1f. ModernBERT (English)
- 8192 context, 2T tokens, English and code. Not Bangla. Excluded.

**Ranking for the encoder slot:** 1a (mmBERT, keep) > 1b (BanglaBERT-base, as the second-family ensemble member; the repo already has the code path) > 1d (mDeBERTa, ensemble only) > 1c (XLM-R large, no).

**Gap:** No 2025-2026 Bangla benchmark result was found for mmBERT on BLUB/XNLI-bn/IndicXTREME. The IndicXTREME number is not sourced here. The direct test is: run `bert-train` on BanglaBERT and mmBERT with the same training calls and dev-B. That is the only honest comparison.

---

## 2. Fixing the 768-token window (present recall: 49% long vs 80% short)

### 2a. Run the current Laya checkpoint at `max_len=8192`, inference only
- Change: pass `max_len=8192` (Laya card says supported), `head_max_len` 256. Code: a single argument in the Laya loader/adapter. No training.
- Compute: inference on dev-A + dev-B only (~220 calls). Est.: <0.1 GPU-h on Kaggle T4 (est.; forward pass only).
- CPU latency impact: est. 2-4x per long call, because the 1024-trained checkpoint is applied at 8k and attention cost grows with length. Short calls unchanged.
- $ cost: $0.
- Engineer-days: 0.5.
- Expected gain: upper bound from truncation_check.md: long-call present recall to the short-call rate would add ~15 present hits on dev-B (0.80 x 47 = 38 vs 23). Est. macro-F1 gain 0.01-0.03 (est., rests on that count; present is one of three states). Risk: checkpoint was fine-tuned at 1024; behaviour at 8k is unmeasured in any source found (mmBERT card gives no accuracy at 8k). This is the cheapest test and should go first.
- Fit on T4: yes for inference.

### 2b. Chunked reading, max-pooling over window logits
- Change: split the call into overlapping windows of 768 state tokens (stride ~512), run the Laya head per window, take max over windows per (finding, state) for present and absent logits, then re-calibrate with the existing temperature step on dev.
- Compute: inference ~ (calls x windows). For a call with 3 windows, est. 3x the current forward cost. Training: none if used as inference-only; if the head is retrained on windows, Kaggle ~1.5-2 h per seed (est., same data as now).
- CPU latency: est. ~1.5-2x per call for the median call (most calls fit in 1 window; est.), 3-4x for the longest.
- $ cost: $0. Engineer-days: 1-1.5 (window logic, pooling, dev fit, tests).
- Expected gain: attacks the same 15 present hits as 2a. Est. +0.01-0.03 macro-F1. Max-pooling over present logits biases toward false present (invented present on dev-B is 10/2105 short and 3/310 long; watch this). Evidence: LAAT/MHLAT-style attention over long documents (arXiv 2007.06351, 2309.08868), but those are clinical notes, not dialogue.
- Risk: pooling may raise invented presents; needs calibration on dev-B, and dev-B is only 16 long calls, so the CI will be wide.

### 2c. Label-attention head on mmBERT over the full call (8k), one pass per call
- Change: replace the question-head with a per-finding attention head (LAAT-style: one attention vector per finding over token states, one 3-way output per finding). Evidence per finding comes for free as the attention argmax turn.
- Compute: training at 8k tokens on T4. Batch 1-2 with grad-accum 8-16 and gradient checkpointing. Est.: 2-4 GPU-h per seed for 3 epochs on the ~32k-item synthetic set (est.: scaled from 1-2 h at 1024; attention cost is ~quadratic, but at 8k the FFN still dominates for mmBERT-base; this is the largest uncertainty). 3 seeds = 6-12 GPU-h = 20-40% of one week's 30 GPU-h quota (est.).
- T4 memory (est.): weights fp32 1.3 GB; AdamW + grads ~3.9 GB more; activations at batch 1 x 8192 with checkpointing ~2-4 GB. Total ~7-9 GB: fits 16 GB. Without checkpointing it does not fit at 8k.
- CPU latency: one pass per call. Est. 1-2.5 s per 8k-token call on 4 cores (est.; the repo's 320 ms per call is for the 1024 head; scale ~ tokens x layers). Verify on the local machine with `experiments/latency_live.py`.
- $ cost: $0 (Kaggle). Azure: $0 (no LLM calls).
- Engineer-days: 3-4 (new head, collate with 8k, attention-to-turn export, tests, dev bench).
- Expected gain: present (long calls) gain as in 2a/2b, plus a cleaner per-finding evidence signal. Est. +0.02-0.04 macro-F1 for the combined change. Absent is not fixed by this alone (absent misses are not mostly in long calls).
- Risk: the synthetic grammar drives training; real calls cannot be used for training (PI rule). The label-attention head has more parameters in the head, so it may overfit the grammar's phrasings faster. Measured by synth-test vs probe v2 gap.

---

## 3. Head design: turn-awareness, speaker tokens, question-answer pairing (absent recall)

Absent F1 is 0.649, the weakest state. Diagnosis in the repo: 9 of 10 missed absents read as not-discussed with p(N) >= 0.93, i.e. Laya does not link a doctor question to the caller's short "no". Architecture fixes target that link.

### 3a. Retrieval-then-read: pair each caller answer with the preceding doctor question (input pre-processing, no architecture change)
- Change: deterministic reformatting of the state. Each caller turn that is a short denial ("na", "nai", "no") is rendered next to the preceding doctor question. Plus speaker tags `[D]`, `[P]` (new tokens or text markers; no new params).
- Compute: retrain the current head on the new state format, 1-1.5 GPU-h per seed (est.: same as now). 3 seeds ~4 GPU-h.
- CPU latency: no change (same length, slightly longer state; est. +5%).
- $ cost: $0. Engineer-days: 1.5-2 (format change, test that the format survives the Laya tokenizer, retrain, bench).
- Expected gain: directly on absent. Est. absent F1 +0.03-0.08 (est.; rests on 9/10 missed-absent diagnosis, not on a measured result), which is roughly +0.01-0.03 macro-F1. Evidence: symptom-status extraction with speaker/status labels in dialogue (see 3b).
- Risk: rule-based pairing can mis-pair in overlapping turns, and the speech recognition noise (ASR 0.15) may break denial detection. Test on ASR-noised synth-dev.

### 3b. Speaker-aware attention (SAFE-style) and speaker-status labels
- Evidence (search summaries, not opened):
  - SAFE: speaker-aware co-attention framework for medical dialogue extraction, EMNLP 2022 (aclanthology 2022.emnlp-main.315). Speaker-aware dialogue encoder; reports symptom inference.
  - Medical-item extraction with speaker-specific statuses (Patient-Positive, Doctor-Negative), Findings-EMNLP 2023 (aclanthology 2023.findings-emnlp.888). Directly relevant: it separates who asserts a symptom and who denies it.
  - KNSE: symptom status recognition as NLI over dialogue windows, Findings-ACL 2023 (arXiv 2305.16833). Relevant idea: a per-finding hypothesis, which matches Laya's per-finding `[MASK]` scoring.
- Change: add a speaker embedding (2 types) added to token embeddings; per-finding query attention over turns (3c). Speaker-status is a head feature, not a new label.
- Compute: as 3a (1-1.5 GPU-h per seed); plus a little for the new embedding. Est. ~1.5 h per seed.
- CPU latency: est. +0-5%.
- $ cost: $0. Engineer-days: 2-3.
- Expected gain: est. +0.01-0.03 macro-F1 if combined with 3a; alone est. less than 3a. These are literature-based estimates; no direct test found.
- Risk: MedDG was not found in the searches; the dataset cited in the brief was not located, so its numbers are not used here. Speaker-aware gains in the literature are for extraction, not 3-way status.

### 3c. Per-finding label-query cross-attention (finding name as query)
- Change: each of the 23 findings gets a learned query (or the finding's text embedding) that attends over the token states; output is 3 logits per query. This is the LAAT/MHLAT idea applied to Laya (search summary: MHLAT arXiv 2309.08868; OPD-LM-LAAT arXiv 2312.13533).
- Compute: same as 2c (2-4 GPU-h per seed at 8k; 1-1.5 at 1024). Combined with 2c; do not run separately.
- T4 memory: ~same as 2c. CPU latency: one pass per call, plus 23 small attention reads (negligible).
- Engineer-days: included in 2c.
- Expected gain: est. +0.01-0.03 macro-F1 (absent-focused). Evidence: LAAT beat CAML-style attention on clinical notes (Vu et al., IJCAI 2020, arXiv 2007.06351, search summary). No dialogue result.
- Risk: learned queries can collapse to the same attention pattern across findings; check per-finding attention entropy.

---

## 4. Small decoder LLMs with LoRA or QLoRA as a classifier (replacement or ensemble member)

Candidates and sizes (all HF ids verified by name only; licences to check on each card):

| Model | HF id | Params | Context | License (est.: verify) |
|---|---|---|---|---|
| Qwen2.5-0.5B | `Qwen/Qwen2.5-0.5B` | 0.5B | 32k | Apache-2.0 |
| Qwen2.5-1.5B | `Qwen/Qwen2.5-1.5B` | 1.5B | 32k | Apache-2.0 |
| Gemma 3 1B | `google/gemma-3-1b-pt` | 1B | 32k | Gemma terms |
| Llama 3.2 1B | `meta-llama/Llama-3.2-1B` | 1.2B | 128k | Llama 3.2 community |
| Llama 3.2 3B | `meta-llama/Llama-3.2-3B` | 3.2B | 128k | Llama 3.2 community |
| Bangla-tuned: LilTii 0.6B | `Polygl0t/LilTii-0.2` (search summary: HF blog Polygl0t/liltii; id to verify) | 0.6B | — | check card |

Bangla evidence (search summaries; numbers as reported):
- LilTii blog NPM composite: LilTii 0.6B **9.63**; Qwen3-0.6B 6.28; Qwen2.5-1.5B 9.36; Gemma-3-1b-it 8.3; Llama-3.2-1B-Instruct 7.74; Qwen2.5-0.5B 6.04; BanglaLLama-3.2-3B 2.86. Composite, not a classification benchmark.
- BD-SHS (Bengali hate speech, PEFT study, arXiv 2510.16985): Llama-3.2-3B F1 **92.23%**, Gemma-3-4B **80.25%** (authors suggest Gemma's tokenizer is less suited to Bengali). Decoders were fine-tuned as classifiers.
- BanglaBBQ: Qwen3-4B counter-stereotype accuracy dropped on Bangla (arXiv 2610.24764). Qwen3 Bangla evidence is third-party and task-specific.
- No head-to-head Gemma 3 vs Qwen 3 Bangla classification result was found.

### 4a. LoRA classifier on Qwen2.5-0.5B or Llama 3.2 1B (sequence-classification head, not generation)
- Change: `AutoModelForSequenceClassification` with LoRA (r 16) on attention and MLP, classification head outputting 23x3 (or 23 x 3 via multi-head). Same synthetic data as now.
- Fit on T4 16 GB (est.): 0.5B fp16 weights ~1 GB; LoRA + activations at 1024 tokens batch 8 with grad checkpointing ~6-9 GB. 1B in 4-bit QLoRA ~6-10 GB. Kaggle writing-model card reports ~8-10 GB peak with 8-bit for a 0.5B model (search summary; different task).
- Training time (est.): 0.5B classifier at 1024 tokens, 3 epochs of 32k items. Search summaries: 6-15 min for small runs; 2-4 h for longer runs. For this dataset, estimate **1.5-3 GPU-h per seed** for 0.5B, 3-5 for 1B. Per 3 seeds: 4.5-9 GPU-h (0.5B) or 9-15 (1B).
- Tokens: Bangla tokenizers in Qwen/Gemma/Llama are less efficient than mmBERT's 256k vocab (est. 2-4x more tokens per Bangla word; not measured here). That pushes a 768-token state budget down by the same factor. This is the main drawback for this task.
- CPU latency after int8/GGUF quantization (est.): 0.5B ~ 2-4x the mmBERT-base 1024 forward on 4 cores; 1B ~ 5-10x. Verify with `llama.cpp` or ONNX int8 on the local machine.
- $ cost: $0 (Kaggle). Azure: $0 unless used for labels.
- Engineer-days: 3-5 (LoRA setup, classification head, tokenizer checks, quantization, bench).
- Expected gain: uncertain. Est. -0.02 to +0.03 macro-F1 vs Laya. Evidence is mixed: LoRA decoders competitive on English classification (arXiv 2512.12677); on Bangla BD-SHS, 3B decoder beat BERT-style baselines in the search summary but no same-setup BanglaBERT number was found. No extraction-style comparison was found.
- Risk: tokenizer inflation cuts usable context; decoders may not beat an in-domain-trained encoder on 3-way status without more data; licence review needed for Gemma/Llama redistribution.

### 4b. Gemma 3 4B / Qwen3 4B
- Fit: 4B in 4-bit QLoRA ~ 8-10 GB; training 8-12 GPU-h per seed (est.). CPU latency after quantization ~ too slow for a local CPU target (est. 10x+ the encoder). Evidence in Bangla (BD-SHS: Gemma-3-4B 80.25 < Llama-3.2-3B 92.23) argues against it.
- Verdict: do not run.

**Ranking for decoders:** 4a with Llama 3.2 1B or Qwen2.5-1.5B as an ensemble member is the only decoder option that might pay. Expected value is low for this budget.

---

## 5. Ensembling and seeds

Current: 2-3 seeds of the same architecture (`r3n` seeds 0 and 1 averaged at probability level per the truncation check).

| Option | Kaggle GPU-h | Est. gain (macro-F1) | Basis |
|---|---|---|---|
| 3 seeds -> 5 seeds, same recipe | +1.5 h per extra seed at 1024 (~ +3 h for 2 more) | +0.003-0.01 (est.) | Seed variance and averaging; no seed-variance number for this repo was found in the repo docs I opened, so the gain is an estimate |
| mmBERT (Laya head) + BanglaBERT-base (plain head, `bert-train`), average probabilities | +1.5 h per BanglaBERT seed (est.); 2 seeds = 3 h | +0.01-0.02 (est.) | Different family and tokenizer; the bert_baseline code already exists. Averaging probabilities is the same operation the repo uses for seeds. |
| + mDeBERTa-v3-base third member | +2-3 h per seed (est.) | +0.00-0.01 more (est.) | Diminishing; slower than mmBERT |

Evidence for ensembling gains: general (not Bangla-specific) ensembling literature; no published Bangla ensemble number was found. These gains are estimates.

Fit check: an ensemble of mmBERT (1024, 322M) + BanglaBERT-base (512, 110M) on CPU costs the sum of both forwards. Est. 1.3-1.5x current CPU latency. Still under a second per call for short calls (est.).

CPU latency rule: the live app must run locally on CPU. Keep the ensemble to two encoders.

---

## 6. Adjacent option, not a base-model change: route uncertain cells to Jev

Included because the brief asks for accuracy changes and it is the largest single gap (Laya 0.833 vs Jev 0.906 on the same test set).
- Change: use Laya's calibrated probability per cell; send only low-margin cells to the hosted Jev reader. Ties to the existing `fusion_weight_model` path.
- Cost: `docs/model_cards.md` reports $0.000036 per Jev call (one call; 2.5 s). Est.: 20-30% of cells routed would be ~ $0.01 per call-set; negligible. Routing rule: PI rule says OpenRouter only for Jev, which this is.
- CPU latency: adds hosted latency (~2.5 s per routed call; est.).
- Engineer-days: 2-3. Expected gain: est. close the gap partially; no measurement exists yet. Evidence: `docs/model_cards.md` only (one smoke test, informal probe 17/18 vs Laya 8/18; not a study).
- Risk: Jev is English-primary and reads literally (model card). It has confident misses. Needs a dev-B check before use.

---

## 7. Ranked plan (estimates; order by value per GPU-hour and per engineer-day)

| Rank | Change | Kaggle GPU-h (per seed x seeds) | T4 16GB fit | CPU latency impact (est.) | $ | Eng-days | Est. macro-F1 gain | Basis |
|---|---|---|---|---|---|---|---|---|
| 1 | 2a: Laya at `max_len=8192`, inference only | ~0.1 total | yes | 2-4x on long calls | $0 | 0.5 | +0.01-0.03 | Truncation counts; no 8k accuracy in literature |
| 2 | 3a: pair denials with doctor question + speaker tags | 1-1.5 x 3 = 3-4.5 | yes | ~ +5% | $0 | 1.5-2 | +0.01-0.03 (absent) | 9/10 missed-absent diagnosis; speaker-status literature |
| 3 | 2b: chunked max-pool reading (inference only) | ~0.3 (eval) | yes | 1.5-2x median; 3-4x longest | $0 | 1-1.5 | +0.01-0.03 | Same counts as 2a; LAAT-type pooling |
| 4 | 2c+3c: label-attention head over full 8k call | 2-4 x 3 = 6-12 | yes with checkpointing (~7-9 GB est.) | 1-2.5 s per long call (est.) | $0 | 3-4 | +0.02-0.04 (with 3a) | LAAT evidence (clinical notes); no dialogue result |
| 5 | 1b: BanglaBERT-base via existing `bert-train`, ensemble with mmBERT | 1.5 x 2 = 3 | yes (110M) | ~1.3-1.5x | $0 | 1 (code exists) | +0.01-0.02 (ensemble) | BLUB/XNLI-bn numbers (README via search) |
| 6 | Seeds 3 -> 5 | 1.5 x 2 = 3 | yes | 0 | $0 | 0.2 | +0.003-0.01 | General |
| 7 | 4a: LoRA classifier Llama 3.2 1B or Qwen2.5-0.5B | 1.5-3 x 3 (0.5B); 3-5 x 3 (1B) | yes (0.5B); yes with 4-bit (1B) | 2-4x (0.5B), 5-10x (1B) | $0 | 3-5 | -0.02 to +0.03 | Mixed Bangla evidence; tokenizer inflation |
| 8 | 1d: mDeBERTa-v3-base member | 2-3 x 2 | yes | ~1.3x | $0 | 1-2 | +0.00-0.01 | XNLI 79.8 avg, not Bangla |
| 9 | Jev routing of low-margin cells | 0 | n/a | +2.5 s per routed call | ~$0.01 per call-set (est.) | 2-3 | Not measured (gap to 0.906) | Model card |
| - | Reject: XLM-R large, EuroBERT, ModernBERT, Gemma 3 4B / Qwen3 4B | — | — | — | — | — | — | No Bengali (EuroBERT, ModernBERT); too slow and weak Bangla (4B) |

Recommended sequence for the next Kaggle quota week (est. 30 GPU-h total):
1. Rank 1 (dev-only inference, ~0.1 GPU-h). Decides whether the 8k window is usable with the current checkpoint.
2. Rank 2 (3 seeds, ~4 GPU-h). This targets absent, the weakest state.
3. Rank 5 (BanglaBERT-base via `bert-train`, 2 seeds, ~3 GPU-h). Cheap cross-family test.
4. Only then rank 4 (label-attention 8k head, ~9 GPU-h), if rank 1 shows long-context value.

Total estimate for steps 1-4: ~16-17 GPU-h, about half a week's quota. Engineer-days: ~5-6.

---

## 8. Risks and limits (all sections)

- **Synthetic-only training.** All training is on the synthetic grammar. Any architecture gain may be a grammar artefact. Judge every change on probe v2 (hand-written) and synth-test, and report both. Real calls stay dev/test only.
- **Small dev-B long-call sample.** dev-B has 16 long calls (47 present cells). Any 8k or chunking result has a wide CI. Confirm with bootstrap intervals from `triage bench`.
- **Macro-F1 averaging.** README defines macro-F1 per state; an absent gain of 0.05 moves the overall macro-F1 by about one third of that (est.). Check the averaging in the README before quoting a gain.
- **No Bangla-specific encoder benchmark for mmBERT.** Its Bangla quality is inferred from token counts only.
- **Timing estimates.** Every GPU-hour and latency number above is an estimate, scaled from the repo's 1-2 h (1024, T4) training time and one 320 ms CPU measurement. Measure before planning a quota week.
- **Licences.** Gemma and Llama models have use terms that need a check before redistribution of weights. BanglaBERT and LilTii licences are not verified in this session.
- **Search-summary sources.** The BLUB, XNLI-bn and BD-SHS numbers came from search-result summaries, not the primary papers or model cards. Re-open csebuetnlp/banglabert, arXiv 2101.00204, and arXiv 2510.16985 before quoting them in the paper.
- **Kaggle quota.** Quota is ~30 GPU-h per week per the search summaries. Conflicting reports say the P100 was retired (Sept 2026) and T4s are the default; the T4 memory is 15-16 GB (sources disagree). Check the Kaggle settings page before planning.

---

## Sources

- mmBERT: arXiv 2509.06888 (https://arxiv.org/abs/2509.06888); card https://huggingface.co/jhu-clsp/mmBERT-base; ICML 2026 poster https://icml.cc/virtual/2026/poster/62254
- Laya: https://huggingface.co/convaiinnovations/laya (via earlier notes and search)
- BanglaBERT: arXiv 2101.00204 (https://arxiv.org/pdf/2101.00204); repo https://github.com/csebuetnlp/banglabert (search summary)
- EuroBERT: arXiv 2503.05500 (https://arxiv.org/abs/2503.05500) (search summary; Bengali absent from its language list)
- mDeBERTa-v3: DeBERTaV3 arXiv 2111.09543 (https://arxiv.org/pdf/2111.09543); model card https://huggingface.co/microsoft/mdeberta-v3-base (search summary)
- LAAT: Vu et al., IJCAI 2020, arXiv 2007.06351 (https://arxiv.org/pdf/2007.06351); MHLAT arXiv 2309.08868; OPD-LM-LAAT arXiv 2312.13533 (search summaries)
- SAFE speaker-aware: https://aclanthology.org/2022.emnlp-main.315.pdf (search summary)
- Speaker-status medical-item extraction: https://aclanthology.org/2023.findings-emnlp.888.pdf (search summary)
- KNSE: arXiv 2305.16833 (https://arxiv.org/pdf/2305.16833) (search summary)
- BD-SHS PEFT Bengali: arXiv 2510.16985 (https://arxiv.org/pdf/2510.16985) (search summary)
- LilTii (Bangla decoder LM, NPM table): https://huggingface.co/blog/Polygl0t/liltii (search summary)
- LoRA decoder vs BERT (English): arXiv 2512.12677 (https://arxiv.org/pdf/2512.12677) (search summary)
- Kaggle GPU quota: secondhand guide pages (e.g. https://fastero.com/blog/kaggle-gpu); official Kaggle page not opened
- Repo: `src/triage/finetune.py`, `src/triage/bert_baseline.py`, `src/triage/adapters.py`, `src/triage/__main__.py`, `docs/finetune_laya.md`, `docs/model_cards.md`, `research_notes/Improving Laya absent detection/truncation_check.md`, `research_notes/Improving Laya absent detection/architecture_and_context.md`

## Gaps (not answered by any source found)

- Bangla accuracy of mmBERT-base, XLM-R, mDeBERTa on any clinical or extraction task: not found.
- Any 2025-2026 Bangla result on IndicXTREME or BLUB for mmBERT: not found.
- Accuracy of mmBERT or Laya at 8192 tokens: not found.
- Latency numbers for 8k encoders or LoRA decoders on CPU: not found; all latency figures are estimates.
- MedDG dataset symptom-status numbers: not located in the search.
- Gemma 3 vs Qwen3 Bangla classification head-to-head: not found.
- Whether BanglaBERT accepts >512 tokens: not verified.
