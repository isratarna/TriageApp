# Architecture and context options for long Bangla call transcripts (Laya absent-detection)

Scope: ideas only, no implementation. Every fact below comes from a source opened in this session. Items without a source are listed under Gaps. Hosted-LLM comparison numbers (0.906) and the repo's own 0.833 / 0.773 results are taken from the task brief, not re-verified.

## 1. mmBERT and context length

### Takeaway
mmBERT-base natively supports 8,192 tokens and includes Bengali in pretraining, so a longer window is available without a new backbone. The Laya typed-decision checkpoint is trained at 1,024 tokens, so using 8,192 with it needs a check. The published mmBERT results are GLUE/XTREME/MTEB averages, and none are Bangla-specific.

### Cited Findings
- mmBERT-base: 307M total parameters, 110M non-embedding; max context 8192 tokens; 1800+ languages named on the card — [jhu-clsp/mmBERT-base model card](https://huggingface.co/jhu-clsp/mmBERT-base)
- mmBERT-small: 140M total parameters, 42M non-embedding — [arXiv 2509.06888 HTML](https://arxiv.org/html/2509.06888)
- Paper: Marone et al., "mmBERT: A Modern Multilingual Encoder with Annealed Language Learning," arXiv:2509.06888 (submitted 8 Sep 2025), 3T+ tokens — [arXiv abstract](https://arxiv.org/abs/2509.06888); author list and arXiv ID from [WebSearch result](https://arxiv.org/abs/2509.06888)
- Bengali is in the training mix: `ben` has 6.5B pretraining tokens (0.33%), 3.9B mid-training, and 12.8B total across phases (Table 9, Appendix D) — [arXiv 2509.06888 HTML](https://arxiv.org/html/2509.06888)
- Only South Asian evaluation in the paper: Hindi XNLI, mmBERT small 67.9, base 71.1 (Table 7). No Bengali-specific evaluation — [arXiv 2509.06888 HTML](https://arxiv.org/html/2509.06888)
- Averages, mmBERT-base vs XLM-R-base: GLUE 86.3 vs 83.3 (Table 2); XTREME 72.8 vs 70.4 (Table 3); MTEB v2 English 53.9 vs 52.0; MTEB v2 multilingual 54.1 vs 52.4; CoIR 42.2 vs 33.6 — [arXiv 2509.06888 HTML](https://arxiv.org/html/2509.06888)
- The paper reports no accuracy results at 8,192 tokens. Its only 8K content is a speed comparison ("mmBERT can perform at up to 8192 tokens", Figure 3) — [arXiv 2509.06888 HTML](https://arxiv.org/html/2509.06888)
- Laya multilingual is built on mmBERT-base (22 layers, 256k vocab, 322M total). Its input is 1,024 tokens by default and up to 8,192 when `max_len=8192` is passed explicitly — [convaiinnovations/laya model card](https://huggingface.co/convaiinnovations/laya)
- Laya typed-decisions: 421M parameters, ModernBERT-large base, `max_len` 1,024, `head_max_len` 256 (so state window = 768). Its reported accuracy is 0.766 on its own benchmark (2,000 decisions, 400 cases), and it was fine-tuned on that benchmark's training split — [convaiinnovations/laya model card](https://huggingface.co/convaiinnovations/laya)
- Laya's question-head design: each option is scored at its own `[MASK]` token and softmaxed per question. The answer space is set at request time, so new schemas need no retraining. The token budget is split as `head_max_len` (question) and `max_len - head_max_len` (state) — [convaiinnovations/laya model card](https://huggingface.co/convaiinnovations/laya)
- Laya calibration: one temperature per (question type, option count) cut mean ECE from 0.466 to 0.081 for `laya` and from 0.314 to 0.106 for `laya-multilingual` — [convaiinnovations/laya model card](https://huggingface.co/convaiinnovations/laya)
- ModernBERT: native 8192-token sequence length, 2T training tokens, described as English and code focused with no language list on the abstract page — [arXiv 2412.13663](https://arxiv.org/abs/2412.13663). Note: the abstract does not state the language mix, so the English-only claim is not confirmed by this source.

### Inferences
- The 768-token state window is a checkpoint setting (`max_len=1024`, `head_max_len=256`), not a hard architectural limit. The Laya multilingual card says 8,192 is a supported option. The typed-decision checkpoint was fine-tuned at 1,024, so the first test is a longer-window inference run on the current checkpoint, with the dev-A/dev-B split as the check. If it degrades, the lost-left-context problem is a fine-tuning problem.
- Fine-tuning plain mmBERT-base (or ModernBERT-style) as a per-finding classifier over the full call is the cleaner route for a 6k–10k-token call. It avoids the question-head budget and lets evidence attention run across the whole call. Whether it beats the Laya head is an empirical question that depends on training data size, and real calls cannot be used for training (PI rule).
- Full attention at 8,192 tokens is more expensive than at 1,024. Chunking the call into overlapping windows of about 768–1,024 tokens with max-pooling over per-window logits would keep the cost close to the current pipeline.

### Gaps
- No source gives mmBERT Bangla-specific accuracy. Bangla quality is inferred from Table 9 token counts only.
- No source reports mmBERT accuracy at 8,192 tokens, so the long-context quality is unmeasured in the literature.
- Whether mmBERT-base has the same 1,024-trained behaviour when run at 8,192 with the Laya head is not reported anywhere I could open.

## 2. Input designs (cross-encoder vs multi-finding head, markers, retrieval, windows)

### Takeaway
The sources opened cover two relevant designs: Laya's per-option `[MASK]` scoring for typed questions, and LAAT's per-label attention for multi-label classification. Neither was tested on call transcripts. Retrieval-then-read and turn markers are plausible but unsourced here.

### Cited Findings
- Laya scores each option at its own `[MASK]` token and softmaxes within a question. This is a single pass per state with many questions, which is the "one pass, many heads" option — [convaiinnovations/laya model card](https://huggingface.co/convaiinnovations/laya)
- LAAT (Vu et al., IJCAI 2020; arXiv 2007.06351): label-wise attention over the document representation, with one attention vector and one binary classifier per label. Designed for long, variable-length clinical notes; reported to beat CAML-style attention on the same BiLSTM encoder — [arXiv 2007.06351 (via arXiv listing)](https://arxiv.org/pdf/2007.06351); summary via [MDPI survey](https://www.mdpi.com/2076-3417/15/16/8872). Name check: the VT thesis uses other expansions of "LAAT"; cite the Vu et al. paper.
- MHLAT (multi-hop label-wise attention) and OPD-LM-LAAT extend LAAT to pretrained LM encoders — [arXiv 2309.08868](https://arxiv.org/pdf/2309.08868); [arXiv 2312.13533](https://arxiv.org/pdf/2312.13533)

### Inferences
- A label-attention head on mmBERT over the full call gives one pass per call and one attention distribution per finding. Each finding's attention map can then point at its evidence turn. This is the natural way to get evidence without a separate span model.
- A cross-encoder (finding as a question, one pass per finding, 23 passes per call) costs about 23x the encoder time. At 320 ms per call now, that is too slow for the T4 target unless the passes are batched and the state is cached.
- Turn markers and speaker tags are cheap to add as tokens (`[D]`, `[P]`). Whether they help is untested here.
- Retrieval-then-read: keep each caller "no" line with the preceding doctor question. This matches the failure mode in the brief (absent findings are the weakest class) and can be a deterministic pre-processing step, not a model.

### Gaps
- No source opened compares cross-encoder vs label-attention on transcripts or on negation.
- No source opened tests speaker tags, sliding-window max pooling, or entity markers for clinical dialogue.

## 3. Evidence / rationale supervision (span + 3-way label)

### Takeaway
No source was opened on evidence-span supervision for this task. The Laya head's calibration result shows that calibrated decisions can be improved after training, which is a separate lever from span labels.

### Cited Findings
- Laya trains with RLCD (a strictly proper scoring rule with REINFORCE and group-mean baseline) and calibrates per (question type, option count) — [convaiinnovations/laya model card](https://huggingface.co/convaiinnovations/laya)

### Inferences
- Auxiliary evidence-turn loss is plausible: tag the turn(s) that support each finding's label and train an attention or turn-classifier head. The label-attention head above gives this for free, since per-finding attention can be supervised with the evidence turn.
- For negation, the evidence turn is usually the doctor question plus the caller "no". Supervising that pair directly targets the weakest class. This is a hypothesis, not a result.

### Gaps
- No opened source reports whether evidence supervision reduces invented positives or improves absent F1. The brief's claim that span supervision helps is unverified here.
- Annotation: span labels require clinician or annotator time, and the PI rule says no doctor is available for labels. Span supervision would need either LLM-generated evidence (with the caveats in Section 6) or an annotator pass, and that needs PI approval.

## 4. Alternative backbones

### Takeaway
BanglaBERT (ELECTRA-style, Bangla-only, 27.5 GB corpus) is about tied with XLM-R large on the BLUB benchmark and has a 335M large variant. Among small decoder LLMs, Bangla ability is weak at 0.5–1.5B and uneven at 4B+, so an encoder is the safer base for structured classification at this latency.

### Cited Findings
- BanglaBERT: ELECTRA-style, pretrained on about 27.5 GB of Bangla text ("Bangla2B+"), introduced Bangla Language Understanding Benchmark (BLUB); Findings of NAACL 2022 — [arXiv 2101.00204](https://arxiv.org/pdf/2101.00204); [csebuetnlp/banglabert repo](https://github.com/csebuetnlp/banglabert)
- BLUB supervised average: BanglaBERT base 77.09, XLM-R large 76.79, BanglaBERT large (335M) 78.43 — [csebuetnlp/banglabert README](https://github.com/csebuetnlp/banglabert) (numbers as reported in a WebSearch summary of the README; re-open before citing in the paper)
- Bangla NLI (BLUB setup): XLM-R large 82.40%, BanglaBERT 82.80%, BanglaBERT large 83.41% — same README, same caveat
- BanglaBERT's own earlier-version NLI: 80.87% vs XLM-R 75.02%, on a different dataset — [arXiv 2101.00204 v1](https://arxiv.org/pdf/2101.00204v1)
- Small Bengali-tuned decoder LM: LilTii v0.2 (0.6B) scores NPM 9.63 vs Qwen3-0.6B 6.28, and on Bangla MMLU 0.26 vs 0.29 (Qwen3 higher). The NPM and BoolQ-BN results are close to a tie. — [Hugging Face blog: LilTii](https://huggingface.co/blog/Polygl0t/liltii)
- Other sizes from the same NPM table: Qwen2.5-1.5B 9.36; Gemma-3-1b-it 8.3; Llama-3.2-1B-Instruct 7.74; Qwen2.5-0.5B 6.04; BanglaLLama-3.2-3b 2.86 — [LilTii blog](https://huggingface.co/blog/Polygl0t/liltii). NPM is a single composite; not a classification benchmark.
- Qwen3 Bangla evidence is third-party and task-specific: Qwen3-32B scored 13.98% on perturbed Bangla math (GSM-Plus-BN, [arXiv 2607.13248](https://arxiv.org/pdf/2607.13248)); Qwen3-4B's counter-stereotype accuracy dropped on Bangla (BanglaBBQ, [arXiv 2610.24764](https://arxiv.org/pdf/2610.24764)). No official Qwen language-support statement was opened.
- Decoder LoRA vs BERT: on English classification, LoRA-tuned decoders are reported as competitive with or above domain BERT with far fewer trainable parameters ([arXiv 2512.12677](https://arxiv.org/pdf/2512.12677)); on a low-resource Marathi annotation task, fine-tuned BERT stayed relevant for Indic languages ([search summary; no direct URL opened]); on Danish offensive-language detection, LoRA LLMs beat fine-tuned BERT baselines ([arXiv 2611.09506](https://arxiv.org/html/2611.09506)). Evidence is mixed and none is an extraction task.

### Inferences
- Among the encoders with Bangla results in the sources, BanglaBERT and XLM-R large are about tied on BLUB. BanglaBERT is Bangla-only. Its maximum input length was not checked in the opened sources, so the long-call fit is unverified; mmBERT's 8K window is the only long-context option confirmed here.
- Gemma 3 1B, Qwen2.5 1.5B and Llama 3.2 1B are the realistic small decoders for Bangla; 0.5–1B models with LoRA classifiers would be about the same latency class as the current 322M encoder, but no latency number for a LoRA decoder on a T4 was opened.
- The brief's Gemma 3 4B and Qwen 3 4B options are likely too slow for sub-second per 23-finding call on a T4 unless generation is avoided (classifier head, not generation).

### Gaps
- No source opened gives XLM-R large, mDeBERTa-v3, multilingual-e5 or Gemma 3 results on a Bangla clinical or extraction task.
- No latency numbers for mmBERT-base, BanglaBERT or LoRA-decoder classifiers at 6–10k tokens were found.
- The BanglaBERT NLI numbers are from the README (secondhand); the paper's Table is not opened.

## 5. Ensembles, cascades and abstention

### Takeaway
Laya's calibration refit is the one cited method here for abstention-ready probabilities. Routing uncertain cells to a hosted LLM is a standard cost trade-off, but no source on it was opened.

### Cited Findings
- Per-(question type, option count) temperature calibration cut Laya ECE sharply — see Section 1 (model card)
- Laya's typed-decision accuracy (0.766) is below the brief's hosted LLM at 0.906, and its soft accuracy (0.471) is lower than the Jev 1.13.0 reference (0.580) on the same benchmark — [convaiinnovations/laya model card](https://huggingface.co/convaiinnovations/laya)

### Inferences
- Use calibrated per-cell probability from Laya (or the new encoder) to route only the low-margin cells to the hosted LLM. Cost scales with the number of uncertain cells, not with calls, so this is the cheapest route to the 0.906 level.
- Lexicon plus model ensemble: the brief says the smart (lexicon-selected) variant scored worse (0.773 vs 0.833), so lexicon-only evidence selection is not a good ensemble input. A lexicon as a negation-cue feature on top of the full-call model is a different and untested idea.

### Gaps
- No source opened on cascade thresholds, selective prediction, or LLM-routing cost curves for clinical extraction.

## Summary of what to test first (ideas only)
1. Run the current Laya head at `max_len=8192` on the dev-A split with no retraining, to see whether the 768-token window is the bottleneck (cheapest check).
2. A label-attention head on mmBERT-base over the full call, one pass per call, with the per-finding attention checked against evidence turns.
3. Retrieval-then-read with the caller "no" paired to the previous doctor question, as a pre-processing step on the current model.
4. Route low-margin cells to the hosted LLM based on Laya's calibrated probabilities.

## Sources opened
- https://huggingface.co/jhu-clsp/mmBERT-base
- https://huggingface.co/convaiinnovations/laya
- https://arxiv.org/abs/2509.06888
- https://arxiv.org/html/2509.06888
- https://arxiv.org/abs/2412.13663
- https://huggingface.co/blog/Polygl0t/liltii
- https://github.com/csebuetnlp/banglabert (via search summary of README; not opened directly)
- https://arxiv.org/pdf/2101.00204 (search summary only)
- https://arxiv.org/pdf/2007.06351 (search summary only)
- https://www.mdpi.com/2076-3417/15/16/8872 (search summary only)
- https://arxiv.org/pdf/2512.12677 (search summary only)
- https://arxiv.org/html/2611.09506 (search summary only)
