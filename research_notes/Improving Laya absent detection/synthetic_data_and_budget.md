# Synthetic data generation, label quality and API budget for the Bangla call-reading classifier

Scope: how to spend a generous LLM API budget on better synthetic training data (23 fever-rash symptoms x present / absent / not discussed; Bangladesh and Kolkata dialects). Constraints kept in mind: no real-call text in generator prompts, no clinicians or native-speaker raters, Claude only via an Anthropic key.

Verification note: sources marked [abstract] were opened and read; [snippet] were seen only in search results and not opened. Prices marked UNVERIFIED could not be read from an official page.

---

## 1. Generation strategies

### Takeaway
There is no direct published evidence for the exact recipe (minimal-pair flips of negated clinical findings in Bangla). The closest evidence supports three things: counterfactual minimal-pair revisions improve robustness to spurious cues, persona/attribute conditioning is the standard way to get diversity, and LLM-written synthetic clinical dialogue can be faithful only with an explicit planning/checklist step.

### Cited Findings
- Counterfactually-augmented data: humans revised each document to a counterfactual label while keeping it coherent and avoiding unnecessary changes; classifiers trained on the original data failed on the revised data and vice versa, and classifiers trained on the combined data were less sensitive to spurious cues (e.g. genre) — [Kaushik et al., arXiv:1909.12434 abstract](https://arxiv.org/abs/1909.12434) [abstract]. The abstract reports no numbers and does not mention negation; the negation analysis is only in the full paper, which I did not open.
- NoteChat (synthetic patient-physician dialogue from clinical notes): a Planning module extracts clinical concepts (MedSpaCy, QuickUMLS) into a checklist that is updated each roleplay round; the authors report roleplay alone "can hallucinate or repeat earlier utterances", which motivated Planning. Two gpt-3.5-turbo agents roleplay; a Polish step applies 10 expert rules for 2 iterations — [NoteChat arXiv:2310.15959](https://arxiv.org/html/2310.15959) [abstract/html].
- NoteChat ablation: removing the checklist and Planning lowered win rate (GPT-4 judge 32% vs 68%; humans 38% vs 62%) — same source.
- NoteChat faithfulness: concept-F1 vs ground truth was 49.68 (NoteChat), 46.23 (ChatGPT), 55.17 (GPT-4); the authors note higher factuality can come from higher extractiveness (copying the note), which makes dialogue less natural — same source.
- NoteChat limitations stated by the authors: human evaluation set too small (50 samples, 5 experts, 10 crowd raters); crowd raters untrained; HIPAA/privacy concern with clinical notes — same source.
- Self-Instruct: generate instructions, inputs and outputs from the model, filter invalid/near-duplicate samples, finetune; 33% absolute improvement on Super-NaturalInstructions for vanilla GPT-3 — [Self-Instruct arXiv:2212.10560](https://arxiv.org/abs/2212.10560) [abstract]. Not a medical or classification result.
- Evol-Instruct: an LLM rewrites instructions step by step into harder ones; WizardLM reached "more than 90% capacity of ChatGPT on 17 out of 29 skills" in GPT-4 automatic evaluation — [Evol-Instruct arXiv:2304.12244](https://arxiv.org/abs/2304.12244) [abstract]. The transferable idea is "evolve an existing example" (the minimal-pair flip is a narrow form of this), but evolution operations are described only in the full paper.
- Persona Hub: a collection of 1 billion personas curated from web data, used to synthesize math, instructions, knowledge texts, NPCs and tools — [Persona Hub arXiv:2406.20094](https://arxiv.org/abs/2406.20094) [abstract]. Work-in-progress paper; no downstream numbers on the abstract page. Persona conditioning is a diversity lever, not shown to fix label-specific errors.
- Dialect-conditioned generation: a Bengali dialect study translated 400 standard questions into 4,000 sets across nine dialects (Barishal, Chittagong, Kishoreganj, Mymensingh, Narail, Noakhali, Rangpur, Sylhet, Tangail) with RAG translation (Gemma-3-27B-IT) and native-annotator correction; dialect-specific LLM answers degraded most for Chittagong (5.44/10) and least for Tangail (7.68/10) — [Benchmarking Bengali Dialectal Bias, arXiv:2603.21359](https://arxiv.org/html/2603.21359v2) [html]. Relevant as evidence that dialect variants are a known weak spot for LLMs; it is an evaluation, not a generation-recipe result.
- Survey: synthetic data can be tailored to balance under-represented classes or languages, but hallucinated or biased synthetic data may not generalise, and misapplied synthetic data can increase hallucinations — [Best Practices and Lessons Learned on Synthetic Data for LMs, arXiv:2404.07503](https://arxiv.org/pdf/2404.07503) [snippet].

### Inferences
- Minimal-pair flips are the most direct tool for the absent cell: keep one call, change one finding's negation or its "not discussed" status, and keep the rest of the call fixed. Counterfactual-augmentation evidence supports this family, but the evidence is from sentiment/NLI, not clinical negation.
- A planning or checklist step (NoteChat-style) is a cheap way to make sure each of the 23 symptoms is explicitly planned before the call is written. This can be done with the label vector as the specification (specification-first).
- Persona and dialect conditioning should be attribute-sampled (age group, region, register, speaker role) rather than free-text persona prompts, to keep the generator from collapsing onto one style.
- Mixing generators (different families) reduces one-model style; no source I opened quantifies this for Bangla.

### Gaps
- No source found that tests specification-first generation, or minimal-pair negation flips, for clinical or Bangla dialogue. Treat these as untested ideas and measure them on dev-A/dev-B.
- Full texts of Kaushik et al. (negation section), Evol-Instruct (operations), and Persona Hub (pipeline) were not opened.
- Multi-generator mixing effects on Bangla: no source found.

---

## 2. Label quality and filtering

### Takeaway
LLM labels are not random noise: their error rates are class-dependent and context-dependent. The best-supported practice is to keep only labels that multiple independent judges agree on (or that a confidence measure flags as reliable) and to audit a sample of disagreements. Evidence for how much label noise hurts is mostly from text classification with BERT-scale models.

### Cited Findings
- Confident learning (Northcutt et al.): estimates the joint distribution of observed and true labels from predicted probabilities, finds likely label errors, and ranks examples so training can use the most reliable ones; on CIFAR it "exceed[s] seven recent competitive approaches" for learning with noisy labels; cleaning "moderately increase[s] model accuracy" — [arXiv:1911.00068](https://arxiv.org/abs/1911.00068) [abstract]. Assumes class-conditional noise; the page gives no numbers for text.
- Dataset Cartography: confidence and variability across epochs separate easy, ambiguous and hard examples; hard-to-learn (low confidence) examples can be used to locate mislabelled ones — [Swayamdipta et al., arXiv:2009.10795](https://arxiv.org/abs/2009.10795) [snippet; the ID was found via search and the paper page was not opened]. Follow-up work reports that replacing some ambiguous examples with easy ones trades OOD accuracy for ID accuracy [snippet].
- "Feeding LLM Annotations to BERT Classifiers at Your Own Risk" (arXiv:2504.15432): BERT trained on LLM labels gave inconsistent predictions across runs; the instability did not shrink as the labeling LLM grew; minority classes did worse; the authors suggest filtering unreliable LLM labels — [arXiv:2504.15432](https://arxiv.org/html/2504.15432) [snippet].
- SiDyP (arXiv:2505.19675): LLM label errors are context-dependent and not like random flips; a neighbourhood-based refinement reportedly adds 7.21% and 7.30% average gains on zero-shot and few-shot LLM-labelled data (authors' own numbers) — [arXiv:2505.19675](https://arxiv.org/html/2505.19675v2) [snippet].
- LLM-as-judge (MT-Bench paper): GPT-4 judges reach "over 80% agreement" with human preferences, the same level humans reach with each other; known biases are position, verbosity and self-enhancement — [arXiv:2306.05685](https://arxiv.org/abs/2306.05685) [abstract]. Mitigations are in the full paper, not opened.
- Dialect study judge choice: the primary judge was Gemini 2.5 Flash, with Gemma-3-27B-IT and GPT-OSS-20B as secondary judges; Gemini vs GPT-OSS agreement CCC = 0.861; Gemma-3 missed the agreement thresholds; the authors flag a circularity problem when the translator also judges — [arXiv:2603.21359](https://arxiv.org/html/2603.21359v2) [html].
- Distilling step-by-step: LLM rationales used as extra supervision let a 770M T5 model beat few-shot 540B PaLM on one benchmark while using 80% of the data; standard fine-tuning did not match PaLM even with 100% — [arXiv:2305.02301](https://arxiv.org/abs/2305.02301) [abstract]. Four NLP benchmarks.

### Inferences
- Use a three-way signal per call: (a) generator's intended label vector, (b) two or more independent judges, (c) a confidence or disagreement score. Drop or re-generate calls where the generator's intent and the judges disagree on any absent/present cell.
- Confident-learning-style pruning can be run on the synthetic set using the classifier's own out-of-fold probabilities, but the mislabel signal may mostly reflect generator-judge disagreement rather than true label errors. Treat pruning as a hypothesis to check on dev-A.
- Expect label noise to concentrate in the absent/not-discussed boundary; sample and audit those cells first (by the model, not by clinicians, so the audit can only be internal consistency, not clinical truth).
- Rationales (evidence spans per symptom) from a strong teacher are cheap to ask for and can be checked automatically by string match against the call text.

### Gaps
- No source quantifies how much label noise hurts a Bangla or medical classifier specifically.
- Cartography (2009.10795), SiDyP, and the BERT-instability paper were not opened in full; their numbers come from abstracts or snippets.
- No source found on whether multi-judge consensus beats a single strong judge for negation cells.

---

## 3. Distillation data (soft labels and rationales)

### Takeaway
The distillation literature supports asking a strong teacher for rationales alongside labels. I found no source on soft-label (probability) distillation for multi-label clinical classification from LLM teachers. Claude outputs can be used for generated data only through an Anthropic key, per the constraint.

### Cited Findings
- Distilling step-by-step: rationale supervision improved data efficiency; see section 2 for numbers — [arXiv:2305.02301](https://arxiv.org/abs/2305.02301) [abstract].
- Teacher options with prices are in section 5; the dialect paper used Gemini 2.5 Flash as a judge — [arXiv:2603.21359](https://arxiv.org/html/2603.21359v2) [html].

### Inferences
- Ask the teacher for a per-symptom JSON of label + quoted span. Rationales double as a free label check (the quoted span must exist and must support the label).
- Soft labels from several teachers could be averaged for absent/not-discussed cells; this is untested here.

### Gaps
- No source on soft-label distillation for this task. Ideas only.

---

## 4. Bangla generation quality across models

### Takeaway
Bangla is expensive in tokens and weaker in LLM performance than English, and the gap is partly a tokenizer effect. Dialect coverage is poor. I found no head-to-head study of which current model writes the most natural Bangladeshi or Kolkata colloquial dialogue; that must be checked on the project's own dev data with an internal rubric.

### Cited Findings
- Bengali tokenisation: Bengali fertility is 6.7-7.4 tokens per word vs about 1.3 for English; under the Llama 3 vocabulary a Bengali instance averages 811 tokens vs 146 for English (5.5x); "vocabulary composition, not size or model scale, separates Bengali tokenization cost" — [Script Fragmentation and Format, arXiv:2507.23248](https://arxiv.org/html/2507.23248) [html].
- Same paper: judge-scored English vs Bengali gap averaged over ten open models is 0.79 vs 0.63; gap narrows with scale (LLaMA judge gap 0.304 at 3B to 0.095-0.100 at 70B); format failures make exact-match misleading (response error rate for Bengali qwen2.5:72b 0.247 vs 0.009 English) — [arXiv:2507.23248](https://arxiv.org/html/2507.23248) [html]. Benchmarks there were machine-translated with GPT-4o-mini and not item-validated.
- Dialect bias: see section 1; Chittagong lowest (5.44/10), Tangail highest (7.68/10); the authors attribute this to divergence from standard Bengali and how much standard-like text is in pre-training — [arXiv:2603.21359](https://arxiv.org/html/2603.21359v2) [html].
- BenLLM-Eval: zero-shot LLMs sometimes matched fine-tuned SOTA; performance was poor in most tasks, especially for LLaMA-2-13b-chat; models tested were GPT-3.5, LLaMA-2-13b-chat, Claude-2 — [arXiv:2309.13173](https://arxiv.org/abs/2309.13173) [snippet]. Does not cover dialects.
- TituLLMs: first large pretrained Bangla LLMs (1B and 3B), about 37B tokens of natural and synthetic data, five evaluation datasets; the authors note limited gains on larger benchmarks — [arXiv:2502.11187](https://arxiv.org/abs/2502.11187) [snippet]. Not a generator for dialogue.
- Global-MMLU: 42 languages; about 28% of MMLU questions need culturally sensitive knowledge; Bangla inclusion not confirmed from the snippets — [arXiv:2412.03304](https://arxiv.org/abs/2412.03304) [snippet].
- Sadhu vs colloquial: an encoder-model study reports sharper performance drops on formal Sadhu text ("Modern Bias"); Bengali is diglossic (Sadhu vs Cholito) — [arXiv:2602.17469](https://arxiv.org/pdf/2602.17469) [snippet]. Encoder study, not generator study.

### Inferences
- Budget Bangla output at a higher token count than English. If the generator writes calls in Bengali script, assume several times the 1,500-token estimate in section 5 unless measured. Measure the real count on a sample of 20 calls before committing budget.
- Code-mixing (English drug and symptom words inside Bangla) is common in real calls; prompt for it explicitly and check the share in output.
- Failure mode to check: formal Sadhu drift. Add a register check (e.g. a Cholito marker list) to the filter, since no model has been shown to avoid it reliably.

### Gaps
- No source compares GPT, Gemini, Claude or open models on Bangla dialogue naturalness. Model choice must be decided internally.
- No head-to-head of dialect-specific generation quality exists in the sources I opened.

---

## 5. Current API prices (as of 2026-12-13)

### Takeaway
Official pricing pages were readable for Claude and Gemini 3-generation Flash/Pro models, and partly for DeepSeek and OpenRouter. The Azure official page showed placeholder prices, so Azure figures below come from aggregators that agree with each other and with the OpenRouter listing for the OpenAI/Azure gpt-4.1-mini entry. Gemini 2.5 Pro and 2.5 Flash text prices were NOT verified on any page I could open.

### Price sources and status
- Azure OpenAI: [azure.microsoft.com pricing page](https://azure.microsoft.com/en-us/pricing/details/cognitive-services/openai-service/) [opened; all per-model figures show "$-" placeholders]. The page says Batch API is a 50% discount on Global Standard. Aggregators give gpt-4.1-mini Global Standard $0.40 input / $1.60 output per 1M tokens, e.g. [Azure gpt-4.1-mini aggregator](https://www.azurespeed.com/AzureAiModelPricing/Models/openai-gpt-4-1-mini) [snippet]; OpenRouter's OpenAI/Azure entries show the same $0.40/$1.60 — [openrouter.ai/openai/gpt-4.1-mini](https://openrouter.ai/openai/gpt-4.1-mini) [opened]. Gpt-4.1 (full) price: UNVERIFIED. GPT-5-family rows exist on the Azure page but without prices.
- Gemini API: the old ai.google.dev URL redirects to [aistudio.google.com/docs/pricing](https://aistudio.google.com/docs/pricing) [opened]. Figures read from that page (paid tier, per 1M tokens, Standard / Batch):
  - Gemini 2.5 Flash-Lite: input $0.10 text, output $0.40 (thinking included); batch $0.05 / $0.20.
  - Gemini 3.1 Pro Preview: $2.00 / $12.00 up to 200k context, $4.00 / $18.00 above; batch $1.00 / $6.00 (<=200k).
  - Gemini 3 Flash Preview: $0.50 / $3.00 (text/image/video); batch $0.25 / $1.50.
  - Gemini 3.1 Flash-Lite: $0.25 / $1.50; batch $0.125 / $0.75.
  - Gemini 3.5 Flash-Lite: $0.30 / $2.50; batch $0.15 / $1.25.
  - Gemini 3.6 Flash and 3.8 Flash: $0.75 / $3.75 until Dec 31 2026, then $1.50 / $7.50 from Jan 1 2027; batch half of that.
  - Gemini 2.5 Pro and 2.5 Flash (standard text rows): UNVERIFIED (the page was truncated and I could not reach these rows).
- Anthropic (Claude): [platform.claude.com pricing](https://platform.claude.com/docs/en/about-claude/pricing) [opened]. Per 1M tokens, input / output, batch = 50%:
  - Claude Haiku 5.5 (prompts up to 100k): $0.10 / $0.50; batch $0.05 / $0.25.
  - Claude Haiku 4.5: $1 / $5; batch $0.50 / $2.50.
  - Claude Sonnet 5.5: $2 / $10; batch $1 / $5.
  - Claude Sonnet 5: $2 / $10 (introductory price now standard).
  - Claude Sonnet 4.6: $3 / $15; batch $1.50 / $7.50.
  - Claude Opus 5.5: $4 / $20; batch $2 / $10.
  - Claude Opus 5: $5 / $25; batch $2.50 / $12.50.
  - Cache hits: 0.1x base on most models (0.05x Sonnet 5.5 and Opus 5.5). Batch and cache discounts stack. US-only inference (inference_geo "us") costs 1.1x.
  - No free tier; minimum credit purchase $5.
- DeepSeek: [api-docs.deepseek.com pricing](https://api-docs.deepseek.com/quick_start/pricing) [opened]. Per 1M tokens, cache-miss input / output:
  - deepseek-v4-pro: off-peak $0.66 / $1.98; peak (01:00-04:00 and 06:00-10:00 UTC, weekdays) $1.32 / $3.96.
  - deepseek-flash (V4.1-Flash): off-peak $0.15 / $0.60; peak $0.30 / $1.20.
  - The page gives no start or end date for the off-peak rate.
- OpenRouter (Qwen, DeepSeek V3, Gemini 2.5, GPT-4.1 mini): [openrouter.ai/qwen/qwen3-235b-a22b-2507](https://openrouter.ai/qwen/qwen3-235b-a22b-2507) [opened]: DeepInfra $0.072 / $0.44 (cheapest listed), $0.09 / $0.55, $0.135 / $0.825; Parasail $0.14 / $0.80. [openrouter.ai/deepseek/deepseek-chat](https://openrouter.ai/deepseek/deepseek-chat) [opened]: DeepInfra $0.256 / $0.712 and $0.32 / $0.89 (older V3 listing; the page is ambiguous). Gemini 2.5 Pro and Flash on OpenRouter: the pages returned HTTP 404, UNVERIFIED.

### Cost per 1,000 generated calls
Assumptions: 1,000 input tokens (spec, rules, few-shot) and 1,500 output tokens per call, as given in the brief. Bangla script may push output far higher (section 4). Batch = 50% off where the provider states it.

| Model (provider) | Input $/1M | Output $/1M | Per 1k calls | Per 1k calls, batch |
|---|---|---|---|---|
| Claude Haiku 5.5 (Anthropic) | 0.10 | 0.50 | ~$0.85 | ~$0.43 |
| Qwen3-235B-A22B-2507 (DeepInfra via OpenRouter, cheapest) | 0.072 | 0.44 | ~$0.73 | n/a |
| Gemini 3.1 Flash-Lite (Google) | 0.25 | 1.50 | ~$2.50 | ~$1.25 |
| gpt-4.1-mini (Azure Global Standard, aggregator) | 0.40 | 1.60 | ~$2.80 | ~$1.40 |
| DeepSeek V4 flash (DeepSeek, off-peak) | 0.15 | 0.60 | ~$1.05 | n/a |
| DeepSeek V4 Pro (DeepSeek, off-peak) | 0.66 | 1.98 | ~$3.63 | n/a |
| Gemini 3 Flash Preview (Google) | 0.50 | 3.00 | ~$5.00 | ~$2.50 |
| Gemini 3.1 Pro Preview (Google, <=200k) | 2.00 | 12.00 | ~$20.00 | ~$10.00 |
| Claude Sonnet 5.5 (Anthropic) | 2 | 10 | ~$17.00 | ~$8.50 |
| Claude Opus 5.5 (Anthropic) | 4 | 20 | ~$34.00 | ~$17.00 |
| Gemini 3.6 Flash, now (Google) | 0.75 | 3.75 | ~$6.38 | ~$3.19 |
| Gemini 3.6 Flash, from Jan 1 2027 | 1.50 | 7.50 | ~$12.75 | ~$6.38 |

Azure budget check: the project's $30 Azure cap covers roughly 10,000 calls at gpt-4.1-mini standard, or about 20,000 if batched, before any judge passes.

### Cost per 1,000 judge passes
Assumptions: 1,500 input tokens (call + rubric) and 200 output tokens (23-symptom JSON with label and quoted span). Thinking-model output tokens are not included and would add cost.

| Model | Per 1k judge passes | Notes |
|---|---|---|
| Qwen3-235B-A22B-2507 (cheapest listed) | ~$0.20 | open weights; DeepInfra |
| Claude Haiku 5.5 | ~$0.25 | Anthropic key |
| gpt-4.1-mini (Azure) | ~$0.92 | |
| Gemini 3.1 Flash-Lite | ~$0.68 | |
| DeepSeek V4 Pro (off-peak) | ~$1.39 | |
| Gemini 3 Flash Preview | ~$1.35 | |

### Inferences
- Example: 3,000 calls plus 9,000 judge passes. With the cheap rows (Gemini 3.1 Flash-Lite, gpt-4.1-mini, DeepSeek flash) that is roughly $10-15 at 1x token counts, and it stays under $30 at about 2x Bangla inflation. With Gemini 3 Flash or Opus-class models at the same volume it is roughly $27 at 1x and exceeds $30 once Bangla inflation is included. Price is therefore a real constraint only for the expensive rows, and the limiting factor is more likely how many calls the classifier can use (section 6).
- Price rises are coming: Gemini 3.6 Flash doubles on 1 Jan 2027 (per the Google page); plan the big run before then if that model is used.
- Claude is the costliest per call above Gemini Pro. Use Haiku 5.5 for judging if Claude is wanted, and reserve Sonnet or Opus for hard-case relabelling.

### Gaps
- Azure gpt-4.1 full, Gemini 2.5 Pro and 2.5 Flash text prices: UNVERIFIED on any opened page.
- Azure figures are aggregator-based, not official.
- Thinking-token billing on Gemini 3 and DeepSeek V4 was not modelled.

---

## 6. How many synthetic examples before gains saturate

### Takeaway
I found no learning-curve study for a small classifier on synthetic clinical or Bangla data. The closest figure is for pretraining at scale and is not transferable. The project should measure its own curve on dev-A.

### Cited Findings
- SynthLLM (scaling laws for synthetic data): gains level off at roughly 300B synthetic tokens; larger models reach near-best with fewer tokens (8B peaks at 1T tokens, 3B needs 4T) — [arXiv:2503.19551](https://arxiv.org/abs/2503.19551) [abstract]. Pretraining scale, not classification.
- NoteChat used about 167k ChatGPT-generated dialogues vs about 10k GPT-4 and NoteChat dialogues because of cost and rate limits — [NoteChat arXiv:2310.15959](https://arxiv.org/html/2310.15959) [html] (the number is in the search summary; the page was not checked in full for this figure).

### Inferences
- Run a learning curve: train on 25%, 50%, 75%, 100% of the synthetic pool, with the real-call dev sets as the only evaluation, and report absent-cell F1 separately. Stop buying generation when the 75%-to-100% step gains less than the seed variance.
- Track the absent cell separately, since it is about 1% of cells and may saturate later than present.

### Gaps
- No source gives a saturation point for small multi-label classifiers.

---

## Open questions for the PI (ideas, not implementation)
- Which cells to target first: absent and not-discussed boundaries, with minimal-pair flips as the main lever.
- Whether Claude output (Haiku 5.5 as judge) is worth its cost, given the Anthropic-key-only rule.
- Whether to measure Bangla token inflation on 20 sample calls before committing the full budget.

## Sources opened or seen
- Opened: [Azure OpenAI pricing](https://azure.microsoft.com/en-us/pricing/details/cognitive-services/openai-service/); [Google AI Studio pricing](https://aistudio.google.com/docs/pricing); [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing); [DeepSeek pricing](https://api-docs.deepseek.com/quick_start/pricing); [OpenRouter GPT-4.1 mini](https://openrouter.ai/openai/gpt-4.1-mini); [OpenRouter DeepSeek V3](https://openrouter.ai/deepseek/deepseek-chat); [OpenRouter Qwen3 235B](https://openrouter.ai/qwen/qwen3-235b-a22b-2507); [NoteChat](https://arxiv.org/html/2310.15959); [Persona Hub](https://arxiv.org/abs/2406.20094); [Confident learning](https://arxiv.org/abs/1911.00068); [Self-Instruct](https://arxiv.org/abs/2212.10560); [MT-Bench judge](https://arxiv.org/abs/2306.05685); [Evol-Instruct](https://arxiv.org/abs/2304.12244); [Counterfactual augmentation](https://arxiv.org/abs/1909.12434); [Distilling step-by-step](https://arxiv.org/abs/2305.02301); [SynthLLM scaling](https://arxiv.org/abs/2503.19551); [Bengali tokenisation](https://arxiv.org/html/2507.23248); [Bengali dialect bias](https://arxiv.org/html/2603.21359v2).
- Seen in search only: [Best Practices on Synthetic Data, 2404.07503](https://arxiv.org/pdf/2404.07503); [Dataset Cartography, 2009.10795](https://arxiv.org/abs/2009.10795); [LLM labels to BERT, 2504.15432](https://arxiv.org/html/2504.15432); [SiDyP, 2505.19675](https://arxiv.org/html/2505.19675v2); [BenLLM-Eval, 2309.13173](https://arxiv.org/abs/2309.13173); [TituLLMs, 2502.11187](https://arxiv.org/abs/2502.11187); [Global-MMLU, 2412.03304](https://arxiv.org/abs/2412.03304); [Sadhu/Cholito bias, 2602.17469](https://arxiv.org/pdf/2602.17469).
- Mistakes corrected during research: arXiv:2308.04313 is an unrelated Vision Pro paper, not NoteChat; NoteChat is arXiv:2310.15959. arXiv:2009.10533 is an unrelated tensor paper; Dataset Cartography is 2009.10795. arXiv:1909.12868 is an unrelated dialogue augmentation paper; the counterfactual paper is 1909.12434.
