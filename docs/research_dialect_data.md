# Measure first, then teach Laya Bangla dialects

*Research report, 2026-12-09. For the Laya Bangla fever/rash call reader (research prototype, not for clinical use).*

**Reading conventions.** Throughout, text labelled **Evidence** reports what a cited paper, dataset page or vendor page says. Text labelled **Recommendation** is this report's own judgement, and figures marked *(our arithmetic)* are calculations from cited prices or quotas combined with stated assumptions. Nothing marked as a recommendation or as our arithmetic has been measured. "Verified" for a dataset means the licence was read on the primary page **and** the file list or download route was seen there. **No dataset file was actually downloaded end to end in this research**, because the research sandbox's proxy blocked Mendeley, Hugging Face, Kaggle and OpenSLR file transfers (details under "Six conflicts between the notes").

---

## 1. Executive summary

**No published study can tell Laya how much synthetic data it needs. The amount has to be measured on the 354 real call-ins, and the evidence says the curve will flatten early.** Published plateaus for small encoders range from about **50–60 synthetic examples per label** on simple multilingual classification ([Anikina et al.](https://arxiv.org/html/2506.12158v3)) to **10K–20K examples** on a low-resource NLI task ([SynthLLM, LREC 2026](https://aclanthology.org/2026.lrec-1.844.pdf)). [Pecher et al. 2026](https://arxiv.org/html/2601.16278v1) find that synthetic data "quickly stagnates in comparison to the human-labelled samples." None of these studies covers Bangla, dialects or multi-turn calls. The 31,949 template items already exceed every synthetic budget in that literature, so the real decision is how many **realistic, long, messy LLM-written calls** to add on top of them. The answer should come from a nested learning curve: 0, 300, 600, 1,200 and 2,400 calls, 3 seeds each, scored with a call-level paired bootstrap on held-out real calls, and stopped when the next doubling gains less than 1 macro-F1 point or cannot be told apart from zero.

For dialect robustness, the best-supported cheap combination has three parts:

1. A **clinical dialect lexicon** mined from CC BY parallel corpora and added to Laya's existing rule layer.
2. **Lexicon-constrained, retrieval-few-shot LLM conversion** of 15–50% of the realistic calls into dialect.
3. **Character-noise augmentation** during fine-tuning.

A dialect→standard translator should not sit in front of the reader: even the best small model on Vashantor leaves word error rates of **0.15–0.32** ([Vashantor](https://arxiv.org/pdf/2311.11142)), enough to rewrite a negation or the symptom word itself.

Retrieval matters more than which model does the conversion. Retrieved real sentence pairs lift LLM standard→dialect BLEU from about **5–12 zero-shot to 30–45** ([Sami et al.](https://arxiv.org/html/2512.14179v1)). The fixed-few-shot BLP-2025 health benchmark peaks at **23.67 BLEU for Sylheti** ([Mahjabin et al.](https://aclanthology.org/2025.banglalp-1.18.pdf)).

**More than 40 Bangla health, dialect and speech datasets can be downloaded today without contacting anyone, but none combines dialect with health.** BanglaCHQ-Prantik has no public URL. BanglaMedBench's dialect files return HTTP 404, and its licence reads "TODO" ([README](https://raw.githubusercontent.com/alamint349/BanglaMedBench/main/README.md)).

For generation, Gemini Flash-class models have the strongest evidence for Standard Bangla, and gpt-oss-120b is the natural cross-family verifier. qwen3.8-27b has no published Bangla evidence. A pilot costing about $4, scored against held-out real dialect references, picks the converter.

The whole plan fits the ≤$15 paid budget. Gemini Batch pricing puts one realistic call at **under one US cent**, while Groq's **8K tokens/minute** and **200K tokens/day** caps limit each free Groq model to roughly **40–60 long Bangla calls a day** (both *our arithmetic* from the [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing) and [Groq limits](https://console.groq.com/docs/rate-limits) pages).

### The plan in numbers (Recommendation unless a source is linked)

| Decision | Number | Why this number |
|---|---|---|
| Real-call split (354 calls, split by show/source) | dev-A ≈120 (steer generation), dev-B ≈120 (stopping decisions), test ≈114 (touched once) | Stops the error-driven loop from overfitting the stopping metric; proportions are judgement |
| Learning-curve sizes (realistic LLM calls added to all templates) | 0 → 300 → 600 → 1,200 → 2,400 (nested); generate 2,400 only if the rule has not fired at 1,200 | Doubling gives the ≥5 points an inverse-power-law fit needs ([Figueroa et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3307431/)) |
| Seeds | 3 per size; 5 for the two finalists | BERT seed variance is large and runs can diverge ([Dodge et al.](https://ar5iv.labs.arxiv.org/html/2002.06305)); Pecher's 20 runs are unaffordable |
| Stopping rule | Stop at the smallest N where the paired 95% CI of Δ(N→2N) includes 0 **and** the gain is <1.0 macro-F1, or where the curve fit predicts <1.0 for the next doubling, provided danger-sign recall has also stopped rising | The 1-point threshold is a judgement call, not taken from literature |
| Coverage floor | ≥50 realistic items per finding×label cell (69 cells ≈ 3,450 items ≈ 430 calls); every pair of style × dialect × hard-pattern × label values appears ≥10–20 times | Proxy: stagnation at 50–60 per label ([Anikina](https://arxiv.org/html/2506.12158v3)); synthetic ≈ human up to ~100 ([Pecher](https://arxiv.org/html/2601.16278v1)) |
| Items per realistic call | All present/absent findings + 2–4 sampled "not discussed" ≈ 6–10 | Keeps "not discussed" from dominating |
| Template data | Keep all 31,949 items; test merged vs two-stage vs 50% template | Accumulating rather than replacing avoids collapse ([Gerstgrasser](https://arxiv.org/abs/2404.01413)); two-stage beat merging in [SynthLLM](https://aclanthology.org/2026.lrec-1.844.pdf) |
| Dialect share | Start at 30% of realistic calls converted; sweep {0, 15, 30, 50}% (≈0–19% of all training items) | Mixed-dialect augmentation closed most of the English dialect gap at −1.2 on the standard variety ([Multi-VALUE](https://aclanthology.org/2023.acl-long.44.pdf)); no source gives an optimum |
| Generators | Gemini 3 Flash Preview (free tier + paid Batch) as primary; gpt-oss-120b (Groq free) as secondary | [BnMMLU](https://arxiv.org/html/2505.18951v2), [gpt-oss card](https://arxiv.org/html/2508.10925v1) |
| Judge | Cross-family only, checking label faithfulness only, never "realism" | Realism filtering collapsed F1 to 0.26 ([Veselovsky](https://ar5iv.labs.arxiv.org/html/2305.15041)) |
| Dialect converter | Winner of the pilot's held-out chrF test, using per-turn retrieved pairs (k = 5 or 10) | [Sami et al.](https://arxiv.org/html/2512.14179v1) |
| Paid spend | Pilot ≈$4 + Batch generation ≈$6–7 + conversion ≈$3.4 + judging ≈$1.1 ≈ **$15** (free Gemini quota lowers this) | *Our arithmetic*, Section D |
| Kaggle compute | ≈25–35 GPU-session hours over 5–6 weeks | *Our arithmetic*, Section A; assumes 2 epochs per run |

---

## 2. Six conflicts between the notes, resolved explicitly

The underlying research notes disagree in several places. Each conflict is resolved here, not silently, and later sections use these resolutions.

| Issue | What sources or notes say | Resolution used in this report |
|---|---|---|
| **mmBERT size and context** | The brief says ~322M parameters and ~768 tokens. The mmBERT paper reports **307M total parameters (110M non-embedding), 22 layers, context extended to 8,192 tokens** ([arXiv 2509.06888](https://arxiv.org/html/2509.06888v1)) | 307M is the published figure. The extra ~15M may be Laya's task head, or a different count of the embeddings; this is unverified. **768 tokens is Laya's configuration, not a limit of the model.** That matters because real call-ins are long (Section A) |
| **ONUBAD files** | One note lists ONUBAD as a seed lexicon of 1,540 word pairs per dialect ([Mendeley](https://data.mendeley.com/datasets/6ft99kf89b/2)). The B2 note found that the **API record's size field is 0 and it lists no files** ([API v2](https://data.mendeley.com/public-api/datasets/6ft99kf89b?version=2)) | Licence verified (CC BY 4.0); **download unverified**. ONUBAD content can still be reached through CC BY derivatives that include it: the merged corpus 42gvc83xkg (ONUBAD ≈23%), ChatgaiyyaBench, and BanglaDial (3,920 ONUBAD sentences). Check the "Download All" button in a browser |
| **Groq free vs Developer limits** | The brief says 30 RPM and ~200K TPD. Groq's page is headed "Free Plan Limits / Developer Plan Limits" but shows **one** set of values (30 RPM, 1K RPD, **8K TPM**, 200K TPD for gpt-oss-120b, gpt-oss-20b and qwen/qwen3.8-27b), described as "base limits for the Developer plan" ([Groq](https://console.groq.com/docs/rate-limits)) | Whether the free plan is lower is **unverified**. Read the real limits in the Groq console. All plans here assume the listed values and treat **8K TPM**, not 30 RPM, as the binding per-minute limit |
| **Groq calls per day** | Note A estimated ~100–200 calls/day per model (1–2K tokens/call). Note D estimated ~40–50 (4–5K tokens/call, including gpt-oss reasoning tokens) | Calls are meant to match the length of the real call-ins, and Bangla tokenises expensively (unverified per model). This report therefore plans on **~40–60 generations/day per Groq model** and asks for actual `usage` tokens to be measured on the first 3 calls |
| **What "verified" means** | Note B1/B3: licence seen **and** download route seen. Note B2: licence read **and** files listed, but direct download blocked. Note B4/B5: licence and access route read, no file opened | One definition is used throughout: **Yes** = licence quoted from the primary page **and** file list or download route seen; **Partial** = only one of the two; **No** = neither; **Absent** = confirmed not released. **No file was downloaded in any case.** "Gated (click-through)" on Hugging Face counts as downloadable without a request; "gated: manual" (owner approval) does not |
| **Dialect share** | Note A: start at 30% **of LLM-realistic calls**, sweep {0, 15, 30, 50}%. Note C: 15–25% **of all training data**, ≈1,000–1,500 converted calls | The two use different denominators. At N = 2,400 realistic calls (~19,200 items) on top of 31,949 template items, the {0, 15, 30, 50}% sweep spans about **0–19% of all items** *(our arithmetic)*, so its top end reaches Note C's range. This report uses the realistic-call denominator |

Several smaller discrepancies are also carried forward:

- **Dwadash licence.** The Mendeley record is **CC BY-NC-SA 4.0** ([API](https://data.mendeley.com/public-api/datasets/v9cf66fk2t)), while a GitHub copy shows an Apache-2.0 *repository* licence ([GitHub](https://github.com/secrakib/Dwadash-Dataset)). This report treats the data as NC-SA.
- **Dwadash size.** The paper reports **14,562 aligned rows / 51,541 pairs** ([arXiv 2608.12018](https://arxiv.org/abs/2608.12018)), but the Mendeley v4 record lists **20,414 source sentences**. These probably reflect different versions (unverified).
- **BanglaCHQ-Prantik.** Note C proposed it as an evaluation probe, but Note B confirmed **no public download exists**, so it is excluded.
- **Vashantor and Kothon licences.** Note D marked these unverified; Note B2 read **CC BY 4.0** on both records, which this report adopts.
- **BLP-2025 paper 2025.banglalp-1.22 and arXiv 2512.14179** report identical headline numbers (Gemma-3-27B BLEU 45.06, WER 36.70; GPT-OSS-120B WER 52.65). They are treated as one study, though that is not formally confirmed.
- **Translator count in the Prantik paper.** The abstract says 17 translators, but §2.3 says nine. The model is also named inconsistently, as both "GPT-4o" and "GPT-4o mini" ([PDF](https://aclanthology.org/2025.banglalp-1.18.pdf)).

---

## 3. Question A — synthetic data plateaus early, so measure Laya's curve on real calls

### Evidence: every study finds diminishing returns, at very different points

**Evidence.** [Pecher et al. 2026](https://arxiv.org/abs/2601.16278) (Findings of EACL 2026) is the closest match to this question.

- **Setup.** Llama-3-70B generated 200 samples per label for 11 languages, including low-resource Azerbaijani, Romanian, Slovenian, Telugu and Welsh. Bangla is not among them. The authors fine-tuned XLM-RoBERTa-large on balanced sets from 10 to 2,000 examples, with **20 runs per configuration** ([HTML](https://arxiv.org/html/2601.16278v1)).
- **Beating the generator.** Small models "require as few as 50 synthetic samples" to beat the generator, with average gains of about 10 points and +13 for fine-tuning in low-resource languages.
- **Where synthetic stops tracking human data.** Synthetic and human data perform similarly up to about 100 samples. By 400 samples the fine-tuning gap reaches **up to 10 points** for low- and medium-resource languages.
- **Variance.** Low-resource runs showed high variance and some outright failures, worse than random ([HTML](https://arxiv.org/html/2601.16278v1)).

[Anikina et al.](https://arxiv.org/html/2506.12158v3) used the same 11 languages with XLM-R base and 10 seeds. Generation strategies "tend to stagnate in performance around 50-60 samples per label." Target-language demonstrations plus LLM "revision" performed best, even in the low-resource setting.

At the harder end:

- **[SynthLLM](https://aclanthology.org/2026.lrec-1.844.pdf)** (Farsi NLI, mT5-small/base, ~300–540M parameters): gains are steep below 10K synthetic examples, and 10K–20K are about as useful as larger sets.
- **[Li et al., EMNLP 2023](https://aclanthology.org/2023.emnlp-main.647.pdf)**: tripling zero-shot synthetic volume gave no consistent gain (sarcasm *fell* from 56.2 to 43.7). Real data beat few-shot synthetic data by 6.7 macro-F1 on average.
- **[arXiv 2407.12813](https://arxiv.org/html/2407.12813v2)**: the benefit "diminishes after" about 1,000 synthetic points.
- **[ZeroGen](https://arxiv.org/pdf/2202.07922)**: needed 200K samples for DistilBERT to approach supervised SST-2 (87.27 vs 89.68), again with diminishing returns.

| Study | Classifier | Setting | Where gains level off |
|---|---|---|---|
| [Pecher 2026](https://arxiv.org/html/2601.16278v1) | XLM-R-large | 11 languages, 2–10 labels | Synthetic ≈ human to ~100 samples; gap up to 10 pts at 400 |
| [Anikina 2025](https://arxiv.org/html/2506.12158v3) | XLM-R-base | Azerbaijani, Welsh budget test | ~50–60 per label |
| [2407.12813](https://arxiv.org/html/2407.12813v2) | RoBERTa | 6 English tasks | ~1,000 total |
| [SynthLLM 2026](https://aclanthology.org/2026.lrec-1.844.pdf) | mT5-small/base | Farsi NLI | 10K–20K total |
| [Li 2023](https://aclanthology.org/2023.emnlp-main.647.pdf) | BERT/RoBERTa | 10 English tasks | No consistent gain from 0.5× to 3× volume |

**Recommendation.** Plateau points span three orders of magnitude and follow task difficulty. Laya's task is harder than all of them: 69 finding×label cells, multi-turn context, and distinctions between negation and "not discussed". The plateau therefore cannot be read off the literature. The template base already exceeds every budget above, so the useful variable is **the number of realistic LLM calls**, not the total amount of synthetic data. Pecher's Telugu-specific numbers, the closest Indic case, were not extracted (unverified).

### Evidence: diversity and grounding matter more than volume

**Evidence.** Diversity-oriented prompting clearly beats repetition:

- [AttrPrompt](https://arxiv.org/html/2306.15895) conditions generation on sampled attributes. It matched class-conditional prompting with **5% of the query budget** and beat it by about 6–10 points. Merged with gold data, it improved over gold alone on all four datasets, while plain prompting plus gold could slightly hurt.
- [Veselovsky et al.](https://ar5iv.labs.arxiv.org/html/2305.15041) found that grounding generation in real examples raised sarcasm macro-F1 from 0.48 to 0.55 (real data: 0.60). Filtering for believability with a real-vs-synthetic discriminator **collapsed F1 to 0.26**.
- In [2407.12813](https://arxiv.org/html/2407.12813v2), lower similarity between samples correlated with better F1, and a 1:10 mix of real to synthetic beat synthetic-only on all six tasks.
- [SynthLLM](https://aclanthology.org/2026.lrec-1.844.pdf) found that warming up on synthetic data and then fine-tuning on gold (0.611 accuracy) beat merging the two (0.548).
- [Gerstgrasser et al.](https://arxiv.org/abs/2404.01413) showed that accumulating synthetic data alongside the original data avoids the collapse that replacement causes.

**Recommendation.** The planned code-sampled specification (finding × label × style × dialect × hard pattern, plus persona, child age, region and length) is the Laya equivalent of AttrPrompt, and it is the best-supported lever. Spend tokens on spec diversity, not on repeating specs. **Use the LLM judge only to check that a call matches its spec**, including that no unlisted finding is mentioned, because otherwise "not discussed" labels are silently wrong. Never filter on "looks real".

### Evidence: LLM dialogues are measurably too clean

**Evidence.** In contact-centre data, synthetic dialogues had **1–6% interactional disfluency versus 15–30%** in real ones. They were also far more formal and coherent, and interruptions and topic shifts were "largely absent." A prompt tuned on real transcripts beat the best synthetic method on downstream QA, 0.664 vs 0.598 macro-F1 ([arXiv 2508.18210](https://arxiv.org/html/2508.18210v2)). A 2026 survey of clinical-communication models notes that "train-on-synthetic, test-on-authentic evidence remains limited" ([arXiv 2608.05993](https://arxiv.org/pdf/2608.05993v1)).

**Recommendation.**

1. Sample each spec's target length (turns and tokens) from the dev-A distribution.
2. Write explicit messiness quotas into the specs: corrections, off-topic stories, host interruptions, and a distractor sibling finding. Calibrate the quotas to counts on dev-A.
3. Measure what share of real calls exceed 768 tokens. If many do, the chunking or truncation strategy, or a longer window (mmBERT supports up to 8,192), may matter more than data volume.
4. Report dev-B results by call-length tercile.

### Recommendation: learning-curve procedure, seeds, confidence intervals and stopping rule

**Evidence underpinning the design:**

- **Seed variance.** BERT standard deviations across seeds reached .061–.101 on small GLUE tasks. Initialisation and data order are "comparable as sources of variance". Runs on small datasets "frequently diverge", and the authors' advice is "start many, stop early, continue some" ([Dodge et al.](https://ar5iv.labs.arxiv.org/html/2002.06305)).
- **Curve fitting.** Inverse power-law learning curves, acc(x) = (1−a) − b·x^c, should be fitted by weighted least squares with later points weighted more, and need **at least 5 points**. Their confidence intervals "may sometimes be optimistic" ([Figueroa et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3307431/)).
- **Forecasting.** An ensemble of power-law forms predicted final NLU performance "within a 0.9% margin" from a 10% subset ([Chang et al.](https://arxiv.org/pdf/2307.00374)).

**Recommendation.** Sweep the number of accepted realistic calls N ∈ {0, 300, 600, 1,200, 2,400}, always on top of all 31,949 template items.

- **Why these sizes.** Doubling gives 5 points for the fit. N = 300 sits deliberately below the coverage floor (~430 calls), so the curve shows what coverage buys. N = 2,400 is roughly the budget ceiling.
- **Nesting.** Each larger set contains the smaller ones, so training at 300 can start while generation continues.
- **Seeds.** Use 3 per size. Flag and rerun any seed near the majority baseline (Dodge) instead of silently averaging it in.
- **Confidence intervals.** Use a **call-level cluster bootstrap** (2,000 resamples) on dev-B. The 23 items from one call share context, so an item-level bootstrap would give falsely narrow intervals.
- **Comparing N with 2N.** Average the metrics across seeds, then resample the same calls for both models (paired). Report seed standard deviation separately.
- **Primary metric.** Macro-F1 over present/absent/not discussed, averaged over the 23 findings.
- **Secondary metrics.** Present-recall on danger signs (convulsions, unable to drink, bleeding), the dialect subset, and the long-call tercile.
- **Stopping rule.** Stop at the smallest N where (a) the paired 95% CI of Δ(N→2N) includes 0 **and** the point gain is <1.0 macro-F1, or (b) the weighted fit predicts <1.0 for the next doubling. In both cases, danger-sign recall must not still be rising by more than its seed standard deviation.
- **Honest limit.** With ~120 dev-B calls the CI may be wider than 1 point (unverified; compute it). In that case the rule effectively becomes "the next doubling is not detectably better", which is all a 354-call evaluation set can support.

### Recommendation: error-driven generation, only after the uniform curve flattens

**Evidence.** Targeted Data Generation clusters validation errors and generates data for the clusters where augmentation helps without interference.

- On SST (BERT-base) it raised top-2 cluster accuracy from 81.45 to 83.60, but overall accuracy moved only from 93.77 to 94.32.
- **Random augmentation from dev samples fell below baseline** (78.91 / 93.17) ([He et al., ACL 2023](https://arxiv.org/pdf/2305.17804)).
- LLM2LLM, which iteratively generates from a student's errors, reports large low-data gains for a 7B decoder ([arXiv 2403.15042](https://arxiv.org/abs/2403.15042)).
- No study compares targeted and uniform generation at equal budget for encoder classifiers.

**Recommendation.** After the uniform sweep fires the stopping rule or reaches 2,400 calls, run 1–3 targeting rounds:

1. On dev-A, compute confusion per cell: finding × gold label × style × dialect × pattern.
2. Rank cells by error count × clinical weight, with danger signs first.
3. Generate 50–100 calls whose specs are **50% targeted and 50% uniform** (TDG explicitly guards against interference).
4. Retrain with 3 seeds. Keep a batch only if dev-B macro-F1 does not fall and the targeted cells improve.

The generator sees only cell descriptors, such as "absent-convulsion via correction, Sylheti, long call", **never real dev text**. Expect gains on subgroups, not on the aggregate.

### Recommendation: coverage design over the combinations

**Evidence.** CheckList's capability × test-type matrix helped practitioners find "almost three times as many bugs" ([Ribeiro et al.](https://aclanthology.org/2020.acl-main.442/)). No study measures the minimum number of training examples per combinatorial cell. The nearest proxies are the 50–60 per label stagnation ([Anikina](https://arxiv.org/html/2506.12158v3)) and synthetic ≈ human up to ~100 ([Pecher](https://arxiv.org/html/2601.16278v1)).

**Recommendation.** A full factorial design is infeasible: 23 findings × 3 labels × 4 styles × 2 dialect states × ~6 hard patterns ≈ 3,300 cells *(our arithmetic)*. Instead:

1. Guarantee **≥50 realistic items per finding×label cell**: 69 × 50 ≈ 3,450 items ≈ 430 calls at ~8 items per call.
2. Use **pairwise (2-way) covering** for style, dialect, hard pattern (plain, negation, correction, distractor sibling, numbers/duration, hedge) and label, so that every pair of values appears ≥10–20 times.
3. Draw persona, region, call length and digressions at random.

Because each spec fixes all 23 labels, one realistic call yields about 6–10 items, versus 2.5 for a template call.

### Recommendation: template-to-LLM mix and dialect share

**Evidence.** No paper reports an optimal ratio of template (or real) data to LLM data. The closest results:

- A 1:10 real:synthetic mix beat synthetic-only ([2407.12813](https://arxiv.org/html/2407.12813v2)).
- Two-stage training beat merging ([SynthLLM](https://aclanthology.org/2026.lrec-1.844.pdf)).
- On dialect share, Multi-VALUE's mixed pseudo-dialect training raised RoBERTa's average dialect F1 on CoQA from 77.3 to **80.0**, while standard English fell **81.8 → 80.6**. On human-written Indian English, the multi-dialect model scored 79.7 vs 77.7 ([Multi-VALUE](https://aclanthology.org/2023.acl-long.44.pdf)). Whether the Multi training set replaced or was mixed with standard data is unclear from the fetched text.

**Recommendation.**

- **Template data.** Keep all template items. At N = 2,400 (~19K long items) the item ratio is about 1.7:1 template:LLM, and the token ratio is much closer *(our arithmetic)*. At the chosen N, ablate three variants with 3 seeds each and pick on dev-B: (i) merged, (ii) a template epoch followed by a realistic epoch, (iii) templates downsampled to 50%.
- **Dialect share.** Start with **30% of realistic calls dialect-converted**, spread across all four styles (Bangla script, Banglish, code-mixed, ASR-noised). Sweep {0, 15, 30, 50}% at the chosen N. Accept a small loss on standard Bangla, as in Multi-VALUE's −1.2, only if dialect recall rises by more. The 30% starting point is judgement.

### Recommendation: concrete budget arithmetic for Question A

*(Our arithmetic. Token counts are assumptions to be replaced by measured `usage` values.)* A realistic generation call of about 1.5K prompt tokens plus 3K output tokens (including reasoning) is ~4.5K tokens.

- **Groq.** At 200K TPD that is about **44 generations/day per Groq model**. The 8K TPM limit allows roughly one such call every 34 seconds, so the daily cap is reached in about 25 minutes; 30 RPM and 1K RPD never bind ([Groq limits](https://console.groq.com/docs/rate-limits)). A judge call (≈3K in + 0.5K out) fits ~57/day.
- **Gemini paid Batch.** Gemini 3 Flash Preview's Batch price is $0.25 in / $1.50 out per 1M tokens ([pricing](https://ai.google.dev/gemini-api/docs/pricing)). With 4K output tokens including thinking, one generation costs about **$0.0064**, so ~1,000 calls cost ≈$6.40.
- **Reaching the sweep points.** Over 4 weeks, gpt-oss-120b on the Groq free tier (~1,200 calls) plus ~1,000 paid Batch Gemini calls yields ~2,200 generated calls. At an assumed 70–85% acceptance, that is ≈1,550–1,900 accepted (unverified; Anikina saw revision rejection rates of 0.89–24% on simpler data). **1,200 accepted calls is reachable in ~3 weeks in every scenario. 2,400 needs the (unverified) Gemini free-tier quota or ~5–6 weeks.** Since generation beyond 1,200 happens only if the stopping rule has not fired, this is acceptable.
- **Training time.** Template items run at ~2,900 items/minute (31,949 in 11 minutes). If a realistic item costs ~3× a template item, per-epoch time is about 11, 13.5, 16, 21 and 31 minutes for N = 0…2,400. The sweep (3 seeds × 2 epochs) is then ≈9.3 GPU-session hours. The mix and dialect ablations, 2 targeting rounds and 5 final seeds add ≈18 hours, for **≈25–35 hours in total**.
- **Open checks.** Kaggle's weekly GPU quota and Laya's actual epoch count were not verified.

---

## 4. Question B — more than 40 datasets are downloadable, but none pairs dialect with health

**Evidence (summary; full table in Section 7).**

**Health text (category 1).** The richest colloquial consumer-health text is **Bangla-HealthNER**: 31,783 samples with Symptom entities, claimed to capture "dialects used by native speakers from various regions". It is licensed "**CC BY-NC-SA 4.0**" ([README](https://raw.githubusercontent.com/alvi-khan/Bangla-HealthNER/main/README.md)). Its sibling **BanglaCHQ-Summ** (2,350 consumer health questions) carries the same licence ([README](https://raw.githubusercontent.com/alvi-khan/BanglaCHQ-Summ/main/README.md)). The permissive health sources are mostly small Mendeley sets:

- A CC BY 4.0 **Descriptive Symptoms-to-Disease** set of conversational patient-style sentences ([Mendeley](https://data.mendeley.com/datasets/c47cxw8cz4/1)).
- A 172-symptom Bangla–English association matrix ([Mendeley](https://data.mendeley.com/datasets/rjgjh8hgrt/5)).
- **KU-Bangla-Measles**: 2,000 YouTube comments in the fever/rash domain, with a Romanised parallel set ([Mendeley](https://data.mendeley.com/datasets/53dj5bmm8x/2)).
- **doctor_qa_bangla** (Apache-2.0): 5,135 child-health QA rows covering fever, cough, conjunctivitis and diaper rash, origin unstated ([HF](https://huggingface.co/datasets/shetumohanto/doctor_qa_bangla)).

**DocTalkBN** is the closest match to the domain: 1,515 real Bangla telemedicine patient calls from broadcast programmes, about 1.7M tokens. It is reachable only via an anonymous review link that could not be opened, and states no licence ([arXiv 2608.27110](https://arxiv.org/abs/2608.27110)). **No public Bangla dataset carries present/absent/not-discussed assertion labels for symptoms**, so every health set is a lexicon, MLM or weak-supervision source, never a gold training or test set.

**Dialect↔standard text (category 2).**

- Ten of the eleven corpora the PI named are CC BY 4.0 on Mendeley. **Dwadash is CC BY-NC-SA 4.0** ([API](https://data.mendeley.com/public-api/datasets/v9cf66fk2t)).
- **BanglaDial is not parallel**: it has 60,729 dialect-labelled sentences only ([API](https://data.mendeley.com/public-api/datasets/sx6ybcps2n)).
- **ANCHOLIK-NER's** standard-side release is unconfirmed, and **ONUBAD** shows no files.
- New CC BY finds: a **5,002-pair Sylheti→Standard** set ([API](https://data.mendeley.com/public-api/datasets/5rmskrvh6g)), **FeniVerse** (4,094 Feni triples), **ChattogramSent** (7,052 aligned Chittagonian items), **BanglaRegionalTextCorpus** (Rangpur, Barisal, Narail and Khulna, plus a regional vocabulary list), and **ChatgaiyyaBench** on HF, with 656 mined Chittagonian transduction rules ([HF](https://huggingface.co/datasets/AsifZaman1912/ChatgaiyyaBench)).
- **Leakage hazard:** Vashantor's 2,500 standard sentences reappear in BhashaRup, ANCHOLIK-NER, BanglaDial, the merged corpus and ChatgaiyyaBench. The merged corpus itself reports that **99.8%** of test targets appear in training through a sibling dialect ([API](https://data.mendeley.com/public-api/datasets/42gvc83xkg)). Deduplicate on the standard side before any split.

**Dialect + health (category 3).** **Nothing is downloadable.**

- **BanglaCHQ-Prantik** (2,350 Sylheti and 500 Chittagonian translations of consumer health questions) is described as released, but there is no URL in the paper or on the ACL page, and HF and GitHub searches return nothing ([ACL](https://aclanthology.org/2025.banglalp-1.18)).
- **BanglaMedBench** is a v0.1.0 preview with "TODO: License". Its `data/dialect/*.jsonl` paths return HTTP 404 ([README](https://raw.githubusercontent.com/alamint349/BanglaMedBench/main/README.md)).
- A Bengali biomedical ASR paper recorded **15.72 h of Sylheti symptom speech** but gives no data release statement ([arXiv 2406.12931](https://arxiv.org/html/2406.12931v1)).

**West Bengal (category 4).** No openly licensed, district-labelled West Bengal dialect *text* corpus was found. The best substitute is **VAANI**: verbatim, district-tagged transcripts from 11 West Bengal districts (Purulia, Jhargram, Paschim Medinipur, Malda, Cooch Behar, Kolkata, North 24 Parganas and others), licence field "cc-by-4.0", click-through gated ([HF](https://huggingface.co/datasets/ARTPARK-IISc/Vaani)). Transcribers keep slang and come from the same district as the speaker ([arXiv 2603.28714](https://arxiv.org/html/2603.28714v2)). **Sangraha** (CC BY 4.0, about 30B Bengali tokens of mostly Indian web text) covers the Kolkata standard register ([HF](https://huggingface.co/datasets/ai4bharat/sangraha)). **KamtaCorpus** (Kamtapuri/Rajbanshi, 348,688 words) is announced as CC BY 4.0, but no download link was found ([NeurIPS](https://neurips.cc/virtual/2026/162664)). Bankura, Birbhum, Murshidabad and Bardhaman are not in VAANI's district list.

**Dialect speech (category 5).**

- Verified usable: VAANI, IndicVoices (CC BY 4.0, click-through), FLEURS bn_in (CC BY), and OpenSLR 37 bn_in (**CC BY-SA 4.0**).
- Licence unverified: **RegSpeech12**, 12 Bangladeshi regions on Kaggle; its paper states no licence ([arXiv 2510.24096](https://arxiv.org/pdf/2510.24096)).
- Not verified at all: Ben-10, OOD-Speech and Common Voice bn.
- Not checked: BanglaAccento, SUBAK.KO and BanSpeech.

**Recommendation.** Treat licences in four tiers.

- **CC BY / Apache / CC0.** Use freely, including as few-shot examples sent to an API.
- **NC.** Use for internal training and analysis only.
- **SA.** Derived datasets must use the same licence; internal model training is unaffected.
- **No licence.** Exclude.

One practical inference, not verified legal advice: **do not send NC-licensed text (Bangla-HealthNER, BNDSNER, Dwadash) or the 354 real call transcripts through the free Gemini tier.** Google says free-tier content is used "to improve our products" and may be human-reviewed, and its terms say "Do not submit sensitive, confidential, or personal information to the Unpaid Services" ([archived terms](https://ai.google.dev/gemini-api/terms-archive/terms_05_20_25); [pricing](https://ai.google.dev/gemini-api/docs/pricing)). Build retrieval indexes for prompting only from CC BY corpora.

---

## 5. Question C — lexicon plus constrained conversion beats a translator in the loop

### Evidence on each option

**(a) LLM conversion of labelled standard calls into dialect.**

- **Augmentation works for classifiers.** Multi-VALUE's synthetic multi-dialect augmentation raised the RoBERTa dialect average by **+2.7 F1 at −1.2 on standard English** ([Multi-VALUE](https://aclanthology.org/2023.acl-long.44.pdf)). But that paper explicitly excludes lexical variation, because it "is not well-described by systematic, scalable, and generalizable rules", and lexical variation is exactly Laya's failure (গুডি for a rash).
- **Retrieval is essential for Bangla.** Zero-shot LLM standard→dialect BLEU is about 5–12. Retrieved sentence pairs raise it to a mean of **45.06 (Gemma-3-27B)** and ~31 (Gemini 2.5 Flash) ([arXiv 2512.14179](https://arxiv.org/html/2512.14179v1); [BLP 1.22](https://aclanthology.org/2025.banglalp-1.22.pdf)).
- **Known failure modes.** LLMs "often default to MSA rather than dialect" in Arabic generation ([VarDial 2026](https://aclanthology.org/2026.vardial-1.30.pdf)). Health-domain Bangla dialect output keeps failing on **terminology, numerals and idioms** ([Prantik](https://aclanthology.org/2025.banglalp-1.18/)).
- **Untested for Bangla.** No study trains a Bangla classifier on LLM-generated dialect data.

**(b) Lexicon normalisation.**

- An LLM normaliser before MT lifted average BLEU from 24.58 to 34.14, but **Bengali only from 17.04 to 20.06**, and Kurdish fell ([VarDial 2025](https://aclanthology.org/2025.vardial-1.5.pdf)).
- Cascades do well on dialect data when the front end produces standard-like output ([Blaschke et al.](https://arxiv.org/abs/2510.07890)).
- **Tooling for mining a lexicon.** SimAlign extracts word alignments from multilingual embeddings without parallel training data. It beat statistical aligners for four of six language pairs, even when those had abundant parallel data ([SimAlign](https://aclanthology.org/2020.findings-emnlp.147/)).
- **Ready-made lexicons are small.** ChatgaiyyaAlap's `dictionary.csv` (52 KB, Chittagonian) ([API](https://data.mendeley.com/public-api/datasets/wtms9xbkkw)); BD-Dialect, 950 words × 6 varieties ([API](https://data.mendeley.com/public-api/datasets/k769s4vk5z)); BRWDS, 347 words × 8 divisions, the only verified word-level source for Dhaka, Khulna and Rajshahi ([API](https://data.mendeley.com/public-api/datasets/6pd2c48m66)).

**(c) A small dialect→standard translator.** On Vashantor (dialect→standard, BLEU), the original paper reports **no chrF** ([Vashantor PDF](https://arxiv.org/pdf/2311.11142)):

| Dialect | mT5 | BanglaT5 | DialectBanglaT5 |
|---|---|---|---|
| Chittagong | 36.75 | 44.03 | 46.91 |
| Noakhali | 37.43 | 47.38 | 49.85 |
| Sylhet | 51.32 | 51.08 | 53.87 |
| Barishal | 48.56 | 53.50 | 55.94 |
| Mymensingh | 64.74 | 69.06 | 71.93 |

- DialectBanglaT5 WER ranges from **0.3225 (Chittagong) to 0.1470 (Mymensingh)**.
- On 11-dialect Dwadash, BanglaT5 reaches **29.26 BLEU / 57.26 chrF++**, ahead of NLLB-200 and mBART-50 by up to 13.96 BLEU ([arXiv 2608.12018](https://arxiv.org/abs/2608.12018)).
- mBART-50 reached 87.44 BLEU on *Romanised→Standard* normalisation in BhasaBodh ([ACL](https://aclanthology.org/2025.banglalp-1.9/)).
- In the opposite direction (standard→dialect, LLM with retrieval), Gemma-3-27B scored **BLEU 30.07 / chrF 54.50** on Vashantor validation ([arXiv 2603.21359](https://arxiv.org/html/2603.21359v1)).
- **Kothon baselines, per-dialect Dwadash scores, and any IndicTrans2/NLLB-600M results on Vashantor or Kothon were not found (unverified).**

**(d) Continued MLM pretraining.**

- Continual pretraining of mBERT on small dialect data improved Arabic dialect classification by "+4.64 avg." ([Sarkar et al.](https://arxiv.org/abs/2211.03966)).
- Perturbation-based continued pretraining beat the base model in 43 of 45 comparisons (+3.0 average). **Character-noise was the best condition in 6 of 9 settings**, while the standard variety was largely preserved (+0.79). No real-dialect-text condition was tested ([Srivastava & Chiang](https://arxiv.org/pdf/2608.05510v1)).
- Simply adding one random character edit to 10–15% of tokens in the high-resource training data gave **+1.4 to +22** on dialect transfer tasks ([Aepli & Sennrich](https://aclanthology.org/2022.findings-acl.321.pdf)).
- mmBERT already saw **12.8B Bengali tokens**, but the paper reports no Bengali evaluation ([arXiv 2509.06888](https://arxiv.org/html/2509.06888v1)).

**(e) Combinations.** The dialect-NLP survey frames transformation, dialect-awareness and adaptation as complementary ([Joshi et al.](https://arxiv.org/html/2401.05632v4)). **No paper compares these approaches head-to-head on one classifier.**

### Comparison under Laya's constraints (Recommendation; expected gains are analogies, not Bangla measurements)

| Option | Expected gain on the reported failure | Cost on free T4 / quota | Main risks |
|---|---|---|---|
| (b) Mined clinical lexicon → rule-layer cues | High for words present in corpora; zero for absent words | CPU only, hours of engineering | Ambiguous mappings; no native check of precision |
| (a) Retrieval + lexicon-constrained LLM conversion | Medium–high: teaches the encoder dialect morphology in labelled context | Days of free quota or ≈$0.007/call on Batch; +1–3 min/epoch | Drift back to standard; label corruption; invented dialect words |
| Character-noise augmentation | Low–medium for orthographic shifts (ট/ঠ→ড) | Negligible | Does nothing for lexical substitutions |
| (d) TAPT on ~1–3M dialect tokens | Low–medium | Tens of minutes (unmeasured) | Cannot teach that গুডি = rash; small forgetting risk |
| (c) Translator in the inference path | Uncertain, possibly negative | ~1–2 h training (unmeasured) plus per-call latency | WER 0.15–0.32 can flip negations or symptom words; never trained on clinical text |

### Recommendation: build b → a → noise, keep c offline, make d conditional

1. **Grep first.** On day one, search every CC BY corpus for the clinical forms from the failures (গুডি, উডছে, খাইবার) and their standard counterparts. This answers cheaply whether the corpora contain clinical vocabulary at all. It is untested; the corpora are everyday-conversation data.
2. **Build (b).** Pool CC BY parallel pairs: Vashantor, Kothon, BhashaRup, FeniVerse, ChattogramSent, 5rmskrvh6g, ChatgaiyyaAlap and the merged corpus.
   - Align in both directions with SimAlign (itermax, using mmBERT or XLM-R embeddings) and eflomal. Keep pairs found by both aligners with count ≥2.
   - Learn character-transform rules such as ট/ঠ→ড to catch unseen inflections.
   - Filter to a whitelist: standard synonyms of the 23 findings plus negation and hedge words.
   - **Add the result as dialect cues in Laya's language layer; do not rewrite the input.** Optionally run the model on a parallel normalised copy and fuse the two outputs.
   - This report reads গুডি উডছে as গুটি উঠছে with ট/ঠ→ড. That is a linguistic inference, not checked by a native speaker.
3. **Build (a).** Convert calls **turn by turn**. For each turn, retrieve k pairs (BM25 + Bengali SBERT) and list lexicon substitutions as *required*. Forbid adding or dropping findings, negations or numbers.
   - Reject a converted call if (i) Laya plus the rules, run on the back-normalised version, disagree with the spec labels, or (ii) a Vashantor-trained dialect-ID model judges it standard. DialectBanglaBERT reached 89.02% region-detection accuracy ([Vashantor](https://arxiv.org/pdf/2311.11142)).
4. **Add character noise.** Apply it to 10–15% of tokens in template and realistic items during fine-tuning.
5. **Make TAPT conditional.** Run it (on pooled dialect text, VAANI West Bengal transcripts and the template calls) only if the probe gap remains after steps 2–4.
6. **Use (c) only offline.** Train BanglaT5 *standard→dialect* (best in [arXiv 2501.05749](https://arxiv.org/abs/2501.05749), CER 12.3%) as a quota-free extra generator, and to produce silver standard sides for evaluation.

**How to measure it without native speakers.**

- **Probe A** holds human-written dialect sentences from held-out CC BY pairs whose standard side contains a clinical or negation cue. Laya's labels on the standard side serve as silver gold, and the metric is the dialect-vs-standard **consistency gap**, reported per dialect. Exclude probe sentences from retrieval indexes and lexicon mining, and deduplicate on the standard side. If fewer than ~100 clinical sentences per dialect exist, the probe is weak; report that rather than hide it.
- **Probe B** holds LLM-converted calls from prompts and dialects not used in training.
- **The real test** remains the dialect-bearing subset of the 354 call-ins, flagged by the lexicon and the dialect-ID model.
- **Keep a component** only if it shrinks the Probe A gap across 3 seeds without lowering standard-call macro-F1 by more than ~1 point.

---

## 6. Question D — Gemini Flash generates, retrieval decides dialect quality, a pilot picks the converter

### Evidence on Bangla generation and dialect translation

**No benchmark rates Bangla dialogue *generation* fluency across Gemini 3.x, gpt-oss and qwen3.8-27b.** Only proxies exist:

- **BnMMLU** (Bengali MCQ, 10% of the test set evaluated): Gemini 2.0 Flash scored **75.80%**, GPT-4o 69.38%, Llama 3.3-70B 59.30% and Gemma 2-27B 53.45%, a 16–20 point gap between the best proprietary and the best open models. Qwen was not tested ([arXiv 2505.18951](https://arxiv.org/html/2505.18951v2)).
- **gpt-oss-120b** scores **71.5 / 78.3 / 80.9** on Bengali MMMLU at low / medium / high reasoning ([model card](https://arxiv.org/html/2508.10925v1)).
- On Bangla consumer-health summarisation, zero-shot LLMs "can rival fine-tuned models" ([Abrar et al.](https://arxiv.org/abs/2505.05070)).
- Groq lists exactly one Qwen model, **`qwen/qwen3.8-27b`, in Preview**, at $0.80 / $4.00 per 1M tokens ([Groq models](https://console.groq.com/docs/models)). **No Bangla evaluation of it was found.**

**The ~24 BLEU result.** The BLP-2025 paper behind it is Mahjabin et al. It covers standard→dialect translation of consumer health questions, using fixed 0/1/5-shot or chain-of-thought prompts with **no retrieval**, scored by automatic metrics only ([PDF](https://aclanthology.org/2025.banglalp-1.18.pdf)).

- **Sylheti.** The best score is **23.67 BLEU (Gemini 2.5 Flash, 5-shot)**.
- **Chittagonian.** The best score is **24.67 (GPT-4o(-mini), chain-of-thought)**. This is an unexplained outlier; the next best is ~14.8.
- **Small models.** Qwen 2.5 3B stayed at 3–9 BLEU.

The retrieval study reaches much higher scores on different test sets, so the two are not directly comparable:

- **Zero-shot:** Gemini-2.5-flash scored BLEU 12.06 and GPT-OSS-20B 11.72.
- **With retrieved pairs:** Gemma-3-27B reached **45.06**, Gemini 2.5 Flash/Flash-Lite ~31–32, and GPT-OSS-120B had the worst WER among the larger models (52.65%).

The authors conclude that "retrieval quality and data structure matter more than model size", and that closeness of the dialect to Standard Bangla best predicts the score ([arXiv 2512.14179](https://arxiv.org/html/2512.14179v1)). Gemma is not on Groq, and whether the Gemini API still serves Gemma-3-27B for free is unverified.

**Access and terms.**

- **Gemini free tier.** It includes 3.5 Flash, 3 Flash Preview, 3.1 Flash-Lite and the 2.5 family, but **not 3.1 Pro Preview**. Free-tier content is "used to improve our products" ([pricing](https://ai.google.dev/gemini-api/docs/pricing)).
- **Gemini rate limits.** Free-tier limits per model are no longer published and must be read in AI Studio ([rate limits](https://ai.google.dev/gemini-api/docs/rate-limits)).
- **Gemini terms.** The readable terms (May 2025) allow human review of free-tier input and output and require users to be 18+ ([archived terms](https://ai.google.dev/gemini-api/terms-archive/terms_05_20_25)). The current terms page could not be rendered.

**LLM judges are weak for Bangla dialects.** On 125 human-rated Vashantor translations:

- **Judge vs humans.** Agreement reached only **CCC 0.506** for Gemma-3-27B and **0.395** for GPT-OSS-120B.
- **Judge vs judge.** Gemini 2.5 Flash and GPT-OSS agreed at **CCC 0.861** ([arXiv 2603.21359](https://arxiv.org/html/2603.21359v1)).
- **Implication.** **Agreement among judges is not evidence of correctness.**

### Recommendation: model roles

**Generator.** Use **Gemini 3 Flash Preview** (free tier first, then paid Batch at $0.25 / $1.50 per 1M) as the primary Standard-Bangla generator. This rests on BnMMLU leadership and Gemini Flash's lead in the fixed-shot dialect study. Use **gpt-oss-120b** (medium reasoning) as a second generator, which adds stylistic diversity.

**Judge.** Use cross-family judging only: gpt-oss judges Gemini calls, and Gemini judges gpt-oss calls. Never let one family both generate and judge the same item.

**qwen3.8-27b.** Include it **in the pilot only**, as a cheap third candidate. It has no Bangla evidence, and Preview models can be withdrawn.

**Dialect converter.** Choose by measurement, not reputation. The prior evidence favours retrieval over any particular model.

### Recommendation: a ~$4 pilot without native speakers

**Stage A: choose the Standard-Bangla generator (≈3 days).**

- **Specs.** 40 code-sampled specs, stratified so every finding has ≥2 positives, plus negations and numerals.
- **Calls.** One call per spec from each of Gemini 3 Flash, gpt-oss-120b and qwen3.8-27b, giving 120 calls. A Gemini 3.1 Pro "upper bound" arm adds ≈$2 and can be dropped to save budget.
- **Label faithfulness.** A cross-family verifier extracts all 23 labels; compute micro-F1 against the spec. A regex check confirms that the specified temperature and duration appear.
- **Script hygiene.** Bengali-script share, Latin code-mixing rate, and any leaked reasoning.
- **Diversity.** distinct-1/2, self-BLEU, and mean pairwise distance under a Bengali SBERT. The validity papers for these metrics were not read (unverified).
- **Naturalness.** A two-judge 1–5 score, reported but given low weight because of the CCC figures above.
- **Decision rule.** Drop any model with label-F1 below 0.90 or Bengali-script share below 95%. Pick the cheapest model within 0.02 F1 of the best whose diversity is not more than 10% worse. If two pass, use both.

**Stage B1: real-reference intrinsic test, the key step that needs no native speaker.**

- **Held-out set.** Hold out 100 pairs per Vashantor dialect, plus Kothon Sylheti and Chittagonian (≈700 pairs), and index the rest.
- **Runs.** Translate each held-out standard sentence with each candidate at k = 0, 5 and 10 retrieved pairs, in batches of ~10 sentences so each request stays under 8K TPM.
- **Scores.** Compute chrF and BLEU (sacreBLEU) against the **real native-written dialect reference**. Also compute **chrF(output, standard source)** to catch copying: because closeness to the standard inflates scores, faithfulness must always be paired with a dialectness check.

**Stage B2: extrinsic test on calls.**

- **Runs.** Convert 20 Stage-A calls × 5 dialects with the top two B1 configurations, turn by turn.
- **Checks.**
  - Back-translate each converted call with a different family and compute round-trip chrF.
  - Re-extract the labels; F1 may drop by at most 0.03.
  - Measure **dialect-marker coverage**: the share of output tokens absent from standard vocabulary but present on that dialect's side of the corpus.
- **Decision rule.** Per dialect, pick the configuration with the best B1 chrF, provided its copy-chrF is lower than the k = 0 baseline, its round-trip chrF clears a threshold set from the B1 distribution (not from literature), and its label-F1 drop is ≤0.03.
- **Low-confidence dialects.** Flag any dialect far below the ~54.5 chrF reported for RAG on Vashantor as low-confidence, and down-weight it.

**Pilot cost** *(our arithmetic from listed prices; token counts assumed)*. Stage A runs on the free tiers, plus ≈$1.5–2 if a paid Gemini arm is kept. B1 is ~150 calls of 4–6K tokens, which fits the free tiers over a few days, with a ≈$0.8 paid fallback. B2 is ≈600 requests, mostly free, ≈$2–3 if run on paid Gemini 3 Flash. **Total ≈$4 if the Pro arm is dropped, ≈$5–8 if everything that does not fit the free tiers goes paid.**

### Recommendation: total paid budget *(our arithmetic)*

| Item | Volume | Unit cost (Gemini 3 Flash Preview Batch) | Cost |
|---|---|---|---|
| Pilot | as above | — | ≈$4 |
| Realistic call generation | ≈1,000 calls (1.5K in, 4K out) | ≈$0.0064 | ≈$6.4 |
| Dialect conversion | ≈500 calls (≈9K in with retrieval, 3K out) | ≈$0.0068 | ≈$3.4 |
| Judging gpt-oss calls on Gemini | ≈700 (3K in, 0.5K out) | ≈$0.0015 | ≈$1.1 |
| **Total** | | | **≈$15** |

All Groq usage (gpt-oss-120b generation, plus qwen3.8-27b or gpt-oss-20b judging Gemini output) stays on the single free key at **$0**. Using different Groq models for different roles is ordinary use of Groq's per-model limits within one key and one account; it is not a workaround. If the Gemini free tier turns out to be generous, paid spend falls accordingly.

---

## 7. Dataset table (every dataset examined for Question B)

Legend: **Verified** — Yes = licence quoted from primary page **and** file list/download route seen; Partial = only one; No = neither; Absent = confirmed not released. **No file was downloaded in any row.** Flags: **NC** = non-commercial, **SA** = share-alike. Licence text is quoted as returned by the primary page or the Mendeley API.

### 7.1 Bangla health / medical text

| Dataset (link) | Licence (quoted) | Size / format | Dialects / regions | Download | Health | Proposed use | Verified |
|---|---|---|---|---|---|---|---|
| [Bangla-HealthNER](https://github.com/alvi-khan/Bangla-HealthNER) | "All of the code and the dataset are being provided under the CC BY-NC-SA 4.0 License" **NC, SA** | 31,783 samples, BIO tags incl. Symptom; train/val/test (file format unverified) | Claims "dialects used by native speakers from various regions"; unlabelled | GitHub `Dataset` folder (use original, not unlicensed HF re-uploads) | Yes | Lexicon (Symptom spans), MLM, auxiliary NER | Yes (format unverified) |
| [BanglaCHQ-Summ](https://github.com/alvi-khan/BanglaCHQ-Summ) | Same sentence, CC BY-NC-SA 4.0 **NC, SA** | 2,350 question–summary pairs | Not stated | GitHub `Dataset` folder | Yes | MLM, lexicon | Yes (format unverified) |
| [DocTalkBN](https://arxiv.org/abs/2608.27110) | None stated | 1,515 calls, ~1.7M tokens, 557.63 h audio, JSON | "Opaque regional expressions", unquantified | anonymous.4open.science link (blocked) | Yes | If licensed: MLM, silver test | No |
| [Bengali Descriptive Symptoms-to-Disease](https://data.mendeley.com/datasets/c47cxw8cz4/1) | "CC BY 4.0" | One XLSX, 493,614 B; rows not stated | Not stated | Mendeley | Yes | Lexicon, MLM, weak supervision | Yes |
| [Disease-Symptom Associations](https://data.mendeley.com/datasets/rjgjh8hgrt/5) | "CC BY 4.0" | 85 diseases, 172 symptoms, 758 relations; 3 XLSX | Standard | Mendeley | Yes | Lexicon seed (Bangla–English) | Yes |
| [BNDSNER](https://data.mendeley.com/datasets/g7x8fxdpxj) | "CC BY-NC 4.0" **NC** | ~25k sentences, IOB2 Disease/Symptom; CSV 10.5 MB | Not stated | Mendeley | Yes | Lexicon, auxiliary NER | Yes |
| [Bangla-MedER](https://data.mendeley.com/datasets/jt4gywvwtj/2) | "CC BY 4.0" | 2,980 texts; no Symptom class; CSV | Not stated | Mendeley | Yes | MLM, disease terms | Yes |
| [Bengali Colloquial Primary Medical Issues](https://data.mendeley.com/datasets/4tt953xwk2/3) | "CC BY 4.0" | Two zips (251 KB, 702 KB); rows unverified | Colloquial; regions not stated | Mendeley | Yes | Lexicon, MLM | Yes (content unverified) |
| [KU-Bangla-Measles](https://data.mendeley.com/datasets/53dj5bmm8x/2) | "CC BY 4.0" | 2,000 YouTube comments + Romanised/English parallels; 4 XLSX | Not stated | Mendeley | Yes (measles: fever/rash) | Lexicon (rash, fever, red eye), MLM, Banglish | Yes |
| [Bangla Healthcare Severity](https://data.mendeley.com/datasets/37z8kgx79m/1) | "Creative Commons Attribution 4.0 International (CC BY 4.0)" | 5,263 queries, Emergency/Urgent/Routine/General; CSV+XLSX | Not stated | Mendeley | Yes | MLM; danger-sign wording | Partial (file sizes not confirmed) |
| [doctor_qa_bangla](https://huggingface.co/datasets/shetumohanto/doctor_qa_bangla) | Tag "apache-2.0" (empty card) | 5,135 rows, CSV/Parquet | Not stated; may be machine-translated | HF, ungated | Yes (paediatric fever, rash, cough) | MLM, lexicon | Yes |
| [bangla_medical_qa_cot_and_non_cot](https://huggingface.co/datasets/Arittra/bangla_medical_qa_cot_and_non_cot) | "apache-2.0" | 10,270 rows, 53 MB JSONL; MT with Gemma | Translationese | HF, ungated | Yes | MLM only | Yes |
| [BanglaHealth paraphrase](https://huggingface.co/datasets/faisal4590aziz/bangla-health-related-paraphrased-dataset) | Sidebar "cc-by-4.0" vs text "restricted to only non-commercial research purposes", CC BY-NC-SA 4.0 → treat **NC, SA** | 200,000 rows, 85.9 MB CSV | Standard (news) | HF | Yes | MLM (source sentences only) | Yes (conflict noted) |
| [bengali-medical-triage-conversations](https://huggingface.co/datasets/Irtisum/bengali-medical-triage-conversations) | "cc-by-nc-4.0" **NC** | 2,774 synthetic dialogues, JSON | Bengali, Banglish, English | HF, not gated | Yes (fever, chills, jaundice) | Synthetic augmentation / sanity dev; not a test set | Yes |
| [BanglaMedQA / BanglaMMedBench](https://huggingface.co/datasets/ajwad-abrar/BanglaMedQA) | Tag "cc-by-sa-4.0" vs card "Not given" **SA?** | 2,999 rows, CSV | None | HF, ungated | Yes (exam MCQ) | MLM only | Yes (conflict noted) |
| [MedBanglaTrust3](https://data.mendeley.com/datasets/r3vkg55nbc/1) / [BanHealthAIRespRelv3](https://data.mendeley.com/datasets/735b74kwbx/3) / [Dengue QA](https://data.mendeley.com/datasets/rzmvs27k66) | "CC BY 4.0" | 6,660 / 15,388 / 310 prompt–response items | Not stated | Mendeley | Yes | Lexicon, MLM | Partial (files unverified) |
| [MediBeng](https://huggingface.co/datasets/pr0mila-gh0sh/MediBeng) | Field "cc-by-4.0" vs badge Apache 2.0 | 4,799 rows, 325 MB audio+text, synthetic code-switched | — | HF, ungated | Yes | Marginal | Yes |
| [CoVaxBD](https://huggingface.co/datasets/khansun/CoVaxBD) | "agpl-3.0" | 83.9 KB code-mixed comments | — | HF, ungated | Partial (vaccines) | Marginal MLM | Yes |
| [MedMCQA-Indic (bn)](https://huggingface.co/datasets/ekacare/MedMCQA-Indic) | Unverified (API listing showed apache-2.0) | 4.18k test rows | — | HF | Yes (MCQ) | Low | Partial |
| [BanTMedQA](https://arxiv.org/abs/2611.39723) | cc-by-nc-sa-4.0, `gated: "manual"` | — | — | Needs approval — **excluded** | Yes | — | Yes (excluded) |
| MAYA-bangla-womens-health-qa ([HF search](https://huggingface.co/api/datasets?search=bangla%20health&limit=100)) | `gated: manual` | — | — | **Excluded** | Yes | — | Partial |
| [BTMD](https://huggingface.co/datasets/Faysal1000/BTMD) | "other", custom non-commercial; conditions to accept | 402 health of 6,058 items | — | Gated — **excluded** | Partial | — | Yes (excluded) |
| No-licence sets: [Bangla-medical-question-answering](https://huggingface.co/datasets/Shakil2448868/Bangla-medical-question-answering), [Bengali-Medical-Chatbot-Dataset](https://huggingface.co/datasets/Atanuc73/Bengali-Medical-Chatbot-Dataset), [Bengali-healthcare](https://huggingface.co/datasets/susnatak/Bengali-healthcare), [BanglaHealthText](https://github.com/sazzadcsedu/BanglaHealthText), [BenMRC](https://github.com/AbidRafy/BenMRC), [Bengali-health-fake-news](https://github.com/afsara-ben/Bengali-health-fake-news), HF re-uploads of HealthNER ([aksujana](https://huggingface.co/datasets/aksujana/BanglaHealthNER), [EsferSami](https://huggingface.co/datasets/EsferSami/Bangla_HealthNER)) | No licence → all rights reserved | 10 rows – 47.5k rows | — | **Excluded** | Mostly yes | — | Yes (excluded) |
| No data release: [Bangla_MedConv](https://github.com/CIMILab/Bangla_MedConv), [AmarDoctor](https://arxiv.org/abs/2510.24724), [medical NER benchmark](https://arxiv.org/abs/2609.29101), [Zenodo 17241790](https://zenodo.org/records/17241790) | — | — | — | Not downloadable | Yes | — | Absent |
| Not relevant: [shasthosetu](https://huggingface.co/datasets/ashik1236/shasthosetu-clinical-datasets) (CC BY-NC-SA, no symptom narratives), [MedChatIntent](https://huggingface.co/datasets/Badhon/MedChatIntent) (CC BY-NC-SA, "no clinical content") | as stated | — | — | HF | No | — | Yes |

### 7.2 Dialect ↔ standard Bangla text

| Dataset (link) | Licence (quoted) | Size / format | Dialects / regions | Download | Health | Proposed use | Verified |
|---|---|---|---|---|---|---|---|
| [Vashantor](https://data.mendeley.com/datasets/bj5jgk878b) | "Creative Commons Attribution 4.0 International (CC BY 4.0)" | 32,500 sentences; 2,500 standard × 5 dialects (Bangla-script and Banglish); CSV/JSON zips | Chittagong, Noakhali, Sylhet, Barishal, Mymensingh | Mendeley (unofficial HF mirror lacks licence) | No | Few-shot retrieval, lexicon mining, Probe A, pilot B1 | Yes |
| [Kothon](https://data.mendeley.com/datasets/2fv6vf9v2z) | "Creative Commons Attribution 4.0 International (CC BY 4.0)" | 8,000 Chittagonian + 9,300 Sylheti, with standard + English; XLSX in zip | Chittagong, Sylhet | Mendeley | No | Retrieval, lexicon, Probe A, B1 | Yes |
| [Merged dialect-bias corpus](https://data.mendeley.com/datasets/42gvc83xkg) | CC BY 4.0, "Creative Commons Attribution 4.0 International" | 15,376 pairs / 3,844 meanings; train/val/test CSV | Barishali, Chittagonian, Sylheti, Noakhali (+1,807 new Noakhali) | Mendeley | No | Retrieval, lexicon (overlaps Vashantor/ONUBAD) | Yes |
| [ChatgaiyyaAlap](https://data.mendeley.com/datasets/wtms9xbkkw) | "Creative Commons Attribution 4.0 International (CC BY 4.0)" | Pairs CSV 580 KB + dictionary.csv 52 KB; counts unverified | Chittagong | Mendeley | No | Lexicon seed, retrieval | Yes (counts unverified) |
| [Dwadash](https://data.mendeley.com/datasets/v9cf66fk2t) | "Attribution Noncommercial Sharealike 4.0 International" **NC, SA** | 20,414 source sentences; 11 varieties; zip 1.47 MB (paper: 51,541 pairs) | Sylhet, Chittagong, Barisal, Mymensingh, Noakhali, Rangpur, Rajshahi, Kishoreganj, Narail, Narsingdi, Tangail | Mendeley | No | Internal lexicon mining only; keep out of API prompts | Yes |
| [BanglaDial](https://data.mendeley.com/datasets/sx6ybcps2n) | "Creative Commons Attribution 4.0 International (CC BY 4.0)" | 60,729 labelled sentences, **not parallel**; CSV/XLSX | 11 dialects + standard | Mendeley | No | Dialect-ID training, TAPT | Yes |
| [ONUBAD](https://data.mendeley.com/datasets/6ft99kf89b/2) | "Creative Commons Attribution 4.0 International (CC BY 4.0)" | 6,160 words, 520 clauses, 3,920 sentences; **record lists no files** | Barisal, Sylhet, Chittagong + standard | Mendeley (check in browser); contents also inside 42gvc83xkg/ChatgaiyyaBench | No | Word-level lexicon seed | Partial |
| [BhashaRup](https://data.mendeley.com/datasets/5h5vkhm9n5) | "Creative Commons Attribution 4.0 International (CC BY 4.0)" | 2,500 Vashantor source sentences → 14,130 dialect sentences; CSV/XLSX | Pabna, Noakhali, Jashore, Rangpur, Mymensingh, Barishal, Chittagong | Mendeley | No | Retrieval, lexicon (dedupe against Vashantor) | Yes |
| [ANCHOLIK-NER](https://data.mendeley.com/datasets/gbkszkt8z3) | "Creative Commons Attribution 4.0 International (CC BY 4.0)" | 17,405 sentences; NER CSV per region; parallelism unconfirmed | Sylhet, Chittagong, Barishal, Mymensingh, Noakhali | Mendeley | No (no disease/symptom types) | TAPT | Yes (parallel unverified) |
| [ANUBHUTI](https://data.mendeley.com/datasets/mjxwby94yw) | "Creative Commons Attribution 4.0 International (CC BY 4.0)" | 2,500 sentences × 4 dialects; CSV | Mymensingh, Noakhali, Sylhet, Chittagong | Mendeley | No | Retrieval, Probe A | Yes |
| [BD-Dialect](https://data.mendeley.com/datasets/k769s4vk5z) | "Creative Commons Attribution 4.0 International (CC BY 4.0)" | 950 words + 950 clauses aligned; 113 MB zip incl. audio | Noakhali, Sylheti, Chittagong, Rajshahi, Mymensingh + standard | Mendeley | No | Lexicon seed | Yes |
| [Sylheti→Standard (5rmskrvh6g)](https://data.mendeley.com/datasets/5rmskrvh6g) | "Creative Commons Attribution 4.0 International (CC BY 4.0)" | 5,002 pairs; CSV | Sylhet | Mendeley | No | Retrieval, Probe A | Yes |
| [FeniVerse](https://data.mendeley.com/datasets/25r923frfj) | "Creative Commons Attribution 4.0 International (CC BY 4.0)" | 4,094 English/standard/Feni triples; CSV+XLSX | Feni (Noakhali region) | Mendeley | No | Retrieval, Probe A | Yes |
| [BanglaRegionalTextCorpus](https://data.mendeley.com/datasets/92r62h4k5k) | "Creative Commons Attribution 4.0 International (CC BY 4.0)" | 4,653 sentences + regional_vocabularies_List.xlsx | Rangpur, Barisal, Narail, Khulna | Mendeley | No | Lexicon (only Khulna/Narail parallel source) | Yes |
| [ChattogramSent](https://data.mendeley.com/datasets/k6hts2ktxw) | "Creative Commons Attribution 4.0 International (CC BY 4.0)" | 7,052 Chittagonian items aligned to standard + English; 2 CSV | Chittagong | Mendeley | No | Retrieval, Probe A | Yes |
| [Bangla Dialect Dataset (sm63ryv5dt)](https://data.mendeley.com/datasets/sm63ryv5dt) | "Creative Commons Attribution 4.0 International (CC BY 4.0)" | One XLSX, 7 regional columns + standard (~5,131 per BanglaDial paper) | Regions not named | Mendeley | No | Retrieval | Yes (regions unverified) |
| [ChatgaiyyaBench](https://huggingface.co/datasets/AsifZaman1912/ChatgaiyyaBench) | Tag "cc-by-4.0" | 15,288 deduplicated records; lexicon.json, 656 rules_ctg.json | Chittagonian, Sylheti, Barishal, Noakhali, Mymensingh, Rajshahi | HF (no gate seen) | No | Lexicon + transduction rules | Yes (download untested) |
| [ChattoBan](https://data.mendeley.com/datasets/mfsg573r9t) | CC BY 4.0 | 6,151 labelled sentences, not parallel | Chittagong vs standard | Mendeley | No | Dialect ID, TAPT | Yes |
| [BanglaDial-Abuse](https://arxiv.org/pdf/2610.01150) | CC BY 4.0 (from paper; Zenodo page not opened) | 1,000 synthetic abusive rewrites | Standard, Chattagram, Sylhet, Barishal | Zenodo | No | Low value | Partial |
| [BRWDS](https://data.mendeley.com/datasets/6pd2c48m66) | "Creative Commons Attribution 4.0 International (CC BY 4.0)" | 347 words × 8 divisions; XLSX | Dhaka, Chittagong, Mymensingh, Sylhet, Rajshahi, Khulna, Barishal, Rangpur | Mendeley | No | Lexicon (Dhaka/Khulna/Rajshahi) | Yes |
| [Syloti Living Dictionary](https://livingdictionaries.app/syloti) | "Ask the dictionary's team first — attribution doesn't replace permission" | — | Sylheti | **Excluded** (permission needed) | No | — | Yes (excluded) |
| [Sylheti parallel corpus (fahim-ling)](https://huggingface.co/api/datasets?search=sylheti&limit=100) | cc-by-nc-4.0, `gated: manual` | — | Sylhet | **Excluded** | No | — | Partial |
| [BhasaBodh](https://aclanthology.org/2025.banglalp-1.9), [DIALTSA-BN 600](https://aclanthology.org/2025.banglalp-1.26), [Sylheti-CAP](https://aclanthology.org/2025.banglalp-1.24), [RAG pairs](https://aclanthology.org/2025.banglalp-1.22) | Not stated | — | Chittagong, Sylhet, others | No link | No | — | Absent |
| [5-Dialects-BN](https://arxiv.org/pdf/2609.09964) | "CC-BY-SA 4.0" **SA** (per paper) | 6,000 entries | Chittagong, Noakhali, Sylhet, Barisal, Rangpur | "HF and Kaggle", no URL | No (excludes medical) | — | Absent |
| Bhashamul / REGIPA ([via PMC12597015](https://pmc.ncbi.nlm.nih.gov/articles/PMC12597015/)) | Unverified | 39,152 sentences | 6 dialects | Kaggle page not found | No | — | No |
| [Desher Vasha](https://data.mendeley.com/datasets/6fv9dbh5kr/1), [Balanced Six-Region Dialect ID](https://data.mendeley.com/datasets/4gx4y95mn3) | Not opened | — | Bangladesh | Mendeley | Unknown | — | No |

### 7.3 Dialect + health

| Dataset (link) | Licence (quoted) | Size / format | Dialects | Download | Health | Proposed use | Verified |
|---|---|---|---|---|---|---|---|
| [BanglaCHQ-Prantik](https://aclanthology.org/2025.banglalp-1.18) | None stated | 2,350 Sylheti + 500 Chittagonian | Sylhet, Chittagong | **No URL anywhere** (HF, GitHub searched) | Yes | Watch for release; likely NC-SA if derived from CHQ-Summ (inference) | Absent |
| [BanglaMedBench](https://raw.githubusercontent.com/alamint349/BanglaMedBench/main/README.md) | "TODO: License" | v0.1.0; `data/dialect/*.jsonl` → HTTP 404 | Sylheti, Chittagonian, Rangpuri | Not released | Yes | Watch for release | Absent |
| [Bengali biomedical ASR](https://arxiv.org/html/2406.12931v1) | No data statement | 15.72 h Sylheti symptom speech, 1,264 symptoms | Sylhet | None | Yes | — | Absent |
| [BanglaMedAssist (efaz1401)](https://github.com/efaz1401/BanglaMedAssist-A-Dialect-Aware-Bengali-Symptom-to-Specialist-Recommender) | Unverified | Unverified | "Dialect-aware" | GitHub page unreadable | Yes (claimed) | Check manually | No |
| [Bhasha-Arogya](https://raw.githubusercontent.com/srizoni-maity/Bhasha-Arogya_Cross-Language-Healthcare-Chatbot/main/README.md) | — | App only, no dataset | "Village-level" | — | Yes | — | Absent |
| [Dialect bias benchmark](https://arxiv.org/html/2603.21359v1) / [DialRes 2026](https://aclanthology.org/2026.dialres-1.24/) | — | 41 health of 400 questions / 15 dialects, not health | 9 / 15 dialects | No release links | Partial / No | — | Absent |

### 7.4 West Bengal / Indian-side Bangla

| Dataset (link) | Licence (quoted) | Size / format | Regions | Download | Health | Proposed use | Verified |
|---|---|---|---|---|---|---|---|
| [VAANI](https://huggingface.co/datasets/ARTPARK-IISc/Vaani) | "cc-by-4.0"; click-through ("accept the conditions") | Bengali 2,369 h audio / 162.4 h transcribed; WB districts ≈152.6 h transcribed (our sum; may include other languages) | Alipurduar, Cooch Behar, Dakshin Dinajpur, Darjeeling, Jalpaiguri, Jhargram, Kolkata, Malda, N 24 Parganas, Paschim Medinipur, Purulia | `load_dataset("ARTPARK-IISc/VAANI", "<Language>")`, token; Bengali config name unverified | Not stated | WB dialect lexicon, TAPT text, ASR test | Yes |
| [Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha) | "cc-by-4.0" | ~30.0B Bengali tokens (10.6B verified) | Indian web Bengali (unlabelled) | `load_dataset(..., data_dir="verified/ben")` | Unlabelled | TAPT for Kolkata register | Yes |
| [IndicCorp v2](https://huggingface.co/datasets/ai4bharat/IndicCorpV2) | Truncated: "…will be […] license" | ben_Beng ~29.6M rows | Indian web | HF | Unlabelled | TAPT once licence confirmed | Partial |
| [KamtaCorpus](https://neurips.cc/virtual/2026/162664) | "it will be released under CC BY 4.0" | 348,688 words / 33,922 sentences | Kamtapuri/Rajbanshi (North Bengal) | No URL found ([OpenReview](https://openreview.net/forum?id=kGZPzc3Brz)) | No | North Bengal lexicon if released | No |
| [Grierson LSI (DSAL)](https://dsal.uchicago.edu/books/lsi/) | No terms stated | Vol. 5 Pt. 1 specimens; text + images | Historical Eastern Indo-Aryan incl. Rarhi, Manbhumi | Viewable online | No | Hand-built historical glossary | Partial |
| [Multilingual Cloud Corpus (EBLICT)](https://arxiv.org/html/2603.05272v2) | None stated; bulk access by email | 42 Bangladeshi ethnic varieties | No WB | **Excluded** (email) | No | — | Yes (excluded) |
| [Local-Guide-slang-translator](https://github.com/sumanbiswas15/Local-Guide-slang-translator) (from [GitHub search](https://api.github.com)) | MIT | Hobby "West Bengal slang" guide; data not inspected | West Bengal | GitHub | Unknown | Possible slang seed | No |

### 7.5 Dialect / regional speech with transcripts (ASR testing only)

| Dataset (link) | Licence (quoted) | Size / format | Regions | Download | Health | Proposed use | Verified |
|---|---|---|---|---|---|---|---|
| [VAANI](https://huggingface.co/datasets/ARTPARK-IISc/Vaani) | "cc-by-4.0", click-through | see 7.4 | 11 WB districts | HF | No | WB-accent ASR test | Yes |
| [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) | "This dataset is released under the CC BY 4.0." click-through | 23.7K h total, 11.2K transcribed; Bengali hours not stated | 400+ Indian districts (WB breakdown unverified) | HF or `wget` archives | Unverified | Conversational ASR test | Yes |
| [Shrutilipi](https://huggingface.co/datasets/ai4bharat/Shrutilipi) | "This dataset is released under the CC BY 4.0." click-through | 6,400+ h all languages | All India Radio news | `load_dataset(...,"bengali")` | No | Radio-register ASR test | Yes |
| [Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath) | "cc-by-4.0" vs "CC0 license" (both permissive) | 1,684 h, 12 languages | 203 districts | HF, click-through | No | Read-speech baseline | Yes |
| [FLEURS bn_in](https://huggingface.co/datasets/google/fleurs) | "All datasets are licensed under the Creative Commons license (CC-BY)." | 4.33k rows | Indian Bengali, read | `load_dataset("google/fleurs","bn_in")` | No | Clean baseline | Yes |
| [OpenSLR 37](https://www.openslr.org/37/) | "Attribution-ShareAlike 4.0 (CC BY-SA 4.0)" **SA** | bn_in 416M, bn_bd 586M zips | Read TTS speech | Direct HTTP | No | Evaluation only | Yes |
| [RegSpeech12](https://www.kaggle.com/datasets/mdrezuwanhassan/regspeech12) | Not stated in [paper](https://arxiv.org/pdf/2510.24096); Kaggle field unread | >100 h, 21,313 segments | 12 Bangladeshi regions | Kaggle (login) | No | ASR test once licence read | No |
| [BRADS](https://data.mendeley.com/datasets/33khhwbhwn/2) | "Creative Commons Attribution 4.0 International (CC BY 4.0)" ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12594939/)) | 2,439 isolated-word clips | 8 Bangladeshi divisions | Mendeley | No | Low value | Yes |
| [Ben-10](https://aclanthology.org/2025.ijcnlp-short.17) | Not stated | 78 h | Unstated | No URL | No | — | No |
| [OOD-Speech / Bengali.AI](https://bengaliai.github.io/asr) | Not stated; competition rules | 1,177.94 h train; 23.03 h test | "South Asia" | Kaggle competition / Common Voice | No | — | No |
| [Common Voice bn](https://commonvoice.mozilla.org/bn/datasets) | Page JS-only | Unverified | — | — | No | — | No |
| [Sylheti speech corpus (Asib-104)](https://github.com/Asib-104/ASR-Sylheti-audio-to-sylheti-text-BanglaT5-sylheti-text-to-standard-bangla-) | GitHub licence = None | — | Sylhet | **Excluded** | No | — | Yes (excluded) |
| Not opened: [777wsgjgtm](https://data.mendeley.com/datasets/777wsgjgtm), [mwcwbwzf7r](https://data.mendeley.com/datasets/mwcwbwzf7r/1), [RBVD](https://data.mendeley.com/datasets/cwz5fgxznr), [BanglaTalk](https://arxiv.org/pdf/2510.06188), [bnspeech](https://huggingface.co/datasets/Emulated-Inc/bnspeech), [vaani-asr](https://huggingface.co/datasets/psk/vaani-asr); not checked: BanglaAccento, SUBAK.KO, BanSpeech | Unverified | — | — | — | — | — | No |

---

## 8. Claims that could not be verified

| Claim or quantity | Why unverified | How to resolve |
|---|---|---|
| Groq free-plan limits equal the listed 30 RPM / 1K RPD / 8K TPM / 200K TPD | Page merges the Free and Developer headings ([Groq](https://console.groq.com/docs/rate-limits)) | Read the limits in the Groq console |
| Gemini free-tier RPM/RPD/TPM per model | No longer published ([rate limits](https://ai.google.dev/gemini-api/docs/rate-limits)) | AI Studio dashboard |
| Current (post-May-2025) Gemini API terms | Live terms page renders client-side | Read in a browser |
| Gemma-3-27B free availability via the Gemini API | Not on the pricing extract | AI Studio model list |
| Bangla quality of `qwen/qwen3.8-27b` | No evaluation found | Pilot Stage A/B1 |
| Tokens per generated call, judge call and conversion; Bangla tokenizer fertility for Gemini, gpt-oss, Qwen and mmBERT (Gemma 2) | Estimates only | Measure `usage` on the first 3 calls; tokenise Vashantor |
| Acceptance rate after judging (70–85% assumed) | No Bangla evidence | Pilot |
| Width of the call-level bootstrap CI on ~120 dev-B calls | Must be computed locally | First sweep point |
| Kaggle weekly GPU quota; Laya's epoch count; per-item cost of long items | Not in sources | Kaggle account; first run |
| mmBERT 322M vs 307M parameters | Paper reports 307M ([arXiv 2509.06888](https://arxiv.org/html/2509.06888v1)) | Count Laya's parameters directly |
| ONUBAD file availability | API lists no files | Browser "Download All" |
| ChatgaiyyaAlap pair and dictionary counts; file formats for HealthNER and CHQ-Summ; 4tt953xwk2 content; 37z8kgx79m file sizes | Files not opened | Download and inspect |
| Whether clinical dialect words (গুডি, উডছে, খাইবার) occur in any corpus | Not grepped | Day-1 grep |
| How many parallel sentences per dialect contain clinical cues (Probe A size) | Not counted | Grep standard sides against the whitelist |
| DocTalkBN licence and download | Anonymous link blocked | Re-check for HF/GitHub release |
| BanglaCHQ-Prantik release location; its numeric scores' consistency (17 vs 9 translators; GPT-4o vs mini) | No URL; paper inconsistent | Watch HF/GitHub |
| BanglaMedBench data at paths other than README-listed ones | Repo tree not listable | Check repo in browser |
| BanglaMedAssist (efaz1401) contents and licence | Page unreadable | Browser |
| Kothon BLEU/chrF baselines; per-dialect Dwadash scores; IndicTrans2/NLLB-600M on Vashantor/Kothon; BhasaBodh size | Articles not readable or results not found | Read Data in Brief article; Dwadash HTML |
| Dwadash size (14,562 rows / 51,541 pairs vs 20,414 source sentences) and GitHub Apache vs Mendeley NC-SA | Version and licence mismatch | Use the Mendeley licence; compare versions |
| BLP 2025.banglalp-1.22 and arXiv 2512.14179 are the same study | Numbers match; not formally confirmed | Compare author lists and PDFs |
| Whether Multi-VALUE's "Multi" training replaced or mixed with standard data | Fetched text unclear | Read §5 of the paper |
| Pecher et al. per-language Telugu numbers | Not extracted | Read the paper's appendix |
| Synthetic-data scaling law ([arXiv 2503.19551](https://arxiv.org/abs/2503.19551)), Dror et al. test recommendations, ProGen/SuperGen numbers, learning-curve shape reviews | Not read | Read if needed |
| Hada et al. 2024 findings on LLM evaluators for low-resource languages | Existence confirmed only ([ACL](https://aclanthology.org/2024.findings-eacl.71)) | Read |
| Validity of distinct-n, self-BLEU, embedding diversity, round-trip chrF and dialect-marker coverage as quality proxies | No papers fetched | Treat as heuristics |
| T4 runtimes for BanglaT5 fine-tuning (~1–2 h) and mmBERT TAPT (tens of minutes) | Reasoned, not measured | Time one run |
| RegSpeech12, Ben-10, OOD-Speech, Common Voice bn licences; BanglaAccento, SUBAK.KO, BanSpeech | Not readable or not checked | Kaggle licence field; browser |
| Bengali hours in IndicVoices/Shrutilipi/Kathbath; WB district metadata in IndicVoices; VAANI Bengali config name; non-Bengali share of WB VAANI hours | Not on cards | Load metadata |
| IndicCorp v2 data licence; KamtaCorpus download; DSAL Grierson reuse terms; Bhashamul/REGIPA Kaggle licence | Truncated or missing | Browser |
| doctor_qa_bangla origin (possibly machine-translated); MedMCQA-Indic licence | Empty or truncated card | Inspect files |
| That sending NC-licensed text to the free Gemini tier conflicts with NC terms | Legal inference, not verified | Avoid it to be safe |
| Linguistic analysis of গুডি উডছে as গুটি উঠছে (ট/ঠ→ড) | No native speaker | Corpus frequency evidence |

---

## Conclusion

The evidence points to inverting the original question. Laya's bottleneck is unlikely to be the *amount* of synthetic data: the template base is already larger than every synthetic budget in the literature. It is far more likely to be **distribution mismatch**, of two measured kinds. Synthetic dialogue is several times less disfluent than real speech. And every LLM, zero-shot, misses Bangla dialect vocabulary. Both problems respond to structure, not volume: specs whose length and messiness are calibrated to the real call-ins, and dialect knowledge injected as an explicit, auditable lexicon rather than hoped for from a generator. The learning curve then serves mainly to prove when to stop spending, and with only ~120 calls per dev split, "the next doubling is not detectably better" is the honest ceiling on what it can show.

The sharpest gap is the absence of any downloadable resource that pairs Bangla dialect with health vocabulary. Every dialect corpus is everyday conversation, and the two dialect-health benchmarks are announced but unreleased. Until that changes, the project's own mined clinical lexicon and its Probe A consistency gap will be the field's only measurement of clinical dialect robustness in Bangla. That makes the day-one grep for গুডি and খাইবার the highest-value experiment on this list: if those words are absent from every CC BY corpus, no amount of generation or pretraining will teach them, and the limit should be stated plainly in the paper.
