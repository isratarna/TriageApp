# Missing method families for symptom extraction and status detection (research notes)

Date of research: 2026-12-14. Scope: method families beyond rule-based medspaCy/ConText, TF-IDF + logistic regression, fine-tuned ClinicalBERT, and prompted LLMs. Evidence prefers 2021-2026.

Conventions: every number below is copied from a fetched or searched source. Items marked **UNVERIFIED** were not confirmed from a primary page in this session. Items marked **GAP** were not found.

## Reference benchmark (context)

### Takeaway
The Lindvall-lab benchmark reports only LLM results, with no rule-based or ML baseline and no latency figures. The reviewer point therefore stands: the benchmark paper itself does not show that cheap alternatives fail.

### Cited Findings
- Dataset: 264 simulated patient-physician transcripts in OSCE format, taken from the public Fareez et al. dataset (272 conversations, 8 excluded); 3,085 non-overlapping excerpts, each under 200 tokens; 16 symptoms plus "Other"; 2,087 excerpts (68%) contain at least one symptom. Coding: 2 of 3 coders in Label Studio plus adjudication; ICC 0.92 (presence), Cohen's kappa 0.91 (specific symptoms). Source: [PMC13354605](https://pmc.ncbi.nlm.nih.gov/articles/PMC13354605/); index page [JAMIA Open ooag134](https://academic.oup.com/jamiaopen/article/9/4/ooag134/8732327).
- Zero-shot overall F1 (temperature 0.0): GPT-4.1 0.88 (0.87-0.89); GPT-4.1 Mini 0.87; GPT-4.1 Nano 0.79; GPT-4o Mini 0.84; Llama-3.1 0.82; Llama-3.2 0.52 (0.50-0.54); Llama-3.3 0.87; DeepSeek-V3 0.85; Kimi K2 0.85. Source: [PMC13354605](https://pmc.ncbi.nlm.nih.gov/articles/PMC13354605/). Per-symptom F1 for pain 0.66-0.76, cough 0.84-0.88, shortness of breath 0.74-0.78 (table values as fetched; the search snippet's "0.66-0.88" range mixed overall and per-symptom values).
- All nine models are large hosted or frontier-scale models (OpenAI, Meta, DeepSeek, Moonshot). No model under 4B was evaluated. Source: same.
- Repository: [lindvalllab/symptom-extraction-demo](https://github.com/lindvalllab/symptom-extraction-demo) (per the paper).

### Inferences
- Our benchmark needs the same 3,085 excerpts with labels for present, absent and not discussed. Confirm that the public labels contain absent/negated status, not just presence. **UNVERIFIED** whether the released labels distinguish absent from not discussed; the paper reports presence.
- Any cheap-baseline claim must be run on these excerpts, since the paper gives no baseline to compare against.

### Gaps
- No latency or compute numbers in the benchmark paper.

---

## Family 1 (highest priority): knowledge-based concept extraction plus negation (QuickUMLS, scispaCy/UMLS linker, negspacy/NegEx, MetaMap Lite, cTAKES, CLAMP)

### Takeaway
This is the strongest cheap baseline we are missing from the research plan. NegEx-style rules score well on the absent class, and ConText-based baselines reach F1 0.95 on Dutch clinical text. Speed claims exist for QuickUMLS, but the ms-per-document numbers were not extracted.

### Cited Findings
- Dutch clinical text: the best models reach F1 0.95; the rule-based baseline uses medspaCy's ConText with Dutch triggers, and transformer and biLSTM models outperform it on F1, precision and recall. Source: [van Es et al., BMC Bioinformatics 2022](https://link.springer.com/article/10.1186/s12859-022-05130-x).
- i2b2 2010 assertion test (per-class F1): NegEx absent 0.897, the only class scored (weighted avg 0.897). Source: [arXiv 2503.17425](https://arxiv.org/html/2503.17425) (Table 2).
- Radiology reports, negated-term detection: medspaCy recall 0.795, precision 0.356, F1 0.492; CAN-BERT F1 0.777 on the same evaluation. Source: [Springer 2024 radiology LLM study](https://link.springer.com/article/10.1007/s10278-024-01274-9). This is a different task and shows medspaCy scoring low when used out of domain.
- Older rule-based numbers, different datasets (not comparable): ConText 93 F1 (UPMC, 6 note types); NegEx 80.35 F1 (UPMC ICU discharge summaries). Source: review table cited in the search results, [Springer 2022 Dutch paper](https://arxiv.org/pdf/2209.00470). **UNVERIFIED** against the primary source.
- negspacy (NegEx implementation) inside a downstream clinical event task: macro precision 0.82, recall 0.88, F1 0.85. Source: search result, CLPsych-style paper; **UNVERIFIED** against primary.
- QuickUMLS: 2.5 to 135 times faster than MetaMap and cTAKES on consumer drug reviews. Source: [QuickUMLS paper](https://ir.cs.georgetown.edu/downloads/quickumls.pdf). The per-document ms values are in a table that was not extracted, so they are **UNVERIFIED**.
- scispaCy UMLS linker: load time about 20-30 s per a GitHub issue (approximately 5 years old, so treat as **UNVERIFIED** for current versions). Source: [scispaCy issue 402](https://github.com/allenai/scispacy/issues/402). Accuracy comparison (EMNLP 2022 entity-linking study): scispaCy mean accuracy 63.3 vs QuickUMLS 32.3. Source: [ACL Findings EMNLP 2022](https://aclanthology.org/2022.findings-emnlp.61.pdf). This is entity linking, not status detection.

### Inferences
- Concept extraction plus NegEx/ConText is cheap (CPU, no training) and should run on 3,085 excerpts in minutes. Throughput is an inference, not a measured number.
- Rule baselines are sensitive to the domain. Their scores on the Lindvall excerpts (conversational, lay wording, no ICD/SNOMED-style phrasing) are not predictable from clinical-note results.

### Gaps
- No published ms-per-document numbers for QuickUMLS, scispaCy, MetaMap Lite, cTAKES or CLAMP on conversational text. MetaMap Lite, cTAKES and CLAMP were not searched.
- No primary-source negspacy vs medspaCy comparison on one shared corpus.

---

## Family 2: fine-tuned assertion-status classifiers (AssertionDL, FewShotAssertion, BFSC/BioBERT, prompt-based BERT)

### Takeaway
This is the most important missing family. Small supervised assertion classifiers run in seconds on CPU for 100 rows and reach weighted F1 0.90-0.96 on i2b2 2010 status labels. They are the strongest cheap ML baseline for the present/absent/not discussed task.

### Cited Findings
- i2b2 2010 official test split, six assertion classes (present, absent, possible, hypothetical, conditional, associated with someone else). Weighted average: BFSC (BioBERT) 0.957; AssertionDL 0.907; FewShotAssertion 0.929; prompt-based BERT (Wang et al., 2022) 0.951; GPT-4o 0.901; NegEx 0.897 (absent only). Source: [arXiv 2503.17425](https://arxiv.org/html/2503.17425) (Table 2). Per-class present/absent: BFSC 0.975/0.972; AssertionDL 0.941/0.898; GPT-4o 0.937/0.891.
- Latency (Table A3), seconds per 100 rows, CPU / GPU: AssertionDL (11M params) 3 / 2; FewShotAssertion (109M) 5 / 2; BFSC (110M) 5 / 4; NegEx 1 / 1; ContextualAssertion 2 / 1. Source: same paper.
- Caveat in that paper: commercial APIs were scored only on entities their own NER also found, with partial matches in 28-35% of cases. The authors say this may skew results. Source: same.
- Authorship and vendor: the 2503.17425 paper's commercial comparators include John Snow Labs (JSL) models. **UNVERIFIED** whether authors are JSL employees; check before citing as neutral.

### Inferences
- Among the families we have not yet planned, this one is the cheapest to run on 3,085 excerpts (CPU, minutes). It needs training data: i2b2 is clinical notes, so domain transfer to conversational English needs its own dev-A/dev-B evaluation.
- It is a fair stand-in for the "fine-tuned ClinicalBERT" arm and should be included as a second supervised baseline.

### Gaps
- No conversational-text results for these models.

---

## Family 3: zero-shot NLI classifiers (BART-large-MNLI, DeBERTa-v3 NLI)

### Takeaway
No clinical F1 found. Use general-domain numbers only as context, and plan a local run on the excerpts.

### Cited Findings
- DeBERTa-v3-large zero-shot model card: evaluated on 28 text classification tasks with macro-F1; facebook/bart-large-mnli is its main baseline. The card includes no clinical data. Source: [Hugging Face model card](https://huggingface.co/MoritzLaurer/deberta-v3-large-zeroshot-v2.0).
- BTZSC benchmark: bart-large-mnli average F1 0.52 in one table and 0.67 in another, on non-clinical tasks. Models trained on diverse NLI sets (MNLI, ANLI, WANLI, FEVERNLI, LINGNLI) outperform bart-large-mnli. Source: [BTZSC arXiv 2603.11991](https://arxiv.org/html/2603.11991). The two tables disagree, so the discrepancy is noted, not resolved.
- Gera et al. (EMNLP 2022): accuracy (not F1) on general tasks for roberta-large-mnli, deberta-large-mnli-zero-cls and bart-large-mnli. Source: [ACL Anthology 2022.emnlp-main.73](https://aclanthology.org/2022.emnlp-main.73.pdf).

### Inferences
- NLI is a plausible "zero-shot status" arm. Hypotheses such as "The patient has cough" against the excerpt could split present/absent. Expect it to fail on negation scope without a clinical training set. **UNVERIFIED** (no clinical evidence found).
- Compute: a BART-large (400M) model on a free Kaggle GPU runs 3,085 excerpts times about 3 hypotheses per symptom times 16 symptoms in under an hour. This is arithmetic from parameter count, not a measured time.

### Gaps
- No clinical or conversational F1 for any NLI zero-shot model.

---

## Family 4: zero-shot biomedical NER (GLiNER, GLiNER-BioMed)

### Takeaway
GLiNER-BioMed is a real zero-shot option, but it extracts spans, not status. It needs a separate assertion step. Clinical and French results vary widely.

### Cited Findings
- Zero-shot micro-F1 across eight biomedical datasets: 59.77%, 5.96 points above the strongest baseline (peer-reviewed Bioinformatics version). The large uni-encoder is best zero-shot on 5 of 8 datasets, including N2C2 2018. Source: [Bioinformatics btag322](https://academic.oup.com/bioinformatics/advance-article/doi/10.1093/bioinformatics/btag322/8690923).
- Few-shot: the bi-encoder variant reaches 70.39% F1 with 10 labeled examples, with higher throughput. Source: same.
- arXiv v1 reports 53.81% for GLiNER v2.5-large zero-shot (earlier version; the journal number is the one to cite). Source: [arXiv 2504.00676v1](https://arxiv.org/html/2504.00676v1).
- Caveat: a 2026 French clinical study found large variation across datasets; one French clinical model fell to about 10% F1 on transcribed speech. Source: [SHTI 2026 French GLiNER study](https://journals.sagepub.com/doi/10.3233/SHTI260301). Transcribed speech is the closest match to our setting, so this is the most relevant warning.

### Inferences
- The transcribed-speech result suggests GLiNER-BioMed may perform poorly on the Lindvall excerpts. Include it as a zero-shot arm, but plan for a low score and report it honestly.
- Compute: a small GLiNER model is designed for CPU use. **UNVERIFIED** CPU speed (no per-document latency found).

### Gaps
- No per-document latency numbers for GLiNER. No conversational-text F1.

---

## Family 5: embedding similarity and SetFit few-shot classifiers (sentence-transformers, SapBERT)

### Takeaway
Plausible for a few-shot status arm, but no verified numbers on clinical or conversational text were found. Treat as a gap to fill, not a result.

### Cited Findings
- SetFit: contrastive fine-tuning of a sentence transformer plus a classifier head; prompt-free few-shot classification; competitive with eight labeled examples per class on general benchmarks. Source: [Tunstall et al., arXiv 2209.11055](https://arxiv.org/pdf/2209.11055).
- Clinical assertion detection with a modified SetFit (2025) reports robust few-shot performance on i2b2. Numbers were not extracted. Source: [arXiv 2503.17425](https://arxiv.org/pdf/2503.17425) (same paper as Family 2; **UNVERIFIED** numbers).
- Biomedical multilabel with bio-domain embeddings: SetFit beats general-purpose embeddings, the gap largest in few-shot. Source: [Medium post](https://moshewasserblat.medium.com/bio-embedding-vectors-for-real-use-case-multi-label-text-classification-d6c408ddb156). Non-primary; **UNVERIFIED**.
- Siamese few-shot clinical sentence classification: BioClinicalBERT-based SOE-SNN, precision 0.65, recall 0.51, F 0.55 in 8-shot. Source: [arXiv 2208.14923](https://arxiv.org/pdf/2208.14923). Different task.

### Inferences
- Embedding-plus-SetFit needs 8-16 labeled excerpts per class, which fits our dev split (dev-A/dev-B; training must not use the test split).

### Gaps
- No head-to-head SetFit vs TF-IDF vs ClinicalBERT on clinical status.

---

## Family 6: small language models (under 4B) run locally

### Takeaway
Small models are the family that answers the speed question most directly, but their accuracy on clinical extraction is mixed and often unreliable without a benchmark on our data.

### Cited Findings
- MedGemma 1.5 4B (Google, vendor-reported): EHR dataset 2 macro-F1 91 (MedGemma 1 4B: 78); EHR dataset 4 macro-F1 64 (MedGemma 1: 25); Mendeley lab-report 85 macro-F1 (both 4B variants). Source: [MedGemma 1.5 tech report, arXiv 2604.05081](https://arxiv.org/html/2604.05081v1). Vendor numbers, not replicated.
- Independent: a local clinical-note structuring study with MedGemma 4B reports per-keyword lab F1 plateauing near 0.52. Preprint, not peer-reviewed. Source: [Research Square preprint](https://assets-eu.researchsquare.com/files/rs-10266000/v1_covered_fed482bf-1e06-4d72-a45f-041cec7cc9b0.pdf?c=1783611743). Medical order extraction study reports hallucination and copying of few-shot examples in MedGemma-4B. Source: [arXiv 2511.10583](https://arxiv.org/pdf/2511.10583).
- Zero-shot open-model comparison (search snippet, **UNVERIFIED** source attribution, the paper could not be fetched): Phi-4-14B, Qwen-2.5-14B and DeepSeek-R1-14B competitive; Llama-3.1-8B 0.588; Llama-3.2-3B 0.271; about 0.75 for the 14B models. Source snippet: [arXiv 2605.04221 or 2507.20859 search results](https://arxiv.org/pdf/2605.04221).
- Latency: the search snippet reports few-shot prompting adds about 40-70% latency on the lab-extraction study. **UNVERIFIED** (fetched PDF was binary and unreadable). Source: [JAMIA Open ooaf109](https://academic.oup.com/jamiaopen/article/8/5/ooaf109/8270821).

### Inferences
- Sub-4B models (Llama-3.2-3B, MedGemma-4B) look weak on zero-shot extraction. Qwen 2.5 7B and Phi-4 14B are above the "small" cut-off, so they belong in the large-LLM tier.
- A quantized 3-4B model on a Kaggle GPU runs 3,085 excerpts in a few hours, but this is an inference, not a measurement.

### Gaps
- No published tokens/s or latency for Phi, Qwen, Llama or Gemma on clinical extraction with explicit hardware. The arXiv 2507.20859 PDF could not be read.

---

## Family 7: large LLMs with latency data (reference tier)

### Takeaway
The only published latency measurement found for an LLM in this area is the JSL table: fine-tuned 8B LLM at 294 s per 100 rows on GPU, roughly 100 times slower than the supervised DL assertion model.

### Cited Findings
- JSL fine-tuned LLM (8B), i2b2 assertion: weighted avg 0.962 (highest in the table); 294 s per 100 rows on GPU (N/A on CPU). Source: [arXiv 2503.17425](https://arxiv.org/html/2503.17425) (Table 2, Table A3). The paper's own authors describe the LLM as "100 times slower" than the DL approach.
- Derived arithmetic (not an estimate): 3,085 rows / 100 x 294 s = 9,070 s, about 2.5 hours at that GPU speed, from the published table.

### Gaps
- GPU model and batch size for the 294 s figure are not given in the snippet. **UNVERIFIED** hardware.

---

## Family 8: commercial clinical NLP APIs (AWS Comprehend Medical, Azure Text Analytics for Health, Google Healthcare NLP, John Snow Labs)

### Takeaway
Commercial APIs score lower than open models on the i2b2 assertion benchmark, and their prices are not verified. Google and JSL pricing and accuracy were not searched.

### Cited Findings
- i2b2 weighted average: AWS Comprehend Medical 0.839 (present 0.882, absent 0.788); Azure AI Text Analytics 0.727 (absent 0.761). Source: [arXiv 2503.17425](https://arxiv.org/html/2503.17425) (Table 2).
- Third-party medication-extraction study on i2b2 2009 and n2c2 2018: accuracy 0.957 for concept mapping, negation and status combined (not negation alone). Source: [ResearchGate assessment of Amazon Comprehend Medical](https://www.researchgate.net/publication/339015552_Assessment_of_Amazon_Comprehend_Medical_Medication_Information_Extraction).
- AWS documents negation as a trait with a confidence score, not a categorical assertion; no official accuracy figure for negation. Source: [AWS RxNormTrait docs](https://docs.aws.amazon.com/comprehend-medical/latest/api/API_RxNormTrait.html).
- Azure: the health feature is a Standard-tier feature billed per 1,000 text records (one record per 1,000 characters). The Azure China page gives RMB figures only (about 127.2 per 1,000 records for the first 0.5M). US-dollar price **UNVERIFIED**; the official US page did not render the figures. Sources: [Azure AI Language pricing](https://azure.microsoft.com/en-au/pricing/details/cognitive-services/language-service/), [Azure China pricing](https://www.azure.cn/en-us/pricing/details/cognitive-services/).
- Azure and AWS scored only on entities their own NER found (partial matches 28-35%); this may inflate their scores in the JSL study. Source: [arXiv 2503.17425](https://arxiv.org/html/2503.17425).

### Inferences
- Commercial APIs are a cost-free baseline only if credits are available. Azure and AWS need a sign-in and would send de-identified excerpts to a cloud service; check the data rules in docs/COMPLETION_PLAN before running.
- English-only status: AWS Comprehend Medical and Azure Text Analytics for Health are English-first. **UNVERIFIED** for Google and JSL.

### Gaps
- Google Healthcare NLP API: not searched. John Snow Labs assertion pricing: not searched. Current US$ price for Azure Text Analytics for Health: not verified.

---

## Family 9: weak supervision (Snorkel), CRF and BiLSTM-CRF sequence labelling, dialogue state tracking

### Takeaway
Not searched. Listed for completeness.

### Gaps
- Snorkel: no accuracy or latency numbers gathered.
- CRF / BiLSTM-CRF: no current evidence gathered on symptom or assertion tasks.
- Dialogue state tracking: no evidence gathered.
- These are lower priority for a fair benchmark because each is either a weaker version of Family 2 or needs dialogue-specific labels we do not have.

---

## Published latency or throughput comparisons (rule vs BERT vs LLM)

### Takeaway
The JSL table (arXiv 2503.17425, Table A3) is the only comparison found with CPU and GPU seconds per 100 rows across rule, small-encoder and LLM methods. It is the best available reference.

### Cited Findings
- Seconds per 100 rows, CPU / GPU: NegEx 1 / 1; AssertionDL (11M) 3 / 2; ContextualAssertion 2 / 1; FewShotAssertion (109M) 5 / 2; BFSC (110M) 5 / 4; Combined pipeline 12 / 4; fine-tuned LLM (8B) N/A / 294. Source: [arXiv 2503.17425](https://arxiv.org/html/2503.17425).
- QuickUMLS vs MetaMap/cTAKES: 2.5-135 times faster (no ms values). Source: [QuickUMLS paper](https://ir.cs.georgetown.edu/downloads/quickumls.pdf).

### Gaps
- No published tokens/s for small LMs on clinical text with explicit hardware.

---

## Ranking for a fair benchmark (most to least important)

1. **Family 1 (concept extraction + NegEx/ConText)**: the cheap rule baseline the reviewer will ask about. Must run. Expected to be CPU-trivial.
2. **Family 2 (fine-tuned assertion classifiers, e.g. AssertionDL/BFSC)**: the strongest cheap supervised baseline on i2b2 status; CPU-cheap. Must run or justify omission.
3. **Family 8 (cloud APIs, AWS Comprehend Medical / Azure)**: practical commercial baseline with published i2b2 scores (0.839 / 0.727). Include if credits and data rules permit.
4. **Family 3 (zero-shot NLI)**: cheap zero-shot arm; no clinical evidence. Include as a low-cost arm.
5. **Family 4 (GLiNER-BioMed)**: zero-shot NER, but needs an assertion step; transcribed-speech warning. Include, and report the transcribed-speech caveat.
6. **Family 5 (SetFit / embeddings)**: few-shot arm; no verified numbers. Optional.
7. **Family 6 (sub-4B SLMs)**: speed-relevant; weak evidence. Include one model (e.g. Qwen2.5-3B or Llama-3.2-3B) if time allows.
8. **Family 7 (large LLMs)**: already in the plan via the Lindvall numbers; latency evidence exists only from JSL.
9. **Family 9 (Snorkel, CRF, DST)**: lowest priority.

## Overall gaps for the report writer
- No primary source gave latency for QuickUMLS, scispaCy, MetaMap Lite, cTAKES, CLAMP, GLiNER, SetFit or any small LM on conversational text.
- No clinical or conversational F1 for zero-shot NLI or SetFit.
- Google Healthcare NLP and JSL pricing were not searched.
- The arXiv 2507.20859 paper could not be read (binary PDF returned); its tables are unverified.
- The Lindvall paper has no baseline, so cheap-alternative comparisons must be run locally.
