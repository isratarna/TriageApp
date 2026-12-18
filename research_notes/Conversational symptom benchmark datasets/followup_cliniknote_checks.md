# Follow-up checks: CliniKnote, arXiv 2509.11803, MTMedDialog

Status as of 2026-12-14. About 13 tool calls. Sources opened via WebFetch unless marked "search snippet". UNVERIFIED = could not open or confirm.

## Corrections to earlier notes (english_conversational_datasets.md)

- 2509.11803 is NOT a Fareez/Lindvall symptom-status benchmark (see Q2). The earlier "uses Fareez transcripts, BERT and T5" claim came from a search snippet and is wrong on the abstract page.
- CliniKnote keyword models are BERT-family token classifiers (BioBERT, SciBERT, PubMedBERT, BlueBERT, BERT) plus Llama2-7b variants. The earlier "linear-layer predictor, not BERT" note is not supported by the fetched paper.

## Key question 1: CliniKnote (arXiv 2408.14568)

### Takeaway
Dataset size and split are verified (1,200 simulated conversations; 1,000 train / 200 test). Keyword F1 is published for BERT-family and Llama2 models, but the scoring unit is undefined, and the release status and licence are not confirmed. It is span tagging, not per-symptom multiple choice.

### Cited Findings
- Paper: "1,200 complex doctor-patient conversations paired with their clinical notes"; simulated (role-played by medical students, residents, doctors); ASR transcripts manually corrected, estimated WER about 1%; "No protected health information were used" — [arXiv HTML v2](https://arxiv.org/html/2408.14568v2); [arXiv HTML v1](https://arxiv.org/html/2408.14568v1)
- Split: "1000 dialogues in training set and 200 dialogues in test set" — [arXiv HTML v2](https://arxiv.org/html/2408.14568v2)
- Keyword label scheme: eight entity types (PRESENT/ABSENT/FAMILY/PAST/UNKNOWN x SYMPTOM/DISEASE), merged to four types (PRESENT, ABSENT, FAMILY, UNKNOWN) with B-/I- BIO tags and O, nine labels; 12,286 short segments of about six turns, no split given for these — [arXiv HTML v1](https://arxiv.org/html/2408.14568v1)
- Keyword results (same values in v1 Table 4 and v2 Table 3; text says models are "BioBart, SciBert, PubMed, BlueBert and Bert" but the table lists biobert, scibert, pubmedbert, bluebert, bert):

  | Model | Acc | F1 | Pre | Recall | Eval_Loss |
  |---|---|---|---|---|---|
  | biobert | 0.933 | 0.735 | 0.755 | 0.715 | 0.197 |
  | scibert | 0.921 | 0.669 | 0.723 | 0.622 | 0.221 |
  | pubmedbert | 0.919 | 0.685 | 0.689 | 0.681 | 0.230 |
  | bluebert | 0.903 | 0.554 | 0.679 | 0.467 | 0.285 |
  | bert | 0.915 | 0.653 | 0.677 | 0.630 | 0.242 |
  | Llama2-7b-in-context | - | 0.692 | 0.391 | 0.500 | - |
  | Llama2-7b-QA | - | 0.642 | 0.731 | 0.657 | 0.307 |
  | Llama2-7b-label-supervised | 0.971 | 0.752 | 0.726 | 0.780 | 0.107 |

  Source: [arXiv HTML v2](https://arxiv.org/html/2408.14568v2) (Table 3); same values in [arXiv HTML v1](https://arxiv.org/html/2408.14568v1) (Table 4).
- Metric definition: paper says only "we only record and compare the accuracy, precision, recall and F1 score." No token- vs entity-level definition, no seqeval or matching rule — [arXiv HTML v2](https://arxiv.org/html/2408.14568v2)
- Data link: the abstract's GitHub link is https://github.com/catalwaysright/K-SOAP-GOODLABS. Its file list shows `README.md`, `dialogue.zip`, `ner.jsonl`, `note.zip`. The page captions an image "Full K-SOAP demo" — [GitHub repo](https://github.com/catalwaysright/K-SOAP-GOODLABS). No licence and no access instructions visible on the page. Whether these files are the full CliniKnote dataset is UNVERIFIED (README body not captured).
- No Hugging Face dataset card for CliniKnote was found. The search returned only the [HF paper page](https://huggingface.co/papers/2408.14568) — search snippet.
- The paper itself gives no data-availability or access statement — [arXiv HTML v2](https://arxiv.org/html/2408.14568v2)

### Inferences
- The keyword task is BIO span tagging over dialogue segments with PRESENT/ABSENT/FAMILY/UNKNOWN types. It can be turned into per-symptom present/absent, but that conversion is our own work and changes the metric.
- Span-level F1 and our per-symptom accuracy are not comparable without re-scoring.
- Baselines are token classifiers, not rule-based or CRF. No rule-based or CRF result is reported.

### Gaps
- Dataset licence: UNVERIFIED.
- Whether the K-SOAP repo files are the complete, downloadable CliniKnote dataset: UNVERIFIED.
- Scoring unit for keyword F1: not defined in the paper.
- Keyword counts quoted in the earlier note (24,687 ABSENT SYMPTOM, 12,034 PRESENT SYMPTOM) were not re-checked in this session.

## Key question 2: arXiv 2509.11803

### Takeaway
It is a different benchmark: a synthetic "Noisy Diagnostic Benchmark" for LLM diagnosis, not symptom-status extraction. It does not mention Fareez et al. or Lindvall on the abstract page, and its repo reports disease-classification accuracy only. It does not help with the symptom present/absent task.

### Cited Findings
- Title: "From Fuzzy Speech to Medical Insight: Benchmarking LLMs on Noisy Patient Narratives," Mama, Sheri, Aperstein, Apartsin; submitted 15 Sep 2025; CC BY 4.0 (paper) — [arXiv abs](https://arxiv.org/abs/2509.11803)
- Abstract page: "structured dataset of noisy, synthetic patient descriptions"; fine-tunes BERT-based models and T5 models; no scores, metric names or splits on the abstract page — [arXiv abs](https://arxiv.org/abs/2509.11803)
- Repo https://github.com/lielsheri/PatientSignal: README says source is a Kaggle symptom-based disease-labelling dataset, 1,200 clean descriptions over 24 categories, with clean, medium and heavy noise versions; 80/20 train/test split; no licence stated — [GitHub repo](https://github.com/lielsheri/PatientSignal). Fetch summary, not the raw README.
- Repo accuracy (%), clean / medium noise / heavy noise: Naive Bayes (TF-IDF) 93.8 / 79.2 / 77.5; BERT 98.3 / 86.7 / 79.2; ClinicalBERT 97.9 / 83.8 / 86.2; FLAN-T5 97.1 / 92.5 / 87.1 — [GitHub repo](https://github.com/lielsheri/PatientSignal). Task is disease classification, not symptom status.
- Mismatch: the arXiv abstract describes a synthetic NDB; the repo describes a Kaggle-based disease-classification set. Not reconciled. The PDF was not opened.

### Inferences
- Not usable as a symptom present/absent benchmark. Its BERT numbers are accuracy on disease labels.

### Gaps
- Full PDF not opened, so the NDB-vs-repo mismatch and any table of results are UNVERIFIED.
- No Fareez or Lindvall numbers found for BERT, rule-based or LLM methods.

## Key question 3: MTMedDialog (arXiv 2505.19630)

### Takeaway
Released on GitHub with parquet files. It is derived from Chinese IMCS21, CHIP-MDCFNPC and MedDG, translated to English by DeepSeek-V3. It has no symptom present/absent labels (patients are driven by hidden profiles), and the published numbers are dialogue-agent scores, not extraction metrics.

### Cited Findings
- Derivation: from IMCS21, CHIP-MDCFNPC and MedDG; dialogues with fewer than three turns removed; noisy segments removed with DeepSeek-V3; original partitions kept; translated to English with DeepSeek-V3; test set manually checked by bilingual clinical experts; the page does not say whether train was reviewed — [arXiv HTML](https://arxiv.org/html/2505.19630)
- Size: 8,086 training samples; 2,082 test samples; eight disease categories — [arXiv HTML](https://arxiv.org/html/2505.19630)
- Release: "The codes and datasets are available" at https://github.com/JarvisUSTC/DoctorAgent-RL; repo lists `data/MTMedDialog_sft_train.parquet` and `data/MTMedDialog_RL.parquet`; links to DATASET.md (not opened). Authors state they will release Chinese and English test sets; the repo page does not confirm the English test set is there — [arXiv HTML](https://arxiv.org/html/2505.19630); [GitHub repo](https://github.com/JarvisUSTC/DoctorAgent-RL)
- Licence: no dataset licence stated. Repo has a LICENSE file, type not captured — [GitHub repo](https://github.com/JarvisUSTC/DoctorAgent-RL)
- Labels: no symptom present/absent or keyword status labels mentioned; "hidden patient profiles" are used by the patient agent — [arXiv HTML](https://arxiv.org/html/2505.19630)
- Numbers: DoctorAgent-RL comprehensive average score 53.9% (Figure 3a, text); ablations w/o Dynamic_Turn about 1.2% drop, w/o SFT 5.5%, w/o RL 6.5%; real-patient study (20 patients) 70% exact diagnostic match; HealthBench 22.3% (Figure 4b). Per-method tables are figures only — [arXiv HTML](https://arxiv.org/html/2505.19630)

### Inferences
- Not a fit for symptom status. No supervised, rule-based or LLM extraction baselines on status.

### Gaps
- Per-disease and human-evaluation values: in figures only, UNVERIFIED.
- English test set presence in repo: UNVERIFIED.

## Overall verdict for the benchmark choice

- CliniKnote: the only one of the three with published status-keyword numbers from BERT-family models and Llama2 (including label-supervised Llama2 at F1 0.752). Its scoring unit is unclear, its licence is unverified, and the GitHub release may be a demo. Not confirmed as better than Lindvall; it could serve as a second, span-level benchmark.
- arXiv 2509.11803: no symptom-status result. Exclude.
- MTMedDialog: downloadable but no status labels or extraction numbers. Exclude for this task.
- Lindvall remains the only verified excerpt-level, per-symptom set. Its published numbers are still LLM-only (from earlier notes; not re-checked here).
