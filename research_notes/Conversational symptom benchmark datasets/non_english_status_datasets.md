# Non-English medical dialogue datasets with symptom status labels (positive / negative / uncertain)

Compiled 2026-12-14. Scope: non-English datasets with symptom status labels, published results by method family, and English versions.

**Verification caveat.** Most paper numbers below come from WebFetch of arXiv HTML/ACL PDF pages. That tool summarises the page with a small model, so numbers were read from the summary and not checked against the raw PDF text. Items marked **[UNVERIFIED]** were seen only in search snippets or abstracts. Before any number goes into the paper, open the PDF and check it. About 17 tool calls were used, above the 15-call guideline.

---

## 1. Chinese: IMCS-21 (Bioinformatics 2022; arXiv 2204.08997)

- **Paper:** Chen W. et al., "A Benchmark for Automatic Medical Consultation System: Frameworks, Tasks and Datasets," Bioinformatics 39(1), btac817, 2023 (arXiv 2204.08997 v3, revised 25 Dec 2022). Links: https://arxiv.org/abs/2204.08997 ; https://academic.oup.com/bioinformatics/article/39/1/btac817/6947983 ; PMC https://pmc.ncbi.nlm.nih.gov/articles/PMC9848052
- **Repo:** https://github.com/lemuria-wchen/imcs21 . Test-set 2.0 lives at https://github.com/lemuria-wchen/imcs21-cblue
- **Licence:** Not stated in the GitHub README or the arXiv page. arXiv page licence is the arXiv non-exclusive licence (that covers the paper, not the data). **[Dataset licence: unknown]**
- **Access:** Repo has a `dataset` folder. README says the **test set is hosted on CBLEU / Tianchi** (so the test set is a platform submission, not a direct download). Dev and train access details: not confirmed. **[Access: partly unverified]**
- **Size (paper, Sec 4.3 / Table 1–2):** 4,116 annotated dialogues; 164,731 utterances (about 40 per dialogue). Real data from the Muzhi online health community. Covers 10 paediatric diseases.
- **Splits (paper, Sec 5):** train 2,472 / dev 833 / test 811 dialogues.
- **Label scheme:** symptom status POS / NEG / NS (Not Sure). 331 normalised symptom names (Table 3). Per-dialogue average: 4.0 POS, 1.6 NEG, 1.0 NS (Table 2).
- **Tasks:** NER, dialogue act classification (DAC), symptom label inference (SLI), medical report generation (MRG), diagnosis-oriented dialogue policy (DDP).
- **Multiple-choice fit:** SLI can be framed as one three-option question per symptom (POS / NEG / NS). Mention extraction needs a span step first. This framing is an **inference**, not a published setup.

### Published results on IMCS-21 symptom recognition (paper Table 6, label-based micro P/R/F1; SA = subset accuracy)

Source: arXiv 2204.08997 (v3) Table 6, read via WebFetch of https://arxiv.org/html/2204.08997v3. Models are BERT / MC-BERT (pretrained) with multi-label classifier (MLC) or multi-task (MTL) heads. **No rule-based, CRF or BiLSTM baseline found in this paper.**

| Subtask | Model | SA | HS | P | R | F1 |
|---|---|---|---|---|---|---|
| SLI-EXP | BERT-MLC | 73.24 | 84.58 | 86.33 | 93.14 | 89.60 |
| SLI-EXP | MC-BERT-MLC | 75.34 | 85.10 | 88.47 | 92.72 | 90.54 |
| SLI-IMP | BERT-MLC | 34.16 | 82.22 | 84.98 | 94.81 | 89.63 |
| SLI-IMP | MC-BERT-MLC | 35.14 | 82.78 | 85.41 | 95.26 | 90.07 |
| SLI-IMP | BERT-MTL | 37.24 | 84.49 | 96.05 | 87.04 | 91.62 |
| SLI-IMP | MC-BERT-MTL | 37.48 | 85.34 | 95.68 | 87.56 | 91.44 |

SLI-IMP label inference, per-label F1 (Table 7): BERT-MLC 62.31 macro; MC-BERT-MLC 60.08; BERT-MTL 64.57; MC-BERT-MTL 64.27 (POS / NEG / NS columns in the same table).

**Note:** The arXiv abstract says the paper's SA for implicit symptoms is "about 37%". This matches SA 37.24 (BERT-MTL).

**Reproduced numbers in the GitHub README (retrained, not the paper's numbers):** NER token F1 test: BERT 90.37, ERNIE 90.53, LEBERT 89.60. DAC macro F1 test: TextRCNN 72.89, BERT 76.28, ERNIE 76.14. SLI-EXP label F1 test: BERT-MLC 89.60. SLI-IMP inference accuracy test: BERT-MLC 71.99, BERT-MTL 71.08. DDP: HRL best symptom recall 0.295, accuracy 0.556. Do not mix these with the paper numbers.

**Latest SOTA on IMCS-21 SR (what I found):** No newer published result on IMCS-21 symptom recognition was found. The best-reported numbers are the paper's own (SLI-IMP F1 91.62 by BERT-MTL). **[Latest SOTA: not established]**

---

## 2. Chinese: IMCS-V2 (IMCS-V2-SR) via PromptCBLUE / CBLUE

- **IMCS-V2:** a real doctor–patient dialogue corpus (online consultation). Tasks: NER, DAC, SR, MRG. Source of the test set: CBLUE leaderboard (Tianchi). Source for the task list: search snippets of PromptCBLUE / CHIP2023 overview **[task list: UNVERIFIED against primary]**.
- **PromptCBLUE:** Zhu et al., arXiv 2310.14151 (CC BY 4.0 for the paper). https://arxiv.org/abs/2310.14151 ; HTML https://arxiv.org/html/2310.14151v1 . Data licence not stated.
- **Shared-task overview:** https://arxiv.org/pdf/2312.17522 (CHIP-2023). Numbers **not checked**.

### Published results (IMCS-V2-SR)

Read from arXiv 2310.14151 v1 HTML (WebFetch):

- **Metric:** instance-level strict micro-F1. An instance is the pair (symptom mention, status).
- **Few-shot, 5 demonstrations (Table 1):** ChatGPT **0.330**; GPT-4 **0.395**; ChatGLM **0.283**.
- **Fine-tuned:** Table 2 (Baichuan-13B, PEFT) and Table 7 (few-shot fine-tuning) report only a combined "symptom status understanding" cohort, which merges IMCS-V2-SR with CHIP-MDCFNPC. Reported: LoRA **0.736**; AdaLoRA **0.738**. **No IMCS-V2-SR-only fine-tuned number was extracted.** [A search snippet claimed 0.70–0.74 for P-tuning / adapter; UNVERIFIED.]
- **Label scheme for IMCS-V2-SR:** not defined in the paper text I read. CHIP-MDCFNPC uses positive / negative / other / not annotated. **[IMCS-V2-SR label set: UNVERIFIED]**
- **Split sizes for IMCS-V2-SR:** not extracted. Appendix Table 8 was cut off. The text says training sets were capped at 3,000–5,000 and dev/test at 600–800 per task. **[Sizes: UNVERIFIED]**
- **Families covered:** LLM few-shot and PEFT-tuned LLM only. No rule-based, CRF, BiLSTM or BERT number on IMCS-V2-SR was found.

---

## 3. Chinese: CMDD and the KNSE / MIE results

### CMDD (Chinese Medical Diagnosis Dataset), used by MIE and KNSE

- **Sources:** MIE (Zhang et al., ACL 2020): https://aclanthology.org/2020.acl-main.576.pdf . KNSE (Chen, Wei, Wei, Huang; Findings ACL 2023): https://arxiv.org/abs/2305.16833 ; HTML https://arxiv.org/html/2305.16833v1 ; ACL https://aclanthology.org/2023.findings-acl.652.pdf
- **Size (KNSE paper):** 2,067 dialogues; 87,005 windows (window size 5). Split 52,952 train / 16,935 dev / 17,118 test windows. Four paediatric diseases (secondary snippet). A table in another source gives 2,064 dialogues / 86,874 utterances. The two counts conflict. **[Count conflict noted]**
- **Real or simulated:** real (per KNSE description; not separately verified).
- **Label scheme:** Positive / Negative / Unknown, per symptom per window. Plus a per-symptom standardised name and BIO spans. KNSE paper text (via WebFetch) says 160 symptoms; a search snippet says 186. **[Symptom count conflict: unresolved]**
- **Metric:** micro P/R/F1, multi-label, at window level and at dialogue level. **No accuracy and no macro-F1 reported.**
- **Licence / access:** **[UNVERIFIED: not checked]**
- **English version:** none found.

### Published results on CMDD (KNSE paper Table 1; values in %)

Read from KNSE HTML v1 (WebFetch). Baselines are listed in that paper; MIE-multi is the MIE model.

| Model | Window P | Window R | Window F1 | Dialogue P | Dialogue R | Dialogue F1 |
|---|---|---|---|---|---|---|
| Plain-Classifier (Zhou 2016) | 79.80 | 75.90 | 76.84 | 67.81 | 67.81 | 65.58 |
| BERT-MTL (Devlin 2019) | 80.20 | 77.18 | 77.25 | 70.28 | 70.12 | 68.21 |
| MIE-multi (Zhang 2020) | 81.63 | 80.45 | 80.23 | 74.12 | 72.38 | 72.51 |
| MRC (Zhao 2021) | 80.05 | 78.45 | 79.24 | 73.56 | 74.92 | 74.24 |
| CANE (Hu 2022) | 82.54 | 81.36 | 81.33 | 75.78 | 75.79 | 75.20 |
| KNSE (proposed) | 84.17 | 82.86 | **83.57** | 77.32 | 76.59 | **76.83** |

Ablations (KNSE): encoder only F1 80.84 (window) / 74.52 (dialogue); hard prompt 83.14 / 76.39; without knowledge 82.93 / 75.89.

Cross-domain variants (KNSE Table 2, per-class F1): CMDD MRC POS 87.1 / NEG 73.8 / UNK 72.4; CMDD KNSE 89.6 / 76.5 / 74.2. CD-CMDD (cross-disease) MRC 81.8 / 64.3 / 63.2; KNSE 86.5 / 72.7 / 71.4. CS-CMDD (cross-symptom) MRC 74.2 / 58.7 / 56.6; KNSE 83.4 / 69.8 / 66.5.

**Family coverage:** Neural classifiers (BERT-MTL, MRC, CANE, MIE). Plain classifier is the only feature-style baseline. **No rule-based or CRF result found on CMDD.**

**MIE paper's own table:** the PDF returned only metadata, so MIE's original numbers are **[UNVERIFIED]**. The numbers above are as reported in KNSE's table.

---

## 4. Chinese: MedDG, KNSE-related and other Chinese sets (no status numbers found)

- **MedDG:** Liu et al., arXiv 2010.07497. Entity-centric medical dialogue; 17,864 dialogues, 385,951 utterances, 217,205 entities (search snippet **[UNVERIFIED against paper]**). Not a symptom-status benchmark as far as found. Licence and access: **[UNVERIFIED]**.
- **CBLUE** (Zhang et al., ACL 2022): the umbrella benchmark that hosts IMCS-V2 tasks. Numbers not extracted in this pass.
- **Chunyu / CHYU:** not searched in this pass. **[GAP]**
- **BRIDGE (arXiv 2504.19467):** not a dialogue or symptom-status benchmark. Clinical text in 9 languages across 87 tasks (EHR, trial protocols, forum posts, provider messages). Reports 52 LLMs in the first leaderboard release; the search snippet says the top overall score was 55.5 **[UNVERIFIED]**. Source: https://arxiv.org/abs/2504.19467 . It does **not** report IMCS-V2-SR numbers. **[No BRIDGE IMCS-V2-SR result exists in what I could find]**
- **KNSE vs. IMCS-21:** KNSE was not evaluated on IMCS-21 in the text I read. No cross-dataset number was found.

---

## 5. English translations and English-derived versions

- **MTMedDialog** (from arXiv 2505.19630, "DoctorAgent-RL" / "Real-World Doctor Agent with Proactive Consultation through Multi-Agent Reinforcement Learning"; https://arxiv.org/abs/2505.19630 ). Derived from **IMCS21, CHIP-MDCFNPC and MedDG**, translated to English (the search snippet says with DeepSeek-V3, test set refined by bilingual clinical experts). Sizes from search snippet: 8,086 train / 2,082 test **[UNVERIFIED]**. Authors say they will release Chinese and English test sets. **Release location and licence not found.** Status labels in this English set: **not stated**. This is the closest thing to an English IMCS-21 and is the best candidate for an English-side test, after checking its release.
- **No official English translation of IMCS-21, MedDG or CMDD** was found.
- **MediTOD** (EMNLP 2024, English, https://www.cse.iitd.ac.in/~mausam/papers/emnlp24a.pdf ): English medical history-taking dialogues. Status field positive / negative / unknown per symptom. Not translated from Chinese. **[UNVERIFIED numbers]**. Useful as a fully English status-labelled comparator.

---

## 6. Bangla / Bengali

### 6a. Bangla-HealthNER (Khan et al., Findings of EMNLP 2023; DOI 10.18653/v1/2023.findings-emnlp.383)

- **Paper:** "NERvous About My Health: Constructing a Bengali Medical Named Entity Recognition Dataset." https://aclanthology.org/2023.findings-emnlp.383/
- **Size:** 31,783 samples (abstract). Source: a popular online public health platform. Whether the text is patient-written is not stated.
- **Labels:** token-level NER. Search snippet lists 7 entity types (Symptom, Medicine, Dosage, Health Condition, Specialist, Age, Medical Procedure) on a Hugging Face version `EsferSami/BanglaHealthNER` **[UNVERIFIED: HF page not opened]**. **No symptom-status (present / absent / uncertain) label** is confirmed.
- **Published result (abstract):** BanglishBERT F1 **56.13 ± 0.75%** (highest). Other models: not extracted. Rule-based, CRF, BiLSTM: not reported in the abstract.
- **Licence / access:** the abstract says "publicly available"; no licence or link confirmed. **[UNVERIFIED]**
- **English version:** none.

### 6b. Bangla medical NER benchmark, arXiv 2609.29101 (2026 preprint)

- **Paper:** Abdullah R. and Maruf M.I., "Language Specificity vs. Domain Diversity: Benchmarking Transformers for Bangla Medical NER." arXiv 2609.29101 v1 (arXiv preprint, not peer reviewed). https://arxiv.org/abs/2609.29101
- **Abstract numbers:** test set **3,179 samples**; entity categories Medicine, Specialist, Symptom; Symptom is the most frequent training class. XLM-RoBERTa (fine-tuned) F1 **0.5959**, described as a new SOTA over a prior best of **0.5848**. BanglaBERT F1 **0.4937**. Medicine and Specialist F1 above 0.83. Symptom F1 **0.4367**. Fine-tuned transformers are 3.76 times better than the best prompting setup (GPT-4o mini). mBERT F1: not in abstract.
- **Symptom status label:** none stated in the abstract. **[UNVERIFIED]**
- **Patient-written or not, licence and access:** not in the abstract. **[UNVERIFIED]**
- **Families:** transformers and GPT-4o mini prompting. No rule-based, CRF or BiLSTM number in the abstract. **[UNVERIFIED]**

### 6c. DocTalkBN (arXiv 2608.27110; "A Novel Dataset of Expert Telemedicine Conversations in Bengali")

- **Abstract:** 557.63 hours paired audio and text; 1,515 multi-turn patient calls; 10,274 host–doctor question–answer exchanges; 1.7M tokens; 26 specialties. Real: from nationally broadcast telemedicine programmes with board-certified physicians. Dataset and code: an anonymised 4open.science link (listed in abstract). Licence: CC BY 4.0 for the article only; **dataset licence not stated**.
- **Tasks:** medical triage classification; advice safety evaluation; medical NER. Search snippet: SYM class has 23,385 labels **[UNVERIFIED]**.
- **Symptom status (present / absent / uncertain): not mentioned.** Labels are entity tags, not assertion labels.
- **Baselines:** LLMs and encoder baselines, no numbers in abstract.
- **Fit:** speaker is mostly the **doctor**, so it is a poor match for patient-side status.

### 6d. Bengali symptom ASR (arXiv 2406.12931)

ASR for biomedical Bengali (one symptom per audio file, spoken by one participant). Not a status dataset. Listed for completeness only. **[UNVERIFIED]**

---

## 7. Other languages (German, Spanish, Japanese, Korean, Hindi)

- **German:** no symptom-status *dialogue* dataset found. A 2025 study annotated **150 German ED anamnesis narratives** for symptoms, anatomical terms and negations (BERT-based NER and two zero-shot models). These are clinical notes, not dialogue. Numbers **[UNVERIFIED]**. Also a pharmacovigilance corpus in German, French and Japanese (arXiv 2403.18336): social media and Q&A, not dialogue, and not status labels **[UNVERIFIED]**.
- **Spanish:** **NUBES** (AIM 2023 assertion paper; also Negation/uncertainty corpus). **29,682 sentences, 518,068 tokens**, from anonymised records of a Spanish private hospital. Labels: absent, possible, present. Clinical records, not dialogue. Numbers and licence **[UNVERIFIED]**. Closest status-labelled non-English dataset, but not a conversation.
- **Japanese, Korean:** nothing found with symptom status in dialogue. **[GAP]**
- **Hindi:** nothing found. **[GAP]**
- **Multilingual status benchmark:** none found. The English assertion work (i2b2 2010 has present / absent / conditional / hypothetical / possible / not-patient labels; arXiv 2503.17425) is an English reference point, not a multilingual one.

---

## 8. Answers to the key questions

1. **Latest SOTA on IMCS-21 SR, and which families have numbers on the same test set?** The paper's own table (Section 1) is the only published numeric source found. Best SLI-IMP F1 **91.62** (BERT-MTL). Family coverage: BERT and MC-BERT only. No rule-based, CRF, BiLSTM or LLM number on the same IMCS-21 test set was found. **[Latest SOTA: not established]**
2. **Which families have numbers on IMCS-V2-SR?** LLM few-shot (ChatGPT 0.330, GPT-4 0.395, ChatGLM 0.283) and PEFT-tuned LLM on a merged cohort (LoRA 0.736, AdaLoRA 0.738). No BERT, CRF, BiLSTM or rule-based IMCS-V2-SR number found.
3. **CMDD / KNSE / MIE:** the best published CMDD number is KNSE window F1 **83.57** and dialogue F1 **76.83**. Families: neural only (BERT-MTL, MRC, CANE, MIE-multi). No rule-based or CRF number.
4. **English translation of IMCS-21 / MedDG / CMDD:** no official one. MTMedDialog (arXiv 2505.19630) is an English version derived from IMCS21, CHIP-MDCFNPC and MedDG; release unconfirmed.
5. **Non-English symptom-status dialogue benchmark other than Chinese:** none found for German, Spanish, Japanese, Korean, Hindi or Bangla. The Bangla NER sets have no status labels.
6. **Multilingual symptom-status dialogue benchmark:** none found.
7. **Does the task fit multiple-choice answering?** Yes, in principle. IMCS-21 SLI and CMDD are per-symptom three-way status (POS / NEG / NS or POS / NEG / UNK). Each symptom can be one question with three options and one probability per option. This is an inference, not a published setup. Extraction (mention spans) does not fit MC without a separate step.

---

## 9. Access and licence summary

| Dataset | Real/sim | Size | Access | Licence | Status labels | English version |
|---|---|---|---|---|---|---|
| IMCS-21 | real | 4,116 dlg | repo dataset folder; test on Tianchi/CBLUE | not stated | POS/NEG/NS | none official; MTMedDialog derived |
| IMCS-V2 (SR) | real | not verified | CBLUE / Tianchi | not verified | not verified | none found |
| CMDD | real (per KNSE) | 2,067 dlg / 87,005 windows | not verified | not verified | POS/NEG/UNK | none found |
| MedDG | real | 17,864 dlg (snippet) | GitHub (not checked) | not verified | not status-labelled | MTMedDialog derived |
| MTMedDialog | derived | 8,086 train / 2,082 test (snippet) | not released (promised) | not found | not stated | is the English version |
| Bangla-HealthNER | real (online platform) | 31,783 samples | "public" (HF page not opened) | not stated | token NER, no status | none |
| Bangla NER 2609.29101 | not stated | test 3,179 | not stated | not stated | no status stated | none |
| DocTalkBN | real (telemedicine) | 1,515 calls / 10,274 QA | 4open.science | dataset licence not stated | no status | none stated |
| NUBES (Spanish) | real (clinical notes) | 29,682 sentences | not verified | not verified | absent / possible / present | none |
| MediTOD | English | not verified | not verified | not verified | positive / negative / unknown | English original |

---

## 10. Gaps and next steps

- Open the raw PDFs (arXiv 2204.08997 v3 Tables 6–7; arXiv 2310.14151 Table 1, 2, 7 and Appendix Table 8; arXiv 2305.16833 Table 1–2) and check every number above.
- Find the IMCS-V2-SR-only fine-tuned numbers and split sizes (PromptCBLUE appendix Table 8; CHIP-2023 overview arXiv 2312.17522).
- Check whether MTMedDialog (arXiv 2505.19630) has released English data and a licence. Check whether its test set includes status labels.
- Confirm the IMCS-21 dataset licence and the train/dev data access route on the GitHub `dataset` folder, and the CBLUE / Tianchi test-set rules.
- Verify the MIE paper's own CMDD table (the fetched PDF returned only metadata).
- Open the Hugging Face dataset page `EsferSami/BanglaHealthNER` and check the licence and label set.
- Search for Japanese, Korean and Hindi medical dialogue corpora with explicit assertion / negation annotation (not done).
- Resolve CMDD's symptom count (160 vs 186) and dialogue count (2,067 vs 2,064).
