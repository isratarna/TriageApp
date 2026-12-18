# English conversational symptom datasets: candidates vs Lindvall benchmark

Status as of 2026-12-14. About 15 tool calls. Verified = opened or seen in a search result from the source named. Items marked UNVERIFIED were seen only in search snippets or secondary summaries and need opening before use.

## Bottom line

- No candidate verified to beat Lindvall. Lindvall's only published numbers are LLM results. No rule-based, CRF or BERT result on Lindvall was found.
- No follow-up paper reporting rule-based, CRF or BERT results on the Lindvall benchmark or on Fareez et al. transcripts was found.
- No English doctor/nurse-patient dialogue dataset with present/absent (negation) labels and published BERT or CRF baselines was found. Negation/assertion work found is on clinical notes, not dialogue.
- Most promising alternative for ABSENT status: CliniKnote (arXiv 2408.14568). Its access and its entity-extraction numbers are not yet verified.

## Key question 1: candidates

### Ranked list

1. **Lindvall benchmark (baseline, for comparison)**
   - Paper: Davis J. et al. (senior author Lindvall C.), "Development of a benchmarking dataset for symptom detection using large language models," JAMIA Open 2026, vol 9 issue 4, ooag134. [OUP](https://academic.oup.com/jamiaopen/article/9/4/ooag134/8732327); [PubMed](https://pubmed.ncbi.nlm.nih.gov/42436814); [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13354605/)
   - Link: [github.com/lindvalllab/symptom-extraction-demo](https://github.com/lindvalllab/symptom-extraction-demo)
   - Licence/access: repo is public; LICENSE is GPL-2.0 (code licence; a separate data licence was not stated in the page I read). Data in a `data/` folder as CSV with `text`, `label`, `source` columns. Immediate download, no request. Verified via [repo page](https://github.com/lindvalllab/symptom-extraction-demo).
   - Size: 3,085 excerpts from 264 transcripts; 16 symptoms; 2,087 excerpts with at least one symptom; excerpts under 200 tokens (verified via [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13354605/) search snippet and [healthmanagement.org](https://healthmanagement.org/c/it/news/benchmarking-dataset-tests-llm-symptom-detection) summary).
   - Language: English. Conversation type: simulated (OSCE-style) doctor-patient.
   - Label scheme: symptom presence per excerpt (16 symptoms + other). No explicit ABSENT status recorded in the page I read (UNVERIFIED for the CSV).
   - Official train/test split: none mentioned.
   - Published numbers: LLM only. Nine LLMs from four vendors; GPT-4.1 best overall (verified via OUP/PMC snippet). Exact F1 values not retrieved (UNVERIFIED).
   - Same split for methods: n/a, only LLMs.
   - Multiple-choice fit: yes (presence per symptom is a multiple-choice or yes/no question).

2. **CliniKnote (arXiv 2408.14568)**
   - Paper: Li Y. et al., "Improving Clinical Note Generation from Complex Doctor-Patient Conversation," arXiv 2408.14568 (v2 June 2025). [arXiv HTML](https://arxiv.org/html/2408.14568v1)
   - Size: 1,200 doctor-patient conversations with expert clinical notes and keywords (per search snippets; one third-party site says over 10,000, judged unreliable).
   - Language: English. Conversation type: role-played (per a third-party benchmark description; UNVERIFIED against the paper).
   - Label scheme: clinical NER and relation extraction over symptoms and diseases with PRESENT / ABSENT / FAMILY / UNKNOWN prefixes (verified in snippet). Snippet counts: 24,687 ABSENT SYMPTOM entities, 12,034 PRESENT SYMPTOM entities (UNVERIFIED, from snippet).
   - Published numbers: the paper says it reports precision, recall and F1 for keyword extraction, but the numbers were not retrieved. The 0.8703 BERTScore figure is note generation, not entity extraction; do not compare. Model used for tagging: a linear-layer predictor per snippet, not CRF or BERT (UNVERIFIED).
   - Access: not verified. Check the arXiv page for a data link. Public status UNVERIFIED.
   - Split: not verified.
   - Multiple-choice fit: plausible (keyword present/absent), but the keyword set is per conversation, not per excerpt.

3. **Liu et al. 2019 nurse-patient symptom monitoring dialogue dataset**
   - Paper: Liu Z., Chen N. F. et al., "Fast Prototyping a Dialogue Comprehension System for Nurse-Patient Conversations on Symptom Monitoring," NAACL-HLT 2019 industry track, pp. 24-31. [ACL Anthology](https://aclanthology.org/N19-2004/); [arXiv 1903.03530](https://arxiv.org/pdf/1903.03530)
   - Conversation type: simulated human-human dialogue for training; real-world nurse-to-patient calls for testing (verified in snippets).
   - Size of real-world part: 353 conversations, 40 speakers (11 nurses, 16 patients; remaining count cut off in snippet, UNVERIFIED).
   - Published numbers: model is a bidirectional attention pointer network; over 80% F1 on the real-world held-out test set (snippet). Exact value 80.18% appears in a second-hand summary only (UNVERIFIED against the paper).
   - Label scheme: slot/symptom status not confirmed from snippets (UNVERIFIED). No supervised baseline comparison beyond the single model was seen.
   - Access: no public data release confirmed in search results. UNVERIFIED.
   - Multiple-choice fit: plausible (slot values), depends on label scheme.

4. **Doctor XAvIer (BioNLP 2022) and Verilogue data**
   - Paper: Ngai H. & Rudzicz F., "Doctor XAvIer: Explainable Diagnosis on Physician-Patient Dialogues and XAI Evaluation," BioNLP 2022, pp. 337-344. [ACL Anthology](https://aclanthology.org/2022.bionlp-1.33/); [arXiv 2204.10178](https://arxiv.org/abs/2204.10178)
   - Code: [github.com/hillary-ngai/doctor_XAvIer](https://github.com/hillary-ngai/doctor_XAvIer) (public per search).
   - Data: Verilogue, 800 physician-patient dialogues, audio plus human transcripts with speaker labels (per paper text as quoted in snippets; a 6,692-conversation figure in a ResearchGate snippet conflicts and was judged unsupported). Verilogue's access terms: UNVERIFIED. Jeblee et al. 2019 ([ACL D19-6209](https://aclanthology.org/D19-6209/)) uses the same Verilogue corpus.
   - Published numbers (own system, not a baseline comparison verified): 0.97 F1 on NER and symptom pertinence classification; 0.91 F1 on diagnosis classification (verified in abstract). Baseline values: not retrieved.
   - Label scheme: symptom pertinence (relevant/not). Negation/absent status: UNVERIFIED.
   - Multiple-choice fit: symptom pertinence fits; diagnosis classification is a poor fit for symptom status.

5. **ACI-Bench (Sci Data 2023)** (weak fit for symptom status)
   - Paper: Yim W. et al., "ACI-BENCH: a Novel Ambient Clinical Intelligence Dataset for Benchmarking Automatic Visit Note Generation," [arXiv 2306.02022](https://arxiv.org/abs/2306.02022); Sci Data 2023.
   - Licence: CC BY 4.0, per [GitHub](https://github.com/wyim/aci-bench) and [Hugging Face](https://huggingface.co/datasets/mkieffer/ACI-Bench) (verified in search snippets). Hosted on Figshare, DOI 10.6084/m9.figshare.22494601 (per snippet). Immediate download.
   - Content: role-played doctor-patient conversations with notes; three subsets (aci, virtassist, virtscribe).
   - Size: one review says 207 encounters (UNVERIFIED).
   - Published numbers: note-generation metrics (ROUGE, BERTScore) from MEDIQA-style systems. No symptom-status extraction numbers found. Not a fit for symptom present/absent without derivation.

### Other checked items (no usable result)

- **NoteChat** (arXiv 2310.15959; ACL Findings 2024): synthetic doctor-patient dialogues from notes. Not checked for labels or extraction numbers. Synthetic, so low priority.
- **MTS-Dialog**: no header-extraction or BERT baseline found in search. Snippet mentions about 1,700 conversations (UNVERIFIED). Not verified as having symptom labels.
- **PriMock57** (ACL 2022 short paper 2022.acl-short.65; [GitHub babylonhealth/primock57](https://github.com/babylonhealth/primock57)): 57 simulated primary-care consultations, audio, utterance-level transcripts and notes, CC-licensed per my recollection (UNVERIFIED). No symptom-extraction numbers found. Derived set Primock-med in MedMosaic (arXiv 2605.00969) is ASR-oriented.
- **EMSDialog** (arXiv 2604.07549; ACL Findings 2026; [project page](https://uva-dsa.github.io/EMSDialog)): 4,414 synthetic multi-speaker EMS conversations from ePCRs, labels are 43 diagnoses, speaker roles and turn topics. No symptom present/absent labels. Public. Not a fit for symptom status; could serve as a triage-dialogue distractor.
- **Fareez et al. 2022 source corpus** (Sci Data 2022; [DOI 10.1038/s41597-022-01423-1](https://www.nature.com/articles/s41597-022-01423-1); figshare [10.6084/m9.figshare.c.5545842.v1](https://doi.org/10.6084/m9.figshare.c.5545842.v1)): 272 simulated OSCE interviews, 214 respiratory (Nature page, verified in snippet). CC BY 4.0 (verified in snippet). Immediate download. Raw transcripts can be used to build own labels, but this is new annotation work.
- **Jeblee et al. 2019** (Louhi, [D19-6209](https://aclanthology.org/D19-6209/)): physician-patient, Verilogue. Access UNVERIFIED.
- **CliniKnote, NoteChat, MedDialog-EN, HealthCareMagic/iCliniq, Kaggle medical speech/intent, MedPI, VA/ED triage dialogue sets**: MedDialog-EN, HealthCareMagic/iCliniq, Kaggle, MedPI and VA/ED triage were NOT checked (no search run). Treat as open.
- **Excluded per brief**: MediTOD (UMLS licence), i2b2 2010 (notes, DUA), MedFilter (private).

## Key question 2: follow-up papers on Lindvall or Fareez transcripts

### Takeaway
- None found that report rule-based, CRF or BERT results on the Lindvall benchmark or on Fareez transcripts.

### Cited Findings
- A 2025 benchmark uses Fareez et al. transcripts to fine-tune and evaluate BERT-based and T5 models and LLMs; average conversation about 95 turns — [arXiv 2509.11803](https://arxiv.org/pdf/2509.11803) (seen in search snippet, not opened; numbers UNVERIFIED).
- No rule-based symptom detector evaluated on Fareez transcripts found in search.

### Inferences
- Fareez transcripts are the source for both Lindvall and at least one 2025 benchmark. Building a rule/CRF/BERT baseline on the Lindvall split would be new work for us, not a reproduction.

### Gaps
- arXiv 2509.11803 not opened; its numbers and split are unknown.
- Lindvall GitHub has no baseline numbers in its README (per page read).

## Key question 3: English dialogue with present/absent labels and BERT or CRF baselines

### Takeaway
- None found. Assertion/negation models with BERT exist for clinical notes, not conversations.

### Cited Findings
- CliniKnote labels PRESENT/ABSENT in dialogue, but baseline models in snippet are not BERT or CRF — [arXiv 2408.14568](https://arxiv.org/html/2408.14568v1) (UNVERIFIED model details).
- Clinical assertion detection (present/absent/possible) on MIMIC-III notes — [ACL NLPMC 2021](https://aclanthology.org/2021.nlpmc-1.5.pdf); comprehensive assertion models — [arXiv 2503.17425](https://arxiv.org/pdf/2503.17425). Notes, not dialogue.
- LLM-labelled present/absent/unknown dialogue entities (synthetic, unverified human agreement) — [arXiv 2305.05982](https://arxiv.org/html/2305.05982).

### Inferences
- A dialogue-level ABSENT label with published BERT/CRF baselines is a gap in the literature found here. Options: CliniKnote (if its data is open), or a notes-trained assertion model applied to Fareez/Lindvall excerpts (new work, no published dialogue numbers).

### Gaps
- Did not run searches for "assertion status dialogue BERT" or "negation conversational clinical" variants. Recommend one more search before concluding.

## Recommendations (for the decision)

1. Keep Lindvall as the primary benchmark. It is the only verified public, immediately downloadable excerpt-level symptom set with 16 symptoms and a 2026 published baseline, but its only published numbers are LLM results.
2. Before committing, open: CliniKnote paper (access + keyword F1 values), Lindvall LLM F1 table, and arXiv 2509.11803 (split + BERT numbers).
3. Our own rule/CRF/BERT baselines on Lindvall, with a fixed dev/test split, would be needed to meet the "same split, two or three method families" requirement. No public published set of those exists in what was found.
