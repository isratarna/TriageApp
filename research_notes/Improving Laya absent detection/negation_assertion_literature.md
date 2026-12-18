# Negation / assertion classification for the "absent" state (Laya Bangla call triage)

Scope: methods that help an encoder detect NEGATED / ABSENT findings, with emphasis on doctor-patient dialogue and Bangla. Sources are marked by how they were checked:
- **[opened]** the page or PDF abstract/metadata was fetched and read.
- **[snippet]** only a search-result snippet was seen; numbers and details are not verified against the full paper.
- Where a full paper's results table was not reachable, no number is given.

Summary of what the evidence says for this project is at the end.

---

## 1. Clinical assertion classification (present / absent / possible)

### Takeaway
The classic rule-based line (NegEx, ConText) is cue-plus-window and is weakest exactly where dialogue is messy (elliptical answers, distant cues). The neural line fine-tunes clinical BERTs with the target concept marked inside the input. Reported absent-class F1 numbers are not reliably available from the sources I could open, so no absent-F1 benchmark is cited here.

### Cited Findings
- NegEx is a regex trigger/pseudo-trigger/termination algorithm for negated findings in discharge summaries; ConText extends it to negation, experiencer and temporality — [ConText, Chapman/Harkema et al. 2007 search summary](https://aclanthology.org/W07-1011.pdf) [snippet]; the fuller journal version reports 97% negation precision and recall on ED reports, with weaker results for historical and experiencer categories — [Harkema et al., J Biomed Inform 2009](https://www.sciencedirect.com/science/article/pii/S1532046409000744) [snippet]
- pyConTextNLP is a Python port that generalises ConText to user-defined modifiers — [chapmanbe/pyConTextNLP](https://github.com/chapmanbe/pyConTextNLP) [snippet]
- Van Aken et al. (NLPMC 2021) fine-tune medical language models on 2010 i2b2 assertion data with present/absent/possible labels, test transfer to two other datasets, and add 5,000 MIMIC-III assertion annotations. The abstract says the models beat baselines in all three classes, but the page I opened gave no per-class F1 numbers — [Assertion Detection in Clinical Notes, ACL Anthology](https://aclanthology.org/2021.nlpmc-1.5/) [opened, abstract only]
- The released checkpoint `bvanaken/clinical-assertion-negation-bert` marks the concept with `[entity]` tokens in the sentence (e.g. "denies any [entity] shortness of breath [entity]"), uses ClinicalBERT (Bio+Discharge Summary) as base, and has labels PRESENT/ABSENT/POSSIBLE. The model card reports no metrics — [Hugging Face model card](https://huggingface.co/bvanaken/clinical-assertion-negation-bert) [opened]
- Assertion labels in i2b2 2010 are attached only to "problem" concepts; the three frequent labels are present, absent, possible — [HF model card page](https://huggingface.co/bvanaken/clinical-assertion-negation-bert) [opened]; Trajanovska (2020 thesis) reports that Clinical BERT is weaker on the minority "possible" class, so class imbalance is a known problem [snippet](https://prof.bht-berlin.de/fileadmin/prof/aloeser/master_thesis_ivana_trajanovska_2020.pdf)
- Entity-marker input is the design that the released checkpoint uses; I did not open a head-to-head comparison of entity markers vs. plain-sentence input for assertion.

### Inferences
- The entity-marker idea maps onto this project directly: mark the symptom mention (or the question-answer span) in the input rather than relying on the encoder to find it.
- Rule-based cue lists (NegEx-style) can be used as a feature or as a data-generation check, but they will not handle a doctor question followed by a bare "না" answer.

### Gaps
- No verified absent-class F1 from i2b2 2010 or from van Aken 2021 (full paper not reached).
- No verified comparison of input designs (entity markers, question-style input, cue tags) for assertion. Only the released design is known.

---

## 2. Negation cue and scope resolution (neural)

### Takeaway
A BERT token classifier can learn cue and scope from BioScope/SFU; NegBERT is the standard reference. Cue detection is its weaker part. Adding a cue-focused pretraining step improves it further.

### Cited Findings
- NegBERT (Khandelwal & Sawant) uses BERT token classification for cue detection and then scope per cue; it reports weaker cue detection than the state of the art but beats baselines on that task, and token-level F1 92.36 on scope in BioScope abstracts — [NegBERT arXiv 1911.04211](https://arxiv.org/html/1911.04211v4) [snippet]
- A 2020 follow-up applies BERT, XLNet, RoBERTa to negation and speculation scope on BioScope and SFU Review; XLNet is best on the negation task — [arXiv 2001.02885](https://arxiv.org/html/2001.02885) [snippet]
- Negation-focused pretraining with targeted augmentation and negation masking (RoBERTa encoder) improves negation detection over NegBERT on common benchmarks; the snippet credits most of the gain to cue masking — [arXiv 2205.04012](https://arxiv.org/abs/2205.04012) [snippet]
- A TREC 2021 clinical trials paper found NegBERT trained on BioScope radiology-style text performs sub-optimally on clinical trial text and needed NegEx-labelled data — [arXiv 2202.07858](https://arxiv.org/pdf/2202.07858) [snippet]

### Inferences
- Domain mismatch of cue vocabulary is the first failure mode to expect when moving from scope corpora to a new domain.
- Cue masking as an auxiliary or pretraining objective is the cheapest published idea here that needs no clinical labels. Its effect on an absent class has not been measured by these papers.

### Gaps
- Exact cue-detection and scope numbers from the 2205.04012 table were not reached.

---

## 3. Known weaknesses of encoders on negation (general)

### Takeaway
Pretrained encoders often treat negated and affirmative statements alike. Negation-specific training data or unlikelihood objectives help on benchmarks, but the gains do not fully generalise.

### Cited Findings
- Kassner & Schütze (ACL 2020): LAMA-style probes with "cannot" vs "can" give nearly the same predictions; BERT is best among the tested models but still poor on most negated probes; models are also fragile with misleading context — [ACL Anthology 2020.acl-main.698](https://aclanthology.org/2020.acl-main.698/) [snippet]
- Hosseini et al. (unlikelihood training with negated generic sentences from raw text): on negated LAMA the mean top-1 error falls to 4%; NLI gains are described only as "some improvements" in the abstract — [arXiv 2105.03519](https://arxiv.org/abs/2105.03519) [opened, abstract only]
- Hossain et al. (EMNLP 2020, "An Analysis of NLI Benchmarks through the Lens of Negation"): argues that NLI models' poor negation performance is partly due to negation being under-represented in pretraining/benchmark data — [cited via the 2023 paper below] [snippet, secondary source only]
- García-Ferrero et al. (EMNLP 2023, "This is not a Dataset"): about 400k synthetic commonsense sentences, negation in about two-thirds; fine-tuning on negatives helps but generalisation to negation stays poor — [ACL Anthology 2023.emnlp-main.531](https://aclanthology.org/2023.emnlp-main.531/) [snippet]
- CONDAQA (Ravichander, Gardner, Marasović; EMNLP 2022): 14,182 contrastive QA pairs with over 200 negation cues; measures consistency as well as accuracy; reported as hard for SOTA — [arXiv 2211.00295](https://arxiv.org/abs/2211.00295) [snippet]. Note: my first fetch used the wrong arXiv ID; this is the correct one.
- Mixed evidence on "LLMs and negation": [Language models are not naysayers, arXiv 2306.08189](https://arxiv.org/pdf/2306.08189) [listed in search only, not opened].

### Inferences
- Synthetic negation-rich data is a published, tested route to better negation behaviour, but it is evaluated on benchmarks, not on dialogue.
- Consistency metrics (contrastive pairs) are a useful way to check a classifier without real calls.

### Gaps
- No verified number for negation-focused pretraining on a clinical or dialogue absent class.

---

## 4. Multilingual encoders and negation

### Takeaway
Cross-lingual negation scope transfer with mBERT/XLM-R works to a useful degree in the few studies I found, but I found no multilingual study that isolates negation for Bangla, and no study that checks whether the models handle negation semantically.

### Cited Findings
- Zero-shot cross-lingual negation scope (English-trained, tested on Russian, French, Spanish) with mBERT/XLM-R: multilingual models do fairly well; mBERT's errors mostly fall to the left of the cue — [NAACL-SRW 2021 (Shaitarova & Rinaldi)](https://aclanthology.org/2021.naacl-srw.3.pdf) [snippet; the PDF I opened was unreadable, so the cue-position claim is unverified]
- Earlier mBERT cross-lingual scope work reports a best zero-shot F1 of 72.46 — [CEUR Vol-2624 paper 13](https://ceur-ws.org/Vol-2624/paper13.pdf) [snippet]
- Legal domain: XLM-R Base best, token-level F1 up to 86.7% — [arXiv 2309.08695](https://arxiv.org/html/2309.08695) [snippet]

### Inferences
- These are scope tasks on formal text. They do not show that a Bangla dialogue classifier will handle a bare "না" answer.

### Gaps
- No verified mmBERT-specific negation result.

---

## 5. Medical dialogue symptom-status extraction

### Takeaway
Dialogue status extraction is harder than sentence-level assertion because the status depends on the question-answer pair and on who speaks. The best-documented approaches are speaker- and turn-aware matching models, plus knowledge-aware NLI formulations. I found no reported absent F1 for dialogue that I could verify.

### Cited Findings
- MIE (Zhang et al., ACL 2020): extracts symptoms, surgeries, tests and other items with their status from Chinese online consultations; uses a window-sliding annotation and a deep matching model that accounts for turn interaction — [ACL Anthology 2020.acl-main.576](https://aclanthology.org/2020.acl-main.576/) [opened, abstract only]. The PDF I tried was unreadable, so the label set, dataset size and F1 are not verified here. A snippet lists labels including patient-positive / patient-negative / doctor-positive / doctor-negative / unknown — [snippet, EMNLP 2022 speaker-aware paper](https://aclanthology.org/2022.emnlp-main.315.pdf) — needs checking against the original.
- Speaker-aware co-attention (EMNLP 2022) argues that existing methods, MIE included, do not model speaker identity — [snippet](https://aclanthology.org/2022.emnlp-main.315.pdf)
- KNSE (ACL Findings 2023): frames symptom status recognition as natural language inference, using CMDD (2,067 dialogues, 87,005 windows, 160 symptoms, statuses Positive/Negative/Unknown); micro-F1 requires both symptom and status to match; authors say status recognition is the weakest step — [arXiv 2305.16833](https://arxiv.org/html/2305.16833v1) [snippet]
- Two-stage generative framework on CMDD and Chunyu uses status candidates True/False/Uncertain and micro-F1 — [arXiv 2307.16200](https://arxiv.org/pdf/2307.16200) [snippet]
- Yes/no answer interpretation in dialogue: indirect answers (no explicit "yes/no") are hard even for LLMs; distant supervision plus blended training gives gains "as high as 11-34%" F1 across three new domains — [arXiv 2404.16262, NAACL 2024 Findings](https://arxiv.org/abs/2404.16262) [opened, abstract only]. This is the closest published match to a short caller "না" answering a doctor question; it does not give negative-class numbers.
- IMCS-V2-SR and BRIDGE use dialogue-level status labels (positive / negative / uncertain) that depend on the whole dialogue rather than the current sentence — [arXiv 2504.19467](https://arxiv.org/pdf/2504.19467) [snippet]

### Inferences
- Pairing each symptom with its preceding doctor question as input (question-answer linking) is the most direct architectural idea supported by the yes/no-answer work.
- Turn-aware input (speaker tags) is supported by the speaker-aware paper.
- A blanket denial ("none of these") covers many symptoms at once; the published dialogue setups label status per symptom, so a multi-label blanket answer needs an explicit rule or a synthetic example type.

### Gaps
- No verified negative-status F1 for MIE, KNSE or the speaker-aware model.
- No Chinese or English dialogue study that reports a per-class absent F1 I could read.

---

## 6. Bangla / Bengali negation

### Takeaway
Bengali negation is well described in grammar sources but I found no peer-reviewed Bangla negation dataset or negation-detection study. The Bangla search returned hate-speech, sarcasm and dialect corpora only.

### Cited Findings
- Negation forms: the copula takes forms of ন- (নই, নও, নন, নয়); existential আছ- takes নেই; other verbs take না; perfect tenses use the suffix -নি — [Bengali grammar, Wikipedia](https://en.wikipedia.org/wiki/Bengali_grammar) [snippet; not scholarly]
- নেই is invariable; the older নাই is still common in the East; নই is replaced by না in East Bengal dialects — [WordReference thread](https://forum.wordreference.com/threads/bengali-negation.3647229/) [snippet; forum, weak source]
- Bengali has no negative pronouns or adverbs; "no one / nothing" are built from question-word indefinites with না — [Wikipedia Bengali grammar](https://en.wikipedia.org/wiki/Bengali_grammar) [snippet]
- "Negation patterns in Bengali" treats na as independent and ni as tensed attached to the verb; authors not confirmed — [Academia.edu](https://www.academia.edu/70718854/United_Kingdom_Negation_patterns_in_Bengali) [snippet]
- BanglaDial-Abuse (arXiv 2610.01150) generates synthetic sentences that vary negation with pronouns and verb morphology, but its task is dialect classification — [arXiv 2610.01150](https://arxiv.org/abs/2610.01150) [snippet]
- Bangla-BERT is used in sentiment work with a lexicon-based hybrid — [arXiv 2411.19584](https://arxiv.org/pdf/2411.19584) [snippet, not checked for negation handling]

### Inferences
- The surface forms to cover in synthetic data are: না, নেই, নাই, নি (perfect/past), নয়/নই (copula), plus the question-word + না pattern for "কিছু না" / "কেউ না" style denials. Dialect variants (East Bengal vs Kolkata) matter for coverage.
- Because no Bangla negation benchmark was found, validation of any negation-coverage claim must be internal (synthetic dev split) or by reference to grammar, not by an external benchmark.

### Gaps
- No Bangla negation dataset, cue lexicon or scope study found with a verifiable source.
- No Bangla sentiment-negation paper was opened that verifies its negation method.

---

## 7. Cue / lexicon features and auxiliary negation tasks

### Takeaway
Explicit cue lexicons help rule-based systems most. For neural classifiers, the published evidence is that negation-aware pretraining or cue masking helps on negation benchmarks, and that a rule-based cue check is useful as a filter. I did not find a controlled study of lexicon features added to a fine-tuned BERT assertion classifier on dialogue.

### Cited Findings
- Cue masking and negation-focused pretraining improve negation detection over NegBERT — [arXiv 2205.04012](https://arxiv.org/abs/2205.04012) [snippet]
- Unlikelihood on negated sentences improves negated LAMA — [arXiv 2105.03519](https://arxiv.org/abs/2105.03519) [opened]
- Contrastive pairs (CONDAQA) reveal consistency failures that accuracy hides — [arXiv 2211.00295](https://arxiv.org/abs/2211.00295) [snippet]

### Gaps
- No verified result that a lexicon or scope-auxiliary task improves a dialogue absent class.

---

## What this means for the Laya classifier (inferences, not verified results)

1. **Mark the target in the input.** Entity markers or a question-answer template (e.g. "Q: ... A: ... Symptom: X") is the published design for assertion (van Aken 2021 checkpoint format). Likely the highest-value change for a 1%-frequency class because it lets the encoder bind the negator to the symptom.
2. **Model the answer to a question.** Yes/no-answer work shows indirect answers are the hard case; give the encoder the previous doctor question next to the caller turn.
3. **Synthetic negation coverage over Bangla forms.** Build synthetic dialogues covering না, নেই, নাই, নি, নয়/নই, question-word + না denials, blanket denials, and dialect variants. Measure per-form absent recall on the synthetic dev split only (no real calls for training).
4. **Cue-masking auxiliary objective** is cheap and has the strongest negation-specific evidence, but has not been tested for dialogue.
5. **Consistency checks** using minimal pairs (same question, "হ্যাঁ" vs "না") can be generated synthetically and used as a dev metric without real data.
6. Do not expect an external Bangla negation benchmark; none was found.

## Source-quality caveats
- Several headline papers (MIE, van Aken 2021, NegBERT, Kassner, Shaitarova, speaker-aware) were checked only via abstracts or snippets. Per-class absent F1 numbers from these are NOT reported here.
- The EMNLP 2022 speaker-aware paper's label list and MIE's label set need checking in the full text before citing.
- The Bengali grammar sources are non-scholarly (Wikipedia, forum). Treat them as orientation, not as citable linguistics.
