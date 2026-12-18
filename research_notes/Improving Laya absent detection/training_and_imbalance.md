# Training-side methods for rare-class F1 and macro-F1 (typed present / absent / not-discussed classifier)

Verification note: every source below was located with WebSearch and checked through its search-result summary. None was opened in full with WebFetch, so numbers marked "snippet" come from partial PDF or table extraction and must be checked against the paper before they are quoted in the paper. Text-classification-specific evidence is thin; most rigorous effect sizes come from vision long-tail work and must be transferred with caution. No Bangla or mmBERT-specific sources were searched.

## 1. Class imbalance: loss-side and prior-side methods

### Takeaway
Loss reweighting and margin methods are well established on vision long-tail benchmarks, and focal loss is the most-cited option in NLP. For a 3-way task where "absent" is 0.8% of cells, the most direct and simplest levers are class-weighted CE or post-hoc logit adjustment (see section 2). Evidence that any of them beats a tuned weighted CE in text classification is weak and mixed.

### Cited Findings
- Logit adjustment (Menon et al.) applies label-prior-based logit offsets either post-hoc to a trained model or inside the loss; the authors claim this widens the relative margin between rare and dominant labels and that the methods unify and generalise earlier proposals. Published at ICLR 2021; arXiv 2007.07314 (first posted 2020) — [arXiv abstract/PDF](https://arxiv.org/pdf/2007.07314); [ICLR/Google Research page](https://research.google/pubs/long-tail-learning-via-logit-adjustment/). Effect sizes not captured in my search; see Gaps.
- LDAM (Cao et al., NeurIPS 2019) gives minority classes larger margins, with margin scaling with the inverse fourth root of class count (γ_j = C / n_j^{1/4} per a secondary summary), and pairs with deferred re-weighting (DRW) — [arXiv 1906.07413](https://arxiv.org/abs/1906.07413). Reproduction snippet: in MetaSAug (arXiv 2103.12579) the authors re-ran LDAM-DRW on CIFAR-LT-10 with ResNet-32 and report test top-1 errors of 25.26 / 21.88 / 18.73 / 15.10 / 11.63 across five imbalance settings, versus 33.25 to 12.68 for plain LDAM — [MetaSAug](https://arxiv.org/pdf/2103.12579) (snippet). Vision benchmark, not text.
- Focal loss (Lin et al., 2017) adds a (1 − p_t)^γ modulating factor to CE; motivated by foreground/background imbalance in dense detection — [arXiv 1708.02002](https://arxiv.org/abs/1708.02002). A third-party summary reports γ=2, α=0.25 beating α-balanced CE by 2.9 AP; I did not verify this against the paper.
- Text-side: a hybrid-loss paper argues focal loss's loss value is greatly weakened versus CE when estimated probability is small, especially at large γ — [arXiv 2104.04197](https://arxiv.org/pdf/2104.04197) (snippet). An adaptive focal-loss BERT study for multi-label text reports that static focal loss beats CE only when highly tuned, and that an adaptive variant does better — [arXiv 2104.04197 related search results] (snippet; exact citation not confirmed).
- A Swedish master's thesis on BERT/LSTM text classification reports weighted CE as "simple, yet effective" for reducing majority-class bias; no clean focal-vs-weighted ranking in the snippet (thesis: [DiVA portal](https://www.diva-portal.org/smash/get/diva2:1617597/FULLTEXT01.pdf)).
- SemEval-2025 Task 9 system: focal loss plus EDA augmentation raised BERT macro-F1 substantially on one subtask; no class-weighted CE comparison — [arXiv 2505.00021](https://arxiv.org/html/2505.00021) (snippet).
- Class-aware contrastive optimisation paper (arXiv 2410.22197) uses CEWF (cross-entropy weighted focal) and BERT focal loss as baselines; mixed results across datasets — [arXiv 2410.22197](https://arxiv.org/pdf/2410.22197) (snippet).

### Inferences
- Focal loss is sensitive to γ, and text results show it needing tuning to beat CE. Class-weighted CE is the cheapest baseline to add first and is the one the text evidence most often calls "simple and effective".
- LDAM and logit adjustment are attractive because they carry a theoretical link to margins/priors, but no text-classification effect size was found. Treat as a hypothesis to test on dev, not a predicted gain.
- Oversampling absent cells is not separately evidenced here; with ~1.6k synthetic calls, duplicating absent-cell examples risks memorising template phrasing. Oversampling and class weights are roughly interchangeable in expectation; pick one, not both without checking.

### Gaps
- No head-to-head macro-F1 numbers for logit adjustment, balanced softmax, or LDAM on a multi-class text classifier were retrieved. Menon et al. reported vision results (Imagenet-LT, iNaturalist, etc.) that I did not open.
- Not searched: balanced softmax (Ren et al. 2020) numbers, and whether class-weighted CE is reported with a per-class F1 gain in NLP specifically.

## 2. Post-hoc decision rules: bias/threshold tuning and calibration

### Takeaway
Post-hoc prior correction (logit adjustment) and per-class thresholding are the cheapest route to macro-F1 gains and need no retraining. The main risk is overfitting the decision offsets to small dev sets, which is especially acute here (~115-119 real calls per dev split, with absent cells possibly in the single digits).

### Cited Findings
- Lipton, Elkan and Narayanaswamy show that F1-optimal thresholds relate to the best achievable F1 for real-valued classifiers; for calibrated probabilities the optimal threshold equals half the optimal F1, and a completely uninformative classifier should label everything positive under F1-optimal thresholding, which is undesirable for rare positives. Also treats macro/micro/per-instance multilabel F1 — [arXiv 1402.1892](https://arxiv.org/abs/1402.1892).
- Guo et al. (ICML 2017) show modern networks are poorly calibrated and that temperature scaling, a one-parameter fit, is effective on most datasets and leaves predicted classes (and accuracy) unchanged — [arXiv 1706.04599](https://arxiv.org/abs/1706.04599); [PMLR 70](https://proceedings.mlr.press/v70/guo17a.html). Temperature scaling does not change argmax, so it does not change macro-F1 directly; it matters for threshold/bias tuning and for averaging across seeds at probability level.
- Logit adjustment (Menon et al., above) is itself a post-hoc prior correction option.

### Inferences
- Safe procedure (my reasoning, not from a cited source): (a) fit temperature on dev-A only; (b) tune a small number of per-class additive logit offsets (2 free parameters for 3 classes, one fixed) on dev-A, evaluating on dev-B; (c) swap roles and check that the chosen offsets transfer; (d) only freeze the final offsets and evaluate test once. Prefer a coarse grid with a stability criterion (e.g., keep only offsets that improve macro-F1 on both halves) over a free optimiser.
- Lipton's result implies that an F1-optimal cut can sit far from 0.5 for rare classes; the offset search should be unconstrained within a sensible range, not fixed to the calibrated-probability threshold.
- Because the test set is read once and dev is ~230 calls total, report the variance of the chosen offsets across dev splits and seeds.

### Gaps
- No source found on the statistical reliability of per-class threshold tuning with n of 5-10 positives per class. Cross-validation over the two dev splits is my suggestion, not a cited result.
- Did not check the Lipton paper's multiclass extension in detail.

## 3. Counterfactual and contrastive minimal pairs (negation sensitivity)

### Takeaway
Counterfactually-revised data (human or LLM-written minimal edits that flip the label) has evidence of improving robustness in sentiment and NLI, and contrast sets provide an evaluation tool for the same local-boundary question. Both point to minimal pairs as a useful training-data design for present/absent flips, which is the exact confusion the absent class suffers from.

### Cited Findings
- Kaushik, Hovy and Lipton (ICLR 2020) ask annotators to revise documents to flip labels. Models trained on original data fail on counterfactual versions and vice versa. Models trained on counterfactually-augmented IMDb do better than models trained on comparable quantities of original data in almost all cases, though BERT did worse than random guessing in one setting — [arXiv 1909.12434](https://arxiv.org/abs/1909.12434); [code/data](https://github.com/acmi-lab/counterfactually-augmented-data). Follow-up: "Explaining the Efficacy of Counterfactually Augmented Data" (arXiv 2010.02114), listed in citation records only.
- Gardner et al. (Findings of EMNLP 2020) build contrast sets: small label-flipping edits to test instances, giving a local view of the decision boundary; released 401 perturbed instances forming 239 contrast sets across 10 datasets — [ACL Anthology 2020.findings-emnlp.117](https://aclanthology.org/2020.findings-emnlp.117/); [contrast-sets repo](https://github.com/allenai/contrast-sets) (linked from the authors' materials, not opened). Authors argue an i.i.d. score can reward overly simple boundaries.

### Inferences
- CAD-style augmentation is most relevant to the absent-vs-present boundary if the flip is minimal (one clause changes polarity, e.g. "no rash on arms" vs "rash on arms"). This is a plausible route to negation sensitivity; no Bangla or clinical evidence was found.
- Contrast sets are useful as an evaluation tool on dev only: write them from real dev calls is forbidden for training, so any contrast set must be synthetic or built from dev only for measurement, not training.

### Gaps
- No quantitative negation-specific gain for CAD-style augmentation on NLI was extracted in this search; the Kaushik numbers are sentiment, not NLI.
- Not searched: contrastive objectives (SupCon-style) on minimal pairs for classification.

## 4. Knowledge distillation from a strong LLM (soft labels, rationales)

### Takeaway
Rationale-augmented multi-task training (Distilling step-by-step) shows gains for small models over standard fine-tuning and distillation on several reasoning and NLI benchmarks, and LLM-as-annotator studies show zero-shot LLM labels can match or beat crowd-workers on text annotation. Both support using a strong LLM to label or explain synthetic text, with the caveat that LLM labels are not gold.

### Cited Findings
- Hsieh et al. (Findings of ACL 2023, pp. 8003–8017) use LLM-generated rationales as extra supervision for small models in a multi-task framework; a 770M T5 beats 540B PaLM few-shot on one benchmark using 80% of the data — [arXiv 2305.02301](https://arxiv.org/abs/2305.02301); [ACL Anthology 2023.findings-acl.507](https://aclanthology.org/2023.findings-acl.507/). Authors report beating standard fine-tuning and distillation with fewer labelled or unlabelled examples across 4 benchmarks.
- Multi-task vs single-task T5 table (snippet from the arXiv version): e-SNLI 88.88 → 89.51; ANLI 43.50 → 49.58; CQA 61.37 → 63.29; SVAMP 63.00 → 65.50. Table number and version not confirmed (see Gaps).
- Gilardi, Alizadeh and Kubli report zero-shot ChatGPT beating MTurk crowd-workers on text annotation; v2 reports about +25 percentage points average zero-shot accuracy over crowd-workers across four tasks (n=6,183 tweets/news), and intercoder agreement above crowd-workers and trained annotators — [arXiv 2303.15056](https://arxiv.org/abs/2303.15056). Versions disagree on sample sizes; check the version cited.

### Inferences
- Rationale distillation for this task would mean asking a strong LLM for the evidence turn(s) supporting each present/absent/not-discussed label and training the encoder to predict them as an auxiliary target. This is compatible with the no-clinician constraint only if the LLM labels are never treated as gold on real calls.
- Soft labels from a strong LLM are the most direct form; their effect on rare classes is not evidenced here, and an LLM may be miscalibrated on "absent" exactly as the encoder is.

### Gaps
- No distillation study on an encoder classifier for clinical/medical multi-label or typed extraction was retrieved.
- The Hsieh et al. gains are generative-model (T5) results on reasoning/NLI; not directly evidence for a 322M encoder on typed extraction.

## 5. Regularisation and training dynamics

### Takeaway
R-Drop gives a consistent small GLUE gain, and model soups give a free ensemble-like gain at fixed inference cost. Neither was tested on rare-class macro-F1, and both need dev-set selection of hyperparameters (α for R-Drop, soup membership for soups).

### Cited Findings
- R-Drop (Liang et al., NeurIPS 2021) adds a KL consistency loss between two dropout sub-models; reports average GLUE gains of 1.21 points on BERT-base and 0.80 on RoBERTa-large; α=1.0 is a good default for most tasks but is sensitive per task — [arXiv 2106.14448](https://arxiv.org/pdf/2106.14448) (snippet from PDF text; per-task table not checked).
- Model soups (Wortsman et al., ICML 2022) average the weights of independently fine-tuned models with the same architecture; greedy soup selects 14 of 58 models and beats the best single model on all datasets except ObjectNet; also reported for NLP tasks — [arXiv 2203.05482](https://arxiv.org/abs/2203.05482); [PMLR 162](https://proceedings.mlr.press/v162/wortsman22a.html); [code](https://github.com/mlfoundations/model-soups).
- LDAM-DRW, label smoothing, SWA and layer-wise LR decay: not searched in this pass.

### Inferences
- The current pipeline (2-3 seeds averaged at probability level) is an ensemble. A weight-space soup would give similar variance reduction at one model's inference cost, but averaging weights from seeds that trained on different noisy-copy mixes should be checked, not assumed.
- Label smoothing is known to interact with soft targets and can compress confidences on rare classes, which affects any post-hoc offsets. Check before combining with section 2.

### Gaps
- No label-smoothing or SWA result on rare-class F1 was retrieved.
- Multi-task auxiliary (evidence-turn tagging, negation-cue tagging): the Hsieh et al. multi-task result is the only evidence cited here.

## 6. Synthetic-to-real gap

### Takeaway
Domain-adaptive continued pretraining (DAPT/TAPT) on in-domain unlabelled text has consistent evidence across domains for RoBERTa, and a cheap task-corpus variant (TAPT with data selection) matches much of the gain. For this project, unlabelled real calls cannot be used for training, so the only permitted DAPT corpus is de-identified or non-real Bangla conversational text, which limits the benefit.

### Cited Findings
- Gururangan et al. (ACL 2020) show domain-adaptive pretraining (DAPT, continued MLM on in-domain unlabelled text) improves RoBERTa in high- and low-resource settings across four domains and eight classification tasks; task-adaptive pretraining (TAPT) on the small unlabelled task corpus gives a large boost, with or without DAPT; task-corpus augmentation via simple data selection is an alternative when DAPT corpora are unavailable — [ACL Anthology 2020.acl-main.740](https://aclanthology.org/2020.acl-main.740/); [code](https://github.com/allenai/dont-stop-pretraining).

### Inferences
- The real-calls constraint means TAPT on real call text is out, even unlabelled (the PI rule covers training data). Any MLM step must use synthetic or public Bangla conversational text, and its benefit to the synthetic-to-real gap is not evidenced by Gururangan et al. (they did not test synthetic-to-real).
- Data filtering by quality (e.g., drop LLM outputs that fail a consistency check) is plausible but no effect size was retrieved.

### Gaps
- No Bangla-specific DAPT evidence, and no evidence on whether continued MLM on LLM-generated text reduces a synthetic-to-real gap.
- Noise augmentation: the project's own result (noisy copies +0.04-0.06 macro-F1) is the only effect size in this area; no external source checked.

## Priority shortlist for the user to test on dev only (my synthesis, not a cited ranking)
1. Class-weighted CE (or balanced sampling) as a first step; low cost, consistently named as a strong baseline.
2. Post-hoc per-class logit offsets on dev-A, validated on dev-B and vice versa; keep the offsets only if stable across splits.
3. Minimal-pair (counterfactual) synthetic augmentation for present/absent flips, evaluated by a contrast-set style check on dev.
4. Rationale or evidence-turn auxiliary target from a strong LLM, with the LLM's labels treated as silver labels only.
5. Weight soup or extra seeds as a variance-reduction step, compared with the current probability-level average.

## Source list (all located via WebSearch; none fully fetched)
- Menon et al., arXiv 2007.07314 — https://arxiv.org/pdf/2007.07314
- Cao et al. LDAM, arXiv 1906.07413 — https://arxiv.org/abs/1906.07413
- MetaSAug reproduction, arXiv 2103.12579 — https://arxiv.org/pdf/2103.12579
- Lin et al. focal loss, arXiv 1708.02002 — https://arxiv.org/abs/1708.02002
- Hybrid loss for text, arXiv 2104.04197 — https://arxiv.org/pdf/2104.04197
- SemEval-2025 Task 9, arXiv 2505.00021 — https://arxiv.org/html/2505.00021
- Class-aware contrastive, arXiv 2410.22197 — https://arxiv.org/pdf/2410.22197
- Lipton et al., arXiv 1402.1892 — https://arxiv.org/abs/1402.1892
- Guo et al., arXiv 1706.04599 — https://arxiv.org/abs/1706.04599
- Wortsman et al. model soups, arXiv 2203.05482 — https://arxiv.org/abs/2203.05482
- Liang et al. R-Drop, arXiv 2106.14448 — https://arxiv.org/pdf/2106.14448
- Kaushik et al., arXiv 1909.12434 — https://arxiv.org/abs/1909.12434
- Gardner et al., ACL Anthology 2020.findings-emnlp.117 — https://aclanthology.org/2020.findings-emnlp.117/
- Hsieh et al., arXiv 2305.02301 — https://arxiv.org/abs/2305.02301
- Gilardi et al., arXiv 2303.15056 — https://arxiv.org/abs/2303.15056
- Gururangan et al., ACL Anthology 2020.acl-main.740 — https://aclanthology.org/2020.acl-main.740/

## Gaps (overall)
- Every numeric claim above is from a search snippet or secondary summary. Before any number enters the paper, open the source and check the table cited.
- Not covered: negation-specific augmentation effect sizes, label smoothing and SWA with rare classes, balanced softmax numbers, Bangla or multilingual DAPT, per-class threshold overfitting analysis, and mmBERT-specific fine-tuning recipes.
