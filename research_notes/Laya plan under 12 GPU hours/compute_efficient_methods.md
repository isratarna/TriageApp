# Compute-efficient ways to improve Laya under about 12 Kaggle GPU-hours

Scope: research notes for the arms M1 to M14 in `reports/Laya accuracy improvement costed plan.md`. Target: Laya (mmBERT-base, about 310M parameters) on about 33k synthetic Bangla items, 23 symptoms, present / absent / not-discussed. Budget: Kaggle T4 (2 per session), about 12 GPU-h planned, 18 max. Date of research: December 2026.

Confidence key: **[S]** = stated in a fetched or searched source (abstract or snippet). **[3p]** = third-party blog or aggregator, not checked against the primary source. **[E]** = my estimate or inference, with the basis given. Everything marked [E] must be calibrated against the r3n logs before it is used in a plan.

Verification gap: the official Kaggle page (kaggle.com/docs/efficient-gpu-usage) returned only its title when fetched, so no Kaggle quota figure below is confirmed from Kaggle's own text.

---

## 1. Continued ("patch") fine-tuning from an existing checkpoint, with replay, versus full retrain

### Takeaway
No source found studies this exact setup for BERT-class classifiers with a replay ratio sweep. The closest evidence says a small replay buffer (about 1% of past data) can nearly remove forgetting in small BERT models, and that replay can also increase forgetting in theory. A patch run from r3n is cheap (see cost table), but its accuracy parity with a full retrain is unproven here and must be tested on the same dev-B gate.

### Cited Findings
- A replay buffer of about 1% of past training data, randomly mixed into current training, "nearly eliminates" catastrophic forgetting in minimal BERT and ALBERT models without hurting forward transfer [S] — [arXiv 2605.05495, "Shortcut Solutions Learned by Transformers Impair Continual Compositional Reasoning"](https://arxiv.org/pdf/2605.05495). Setting is compositional reasoning, not symptom classification.
- BERT retains much of its ability on earlier tasks even without replay; a larger replay interval slightly worsens representation ability [S] — [ICLR 2023 probing study, arXiv 2303.01081](https://arxiv.org/pdf/2303.01081v1).
- In continual linear regression, forgetting can be non-monotonic in the number of replay samples; replay can provably increase forgetting in some settings [S, theory only] — [arXiv 2506.04377, "Replay can provably increase forgetting"](https://arxiv.org/html/2506.04377).
- Federated time-series benchmark (not BERT): the best replay ratio is target-specific, and larger ratios reduced plasticity [S] — found in search results only; source not fetched.
- A wiki page claims 1 to 5% replay substantially mitigates forgetting, citing no study [3p, unverified] — [Miraheze wiki, Continuous fine-tuning](https://ai.miraheze.org/wiki/Continuous_fine-tuning). Do not cite as evidence.
- Arm-specific fit: the Laya plan's M3 (denial twins), M6 (hard negatives) and M10 (bias) change data or the logit only. M4 (evidence head) and M5 (turn-tagged input) change the head or the input format. [E] A patch from r3n is a natural fit for the first group. For M4 and M5, the input or head change shifts the representation the checkpoint was trained on, so a patch would need a longer schedule or a full retrain. Test this, do not assume it.

### Inferences
- [E] Patch cost. If the patch uses the new targeted items plus a replay sample of about 10 to 20% of the 33k base items, and trains for 1 to 2 epochs at the r3n learning rate, the step count is roughly 0.2 to 0.4 of a full 3 epochs. That gives about 0.7 to 1.5 GPU-h per patch arm, against 3 to 4 GPU-h for a full r3n run. Basis: the r3n run time in the plan, plus the arithmetic on step counts. Calibrate on one measured patch run.
- [E] Replay ratio. No source fixes a number for this task. Start with a replay share near 1 to 2 times the new-data share, sized so that the replay set covers every one of the 23 symptoms and all three states. Then sweep one value (about 10% replay) on dev-B. The 1% figure from arXiv 2605.05495 is the lower bound worth testing, not a target.
- [E] Variance. Because each patch starts from the same checkpoint and sees the same base data, two patch seeds should differ less than two full retrains. This would make a paired comparison against the parent checkpoint more sensitive. Not measured.

### Gaps
- No study found that compares a patched BERT-class classifier against a full retrain on the same data mixture, for any replay ratio. The main lead not read in full is [arXiv 2603.16177, "The Finetuner's Fallacy: When to Pretrain with Your Finetuning Data"](https://arxiv.org/pdf/2603.16177), which may bear on continued training versus retraining.
- No forgetting measurement on the 23-symptom label set exists in the notes. The dev-B check must include the un-targeted symptoms, or forgetting will be missed.

---

## 2. Parameter-efficient fine-tuning (LoRA, adapters, BitFit, freezing lower layers)

### Takeaway
PEFT methods are usually reported as accurate, but they save optimizer memory and trainable-parameter storage more than forward/backward compute. On a T4 they should not be expected to cut a 3 to 4 GPU-h run by much. Freezing lower layers saves more time because backward passes stop early, but I found no encoder classification source that measures this for mmBERT-size models.

### Cited Findings
- BitFit (train bias terms and the classifier only): bias terms are under 0.1% of parameters; reported as competitive with full fine-tuning on GLUE, more so with small-to-medium data [S] — [BitFit, arXiv 2106.10199](https://arxiv.org/html/2106.10199v2). The snippet notes a reverse correlation between how close BitFit gets to full fine-tuning and training-set size, which would argue against PEFT for a 33k-item set. Check the paper tables before quoting.
- A third-party replication reports BitFit competitive on GLUE with BERT-large [3p] — [LayerNorm-tuning paper, arXiv 2403.20284](https://arxiv.org/pdf/2403.20284). Per-task numbers were not checked.
- LoRA: on par with or better than full fine-tuning on GLUE with RoBERTa-base and RoBERTa-large, with fewer trainable parameters [S, abstract and search snippet] — [LoRA, arXiv 2106.09685](https://arxiv.org/abs/2106.09685). Exact GLUE tables were not read.
- [3p] A replication of LoRA on RoBERTa-base with rank 4 uses 0.3M trainable parameters [AutoLoRA, arXiv 2403.09113](https://arxiv.org/pdf/2403.09113). Not the original numbers.

### Inferences
- [E] Compute saving from PEFT. Under LoRA or BitFit, gradients still flow through every layer to reach the lower-layer adapters or biases, so the activation-gradient cost stays close to full fine-tuning. Expect 10 to 30% step-time saving at most, mostly from skipping weight-gradient matmuls and optimizer updates. This is my estimate from how backprop works, not a measured figure.
- [E] Freezing the bottom k of 22 layers (mmBERT-base uses 22 layers per [arXiv 2509.06888](https://arxiv.org/abs/2509.06888)) removes weight-gradient and activation-gradient work for those layers. Freezing the bottom 8 layers would save roughly 25 to 35% of a step, and a bit more memory. The accuracy risk is that the frozen lower layers cannot learn Bangla-specific denial and negation patterns if those are needed. Test by unfreezing late.
- [E] For the Laya plan, the useful PEFT case is a head-only or top-layer patch (M4 head, M5 head) rather than a general speedup. Save the time for the patch approach in section 1.

### Gaps
- No measured T4 timing for LoRA, BitFit or freezing on a 300M encoder at 1,024 tokens. Phase 0 can measure this in about 20 minutes on a single batch loop.
- No source found on freezing layers for multilingual encoder classification with a 3-way label head.

---

## 3. Data pruning, coresets and subsampling after the learning curve saturates

### Takeaway
Pruning by early-training scores (EL2N) has the strongest published support, but mainly in vision. For BERT-class NLP the same score family works only with later-epoch scores. Expect a modest data cut (for example 20 to 30%) to cost little if the learning curve is flat; the Laya learning curve has not been measured in the notes, so there is no evidence yet that it is flat.

### Cited Findings
- EL2N (norm of the error vector, computed early in training) can keep roughly half of CIFAR-10 and about a quarter of CIFAR-100 with no test loss, per the authors [S, abstract snippet] — [Paul et al., "Deep Learning on a Data Diet", arXiv 2107.07075](https://arxiv.org/abs/2107.07075).
- A reproduction finds EL2N at epoch 20 reproduces; GraNd at initialisation does not beat random pruning [S] — [arXiv 2303.14753](https://arxiv.org/abs/2303.14753).
- "BERT on a Data Diet" adapts GraNd and EL2N to NLP and finds early-step scores are not sufficient there, unlike vision [S, snippet] — [arXiv 2211.05610](https://arxiv.org/pdf/2211.05610).
- Uniform random dynamic pruning can beat static GraNd/EL2N-style pruning at aggressive rates, and the scoring pass adds cost [S, snippet] — [arXiv 2111.12621](https://arxiv.org/pdf/2111.12621).
- Dataset cartography (Swayamdipta et al., EMNLP 2020): one training run yields per-example confidence and variability, which sort examples into easy, ambiguous and hard regions. Code: allenai/cartography [S] — [ACL Anthology 2020.emnlp-main.746](https://aclanthology.org/2020.emnlp-main.746/), [GitHub](https://github.com/allenai/cartography). The paper's own pruning numbers were not read.
- Forgetting events (Toneva et al., ICLR 2019): examples that are learned and then forgotten can be dropped while keeping generalisation; the fraction was not in the snippets [S, qualitative] — [arXiv 1812.05159](https://arxiv.org/pdf/1812.05159).

### Inferences
- [E] Cartography is the cheapest route here: the training run that already exists (r3n) logs per-epoch probabilities if the logger is kept. Ambiguous items are often label-noise items. Because the gold labels are a three-LLM majority with no human check (plan section 1), dropping the most ambiguous items may remove real errors and real hard cases together. Do not prune on the gold label without checking the drop set by hand (counts only).
- [E] Pruning saves time in proportion to the data removed. A 25% cut saves about 25% of a full run (about 0.8 to 1 GPU-h per run), but pruning does not change the number of seeds or the screen design.
- Scope: this is a training-budget tool, not an accuracy tool. Its benefit is that every later arm trains faster. It has to be validated once on the un-pruned baseline.

### Gaps
- No NLP result for pruning fraction on a classifier with noisy LLM labels. The notes' label-instability source (arXiv 2504.15432) is a snippet only.
- No measured learning curve for Laya. Phase 0 can run r3n at 50% and 75% of the training data on one seed (about 1.5 to 2.5 GPU-h) to decide whether the curve is flat.

---

## 4. Model merging and weight averaging of existing checkpoints

### Takeaway
Averaging several fine-tunes from the same initialisation is a zero-training way to combine runs, and it is well supported for image and some NLP classifiers. Merging patch arms that were trained from the same r3n parent is the most plausible use. The evidence does not cover merging a denial-focused patch with a turn-tagged model, which changes the input.

### Cited Findings
- Model soups: averaging weights of several fine-tuned models from one pre-trained start can improve accuracy with no extra inference cost; models from the same start often lie in one low-error basin [S] — [Wortsman et al., arXiv 2203.05482](https://arxiv.org/abs/2203.05482). Greedy soups add only models that stay in the basin [S].
- A third-party summary gives CLIP ViT-B/32 on ImageNet: greedy soup +0.7 points over the best single model [3p, quoted secondhand; check the paper's table] — [same arXiv entry](https://arxiv.org/abs/2203.05482).
- Task arithmetic: a task vector is fine-tuned minus pre-trained weights; adding vectors can improve several tasks, and negating one reduces the target task [S] — [Ilharco et al., arXiv 2212.04089](https://arxiv.org/abs/2212.04089).
- TIES-Merging resolves interference by using parameter signs and magnitudes before merging [3p, from secondary descriptions] — [Yadav et al., arXiv 2306.01708](https://arxiv.org/abs/2306.01708). The method text was not read.

### Inferences
- [E] Zero cost, so any soup is free to test on dev-B once the checkpoints exist. Two patch arms from the same r3n parent (M3 and M6, both data-only) are a candidate. Average them, and then check the three-state F1 and the absent score on dev-B. Do not average a head-changed arm (M4) into the soup without a shared head.
- [E] Soups improve calibration and reduce seed variance, so they can partly replace the M9 seed-averaging arm. This is a hypothesis, not a finding.
- [E] Interference risk: task-vector merging assumes the deltas act on disjoint directions. Two patches that both push the absent logit may cancel. Measure the cosine between the two task vectors before averaging. It costs nothing.

### Gaps
- No source found on merging encoder classifiers trained with a typed-decision head, or on merging when the input format differs.
- The soup evidence is for image models and a few NLP tasks. No Bangla or clinical result.

---

## 5. Cheap experimental design and seed counts

### Takeaway
Screen with one or two seeds on a continuous paired metric, not on macro-F1 alone, and build the screen from patch runs off one parent checkpoint. Successive halving can cut the number of full-length runs, but only if partial-training scores predict final scores, which has not been checked for this task.

### Cited Findings
- Accounting for variance (Bouthillier et al., 2021): data bootstrapping is the largest single source of variance in benchmark results, and the sources are not additive; hyperparameter optimisation induces about as much variance as weight initialisation [S, snippet] — [arXiv 2103.03098](https://arxiv.org/abs/2103.03098). The paper argues against comparing means alone and recommends accounting for variance. The "51 times reduction in compute" claim for an estimator with more variance sources was seen in a snippet only [3p].
- Successive halving (Jamieson and Talwalkar, AISTATS 2016): given a budget large enough, the best arm is returned; Hyperband builds on it [S, abstract and summaries] — [arXiv 1502.07943 / PMLR v51](https://proceedings.mlr.press/v51/jamieson16.pdf).

### Inferences
- [E] Continuous metric. The plan's dev-B gate already uses mean p(absent) on the 31 gold-absent cells plus AUPRC on absent. This is sensible, because the macro-F1 change for one absent cell is only 0.012 (plan section 1). Add the per-cell log-probability difference paired by call, which is the most sensitive paired statistic available.
- [E] Seeds. The plan's note that two r3n seeds differ by about 2 absent cells (about 0.015 macro-F1) sets the noise floor. With that floor and a paired continuous score, two seeds per arm is enough to reject a large effect (for example, a shift of about one standard deviation). Detecting a 0.01 effect will need about 3 to 5 seeds, which a patch screen can afford only if each patch is about 1 GPU-h. This is inference from the stated noise, not a power calculation on the data. Phase 0 should compute the MDE from the cached rows.
- [E] Fractional-factorial. Patch arms with data-only changes (M3, M6) can be combined in one run by mixing their data, but that removes the ability to attribute the gain. Use a 2x2 for M3 and M6 only if each single arm passes the gate first.
- [E] Successive halving. Start 4 patch arms on a 1-epoch budget, keep the top half on a 2-epoch budget. This is sound only if the 1-epoch dev-B score ranks arms the same way as the full run. Check that on the r3n trajectory before using it.

### Gaps
- No source on how early dev scores predict final dev scores for BERT-class fine-tuning on noisy-label data. Phase 0 can check this from existing logged epochs.

---

## 6. Training-speed tricks on a T4 for a ~300M encoder at 1,024 tokens

### Takeaway
Measured gains from ModernBERT's engineering (unpadding, packing, torch.compile) are about 10 to 20% plus about 10%. Mixed precision is the largest lever on a T4 but needs an fp16 check, since the T4 has no bf16. Gradient checkpointing lowers memory and costs time, so it should be used only if memory is the limit. Realistic combined gain on a 1,024-token encoder: about 1.2 to 1.5x over a plain fp32 baseline [E].

### Cited Findings
- ModernBERT: full model unpadding gives about 10 to 20% training speedup over other unpadding methods (authors' ablation) [S] — [arXiv 2412.13663](https://arxiv.org/pdf/2412.13663); [ACL 2025 version](https://aclanthology.org/2025.acl-long.127.pdf).
- ModernBERT sequence packing reaches over 99% packing efficiency with a greedy algorithm and keeps batch sizes uniform [S] — same source.
- torch.compile adds about 10% training throughput in ModernBERT [S, snippet] — same source.
- Long-document inference speed of ModernBERT: about 2.65x (base) against next-fastest models [S, inference, not training] — same source.
- MosaicBERT uses unpadding [S, secondhand]; no throughput number was found in the search.
- ModernBERT architecture: mmBERT follows it, with 22 layers and intermediate size 1152 [S] — [arXiv 2509.06888](https://arxiv.org/abs/2509.06888). Note: a third-party review flags a token-count mismatch in that paper's stage budgets.

### Inferences
- [E] Mixed precision on a T4: the T4 (Turing) has fp16 tensor cores but no bf16 support. Use fp16 AMP with a loss scaler. Expected speedup on a 300M encoder: about 1.5 to 2x over fp32 at 1,024 tokens. This is my estimate from hardware class, not measured here, and it is the single biggest item to verify in phase 0. Note that mmBERT was pre-trained in bf16 on other hardware; check for fp16 overflow in the attention logits.
- [E] Dynamic padding and length bucketing: the saving depends on how varied the call lengths are. Laya uses fixed 1,024 windows in the plan; if most items are far shorter, bucketing can save 20 to 50%. The window is already tokenised at 768 for the state budget (plan), so measure the length histogram first.
- [E] Packing: useful only if items are short. Combine with the window fix (M1) so that short calls share a sequence. Keep the labels separated per item, or the head will see mixed items.
- [E] Gradient checkpointing: costs roughly one extra forward per checkpointed block (commonly about 20 to 30% more step time). Use it only if batch size is memory-bound.
- [E] torch.compile on Kaggle: about 10% at best from the ModernBERT figure, and compile time can be a few minutes per run. Worth it only for runs longer than about 30 minutes.

### Gaps
- No T4-specific fp16 benchmark for an encoder of this size was found in these searches. Phase 0 should time 50 steps each for fp32, fp16 AMP, and fp16 with dynamic padding on the real data.

---

## 7. Kaggle and other free compute: what is known (December 2026)

Almost all figures below are third-party. Phase 0 should check the account settings page and the Kaggle docs directly before the plan depends on them.

### Kaggle GPU
- Weekly GPU quota about 30 hours, "sometimes higher depending on demand", reset weekly [3p, quoting Kaggle's efficient-usage page] — [fastero.com, Kaggle GPU 2026](https://fastero.com/blog/kaggle-gpu); [Kaggle docs page, not readable when fetched](https://www.kaggle.com/docs/efficient-gpu-usage). Plan figure of about 30 h/week is consistent with this.
- Session length: one page says 9 hours per session (older Kaggle GPU tips page) [S via search snippet] — [Kaggle GPU tips page](https://www.kaggle.com/page/GPU-tips-and-tricks); newer third-party guides say 12 hours [3p] — [fastero, Kaggle notebooks](https://fastero.com/blog/kaggle-notebooks). Conflict unresolved; plan around 9 hours.
- Accelerators: two T4s as the default GPU; the P100 reported retired 15 September 2026 [3p] — [fastero, Kaggle GPU 2026](https://fastero.com/blog/kaggle-gpu); [CLI docs as cited in a blog post, 3p] — [mini AI tools](https://miniaitools.com/news/kaggle-guide-free-gpu-and-perks-2026/). The plan's T4 memory (15 or 16 GB) is consistent with T4 specs.
- Whether a 2×T4 session counts double against the GPU-hour quota: **not found**. Treat it as double until Kaggle's page or the account's usage meter says otherwise. This matters: at double counting, a 3.5 GPU-h run on two GPUs costs 7 quota hours, which halves the number of runs per week. [E] Plan for the worst case, and run single-GPU jobs (DataParallel is not needed for a 310M model at batch sizes that fit one T4) so that the count is unambiguous.
- Colab link bonus: linking a paid Colab Pro or Pro+ subscription has been reported to add extra Kaggle GPU hours, described as experimental and revocable [3p] — [fastero, Kaggle GPU 2026](https://fastero.com/blog/kaggle-gpu). Not a planning input; and the PI's no-paid-options constraint excludes it.

### Kaggle TPU
- TPU v3-8 (8 cores, 128 GB HBM, 96 host CPUs, about 330 GB RAM) with a separate quota of up to 20 hours per week and 9 hours per session [3p] — [aifree.dev](https://aifree.dev/offer/kaggle-free-gpu-tpu); [Kaggle TPU thread, older, lists v3-8 as deprecated in one entry](https://www.kaggle.com/discussions/questions-and-answers/408081).
- A social-media post says v3-8 is being moved to TPU v5e-8 [3p, unverified] — [Threads post](https://www.threads.com/@meta.ai/post/DgLxDQ7jjjh/yes-its-real-and-the-numbers-check-out-kaggle-notebooks-lets-you-pick-tpu-v-in/).
- **Feasibility of a PyTorch ModernBERT-style encoder on TPU: not researched.** Training would go through torch_xla, which needs static shapes (so fixed 1,024 padding) and has its own debugging cost. [E] Recommendation: do not plan the core arms on TPU. Treat it as a side experiment for one seed of r3n if a free engineer-day exists, and measure the step time against the T4 before counting on it.

### Google Colab free
- T4 GPU when available, no published weekly quota, 12-hour maximum per notebook run [3p; the FAQ was not fetched] — [fastero, Colab limits](https://fastero.com/blog/google-colab-limits); [tensorcore.si](https://tensorcore.si/free-gpu-for-ai/). Usage-limit error when the allowance is used up; waits reported from hours to days [3p, anecdotal].
- Burn rate about 1.1 compute units per hour on a T4 [3p, user-measured] — same sources.
- [E] Colab is not reliable enough to hold a planned schedule. Use it as overflow only.

### SageMaker Studio Lab
- Free GPU: 4 hours per session and 4 GPU hours per 24 hours, with availability "not guaranteed" [3p, quoting AWS terms] — [aicreditmart](https://aicreditmart.com/ai-credits-providers/amazon-sagemaker-studio-lab-free-ml-environment-guide-2026/).
- Reported as closed to new sign-ups from 30 July 2026 [3p, not confirmed on AWS's own page]. If so, a new user cannot use it. **Check before planning.**

### Lightning AI (free plan)
- Sources conflict. Lightning's pricing page reportedly lists 40 monthly credits, or 240 yearly, with about 75 free T4 hours in its table [S via search snippet] — [lightning.ai/pricing](https://lightning.ai/pricing). Third-party guides say 15 credits per month, about 22 T4 hours [3p] — [aicreditmart](https://aicreditmart.com/ai-credits-providers/lightning-ai-free-plan-22-gpu-hours-month-guide-2026/). Free plan limits: up to 2 concurrent GPUs, 50 GB persistent storage, free credits expire monthly [3p].
- [E] Plausible free T4 time: 20 to 70 hours per month. Not verified; check the account.

### Paperspace Gradient
- The free plan includes a free GPU (M4000), sessions capped at 6 hours, no published GPU-hour quota, and a queue when free machines are busy [3p] — [fastero, Paperspace Gradient 2026](https://fastero.com/blog/paperspace-gradient); [Paperspace blog comparison, older](https://blog.paperspace.com/gradient-kaggle-notebook-comparison/).
- The M4000 is the oldest GPU on the price list [3p]. [E] Too slow and too short for a 310M encoder at 1,024 tokens, except for inference or a single small check.

### Academic or other programs
- Not researched in these searches. Mention only if the PI has an institutional account; no purchase is needed.

---

## Ranked summary with cost estimates

Costs are GPU-hours on a T4 for one run unless stated. Full r3n run = 3 to 4 GPU-h [plan; to be calibrated]. "Savings" compares with the plan's naive arm cost of about 3.5 GPU-h per seed.

| Technique | Where it fits in Laya plan | Compute (est.) | Accuracy risk | Evidence | Note |
|---|---|---|---|---|---|
| Patch from r3n on targeted data + replay | M3, M6 (data-only); M10 (bias) | about 0.7 to 1.5 per run (E), vs 3.5 | Forgetting of un-targeted symptoms; replay ratio not known | arXiv 2605.05495 (1% replay, minimal BERT); arXiv 2506.04377 (replay can hurt) | Biggest saving; test forgetting on all 23 symptoms |
| Head-only or top-layer patch | M4, M5 head | about 0.5 to 1 (E) | Representation shift if input changes | none directly | Needs a probe of whether the input change can be learned from a frozen base |
| Freeze bottom 8 of 22 layers | all arms | about 25 to 35% saving per step (E) | Loss of Bangla-specific lower-layer adaptation | none for this model | Measure in phase 0 |
| LoRA / BitFit | all arms | 10 to 30% step time (E); big memory saving | Accuracy close to full on GLUE; reverse trend with data size | [2106.09685](https://arxiv.org/abs/2106.09685), [2106.10199](https://arxiv.org/html/2106.10199v2) | Use for memory, not speed |
| Data pruning (cartography or EL2N) | after a flat learning-curve check | about proportional to kept data | Drops hard or noisy items; gold labels are unverified | [2107.07075](https://arxiv.org/abs/2107.07075), [2211.05610](https://arxiv.org/pdf/2211.05610), [2020.emnlp-main.746](https://aclanthology.org/2020.emnlp-main.746/) | Check the drop set by hand (counts only) |
| Model soup of patch arms from one parent | after patches | zero training | Task-vector interference | [2203.05482](https://arxiv.org/abs/2203.05482), [2212.04089](https://arxiv.org/abs/2212.04089) | Free to test on dev-B |
| Paired continuous metric and 2 seeds per arm | screening | none | Power only for large effects | [2103.03098](https://arxiv.org/abs/2103.03098) | Compute MDE from cached rows |
| Successive halving on patch arms | screening | about half of screen cost (E) | Early score may not rank arms | [Jamieson and Talwalkar](https://proceedings.mlr.press/v51/jamieson16.pdf) | Verify on r3n logs |
| fp16 AMP on T4 | all runs | about 1.5 to 2x (E) | fp16 overflow | none fetched for this size | Biggest engineering lever; test first |
| Dynamic padding / bucketing | all runs | 20 to 50% if lengths vary (E) | none | [2412.13663](https://arxiv.org/pdf/2412.13663) (packing, unpadding) | Check the length histogram |
| Packing | M1 | a few percent more (E) | label mixing if not separated | [2412.13663](https://arxiv.org/pdf/2412.13663) | Only if items are short |
| torch.compile | long runs | about 10% (3p) | compile time | [2412.13663](https://arxiv.org/pdf/2412.13663) | Only for runs over 30 min |
| Gradient checkpointing | only if memory-bound | costs 20 to 30% time (E) | none | none fetched | Avoid unless needed |

Combined estimate for patch arms with fp16 and bucketing: about 0.5 to 1 GPU-h per arm (E), so the screen in plan phase 2 (about 37 GPU-h) could drop to about 8 to 15 GPU-h if the patch approach holds for M3 and M6. M4 and M5 keep full or long runs. This is a rough planning number, not a result.

## Recommended order for phase 0 (about 2 to 3 GPU-h, all on Kaggle)
1. Confirm the Kaggle quota meter and whether a 2×T4 session counts double (no GPU-h spent, just the usage page).
2. Time 50 steps each for fp32, fp16 AMP, and fp16 with bucketing on the real data (about 0.2 GPU-h).
3. Measure the length histogram of the 33k items and the 16 long dev-B calls.
4. Log the per-epoch probabilities on r3n if it is not already logged, and compute the learning curve at 50% and 75% of the data for one seed (about 1.5 to 2.5 GPU-h).
5. Run one patch arm (M3-style, data-only, 10% replay) from r3n seed 0 and measure forgetting on all 23 symptoms, dev-B only (about 1 GPU-h).
6. Compute the paired continuous metric and its MDE from cached rows (no GPU).

## Inferences for the plan
- The biggest saving is in patch fine-tuning for data-only arms (M3, M6, M10), not in PEFT. PEFT saves memory; it does not save much time on a T4.
- Use fp16 and length bucketing before any arm runs; they are probably worth more than all PEFT options together, but they need measurement on this model.
- Do not use Colab, Studio Lab, Lightning or Paperspace as a schedule base. Kaggle is the only free source with a published weekly quota, and its 2×T4 counting is still unknown.
- Do not plan on TPU until torch_xla step time is measured against the T4.
- Pruning and soups are cheap to test once the phase 0 learning-curve and patch data exist. Both should be reported as Laya variants under the plan's single-model rule.

## Open gaps (summary)
- Patch-versus-full-retrain parity and replay ratio for a BERT-class classifier: no direct source.
- PEFT and freezing speed on a T4 for a 300M encoder: no measurement.
- Data pruning fraction for NLP classifiers with noisy labels: no source.
- Soup merging of encoder classifiers with a typed head: no source.
- Kaggle official quota, session limit, and TPU status: not confirmed from Kaggle's own page.
- SageMaker Studio Lab availability after July 2026: unconfirmed.
- TPU feasibility for PyTorch encoders: not researched.
