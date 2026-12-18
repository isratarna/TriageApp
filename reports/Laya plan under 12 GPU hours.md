# Patching r3n fits Laya's fixes inside 12 GPU-hours

Laya can plausibly gain **0.01 to 0.04 test macro-F1** within a **12 GPU-hour core plan** that costs **about $12 to 24 of Azure credit** and **about 15 engineer-days**. The plan fits because a measured r3n run takes **about 1.45 GPU-hours** on one T4, not the 3 to 4 the earlier costed plan assumed. The largest saving comes from **warm-start patches on the r3n checkpoints with replay**, which cost **about 0.35 GPU-hours** each. Only the arms that change the head or the input format need full retrains. The core plan runs two zero-training inference checks, two data patches (denial twins and hard negatives), a turn-tagged input retrain, an English symptom-status stage (M14), and a three-seed combination of the winners. The **18-hour extended plan** adds the evidence-turn head (M4) and second seeds for whatever passes. The **30-hour ceiling** buys little on test, because **only 5 of 110 test calls are long** and most long-call gains were measured on dev-B. The projected Laya test macro-F1 is **0.84 to 0.87 for core and 0.85 to 0.88 for extended**, against r3n's **0.833** and Jev's **0.906**. Reaching Jev's score needs confidence routing of low-margin calls to Jev, which must be reported as a separate hybrid system.

## Free checks and window fixes go first, for 1.4 GPU-hours

The earlier plan costed each retrain at 3 to 4 GPU-hours. The r3n manifests show **4,813 s (80 min) and 4,543 s (76 min) of training** for seeds 0 and 1 ([r3n-s0 manifest](C:/Users/User/Downloads/realtime rash/runs/kaggle-laya-r3n/models/r3n-s0/training_manifest.json)). Adding the four dev benches (about 5.3 min, measured) and about 4 min of kernel setup gives **82 to 87 minutes of wall-clock per run, or about 1.45 GPU-hours** (measured from log timestamps). The earlier report's phase 2 cost of 37 GPU-hours was therefore overstated by about 2.5 times, and the full-retrain core came to about 19 GPU-hours, which does not fit. The fix is to stop retraining where a patch or an inference change will test the same idea.

Two inference-only checks cost almost nothing. Overlapping 768-token windows (M1) and one 8k-token pass (M2) test whether the 768-token state budget costs present recall on long calls. Measured recall on long dev-B calls is 49% against 80% on short ones, and these checks can use the cached dev rows for the scoring but need a fresh forward pass for the probabilities. Two more zero-training checks test the denial link without changing the head. A sub-state extraction (idea 3 in the zero-training note) feeds the head only the caller turns that contain a lexicon hit, each with its nearest prior health-worker question, in original order. The head-and-tail variant keeps the first and last parts of the call. Both are declared rules with no model in the selection, so they count as Laya variants. The weight soup of r3 and r3n is a single network with the inference cost of one model, and it costs a few minutes of evaluation. The absent-logit bias (M10) is a dev-B-only check on cached rows at zero GPU cost, and it is rejected if it moves more than one dev-B cell.

The phase-zero measurements cost 0.2 GPU-hours and 1.5 engineer-days. They are the continuous dev-B score on the cached rows (mean p(absent) on the 31 gold-absent cells, plus AUPRC), the minimum detectable effect, the error-versus-margin curve for the Jev routing, a count-only label audit of the cells that both readers miss, and a token-length histogram. The token histogram must run on Kaggle, because the team's rule allows de-identified calls to run only there, not on the local CPU. A reload check on the exported r3n-s0 checkpoint also belongs here: it confirms that the warm-start loader reproduces the saved dev NLL before any patch is trusted.

## Warm-start patches replace most retrains and save about 1.1 hours each

A patch starts from the exported r3n checkpoint (already on Kaggle as `aalveeaarham2003/laya-r3n`, `r3n-s0.zip`), trains for one epoch on the new items plus a replay sample of the original training data, and then runs the same bench. The cost is about **0.35 GPU-hours** (estimate): 4 minutes of setup, 1 minute of loading, about 7 minutes of training on 6,000 new items plus 6,000 replay items at about 35 ms each, about 4 minutes of fp32 dev evaluation, and 5.3 minutes of bench. The code already reads an exported directory through `pretrained_base` (`src/triage/finetune.py`), so a patch needs a small change to skip the template calls, roughly half an engineer-day. Replay is the main risk, because a patch on new data alone can erode symptoms it does not see. The evidence on replay is mixed. A replay buffer of about 1% of past data nearly removed forgetting in small BERT models ([arXiv 2605.05495](https://arxiv.org/pdf/2605.05495)), but replay can also increase forgetting in some settings ([arXiv 2506.04377](https://arxiv.org/html/2506.04377)). This plan starts at about 10 to 20% replay and changes that only if the control shows forgetting. The patch learning rate should be declared before the runs as one third of the r3n rates (encoder about 8e-6, head about 3e-5). Those values are a starting point and have not been tested.

Every patch arm needs a **warm-start control**, which is the same parent, the same replay sample and the same schedule, with **no new items**. Without it, a patch that gains on dev-B could be gaining only from extra training. The control costs 0.35 GPU-hours per parent seed, and the arm must beat it on the continuous score. The data-only arms (M3, the denial twins, and M6, the hard negatives) are both patch candidates. The input-format change (M5, turn-tagged input) and the new-head arm (M4, evidence-turn head) are not. Changing the input shifts the representation that the checkpoint learned, and a new head has no trained weights to start from. Both therefore need full retrains. The two-stage M14 needs a full retrain as well, because its protocol keeps the unchanged r3n Bangla recipe after the English stage. A patch version of M14 would be a different protocol and would need its own name.

The failed r3n-s2 run sets three rules for the budget. The log for seed 0's GPU shows a line reading `stopped: CUDA out of memory`, with **5.43 GiB reserved but unallocated** out of 14.56 GiB, which is the signature of allocator fragmentation ([train-gpu0.log, line 107](C:/Users/User/Downloads/realtime rash/runs/kaggle-laya-r3n/train-gpu0.log)). The log does not say which process printed that line. Seed 2 then started, reached step 3,500 of 3,530 in epoch 2, and ended with `JOB FAILED` and no traceback (lines 179 to 180), losing about 80 minutes of GPU time. The root cause is therefore unresolved. The fixes are cheap: set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and call `torch.cuda.empty_cache()` before dev evaluation, save a checkpoint and the manifest at the end of each epoch so that a late failure keeps the model, and grep every log for `stopped:` and `JOB FAILED` before the next job starts. Batch size stays at 8, because the peak already reached 13 GiB. The budget must also carry one failed full retrain (1.45 GPU-hours) in its reserve.

## Three tiers: 12 hours core, 18 extended, 30 only when gated

The table below gives the GPU-hours, Azure cost and engineer-days for each step. GPU-hours are single-T4 job-hours. If Kaggle bills every GPU of a 2-GPU session, a single-GPU job with its partner idle costs twice as much, so jobs should run in pairs. That billing rule is unverified.

| Step | Type | Tier | GPU-h | Azure | Eng-days |
|---|---|---|---|---|---|
| Phase 0: cached-row score and MDE, error-margin curve, audit counts, token histogram, r3n-s0 reload check | zero, dev only | Core | 0.2 | $0 | 1.5 |
| M1 overlapping windows, 2 seeds, dev only | zero | Core | 0.3 | $0 | 1.5 |
| M2 single 8k pass, 2 seeds | zero | Core | 0.5 | $0 | 0.5 |
| Sub-state (idea 3) and head-tail (idea 4), dev A and B, 1 seed | zero | Core | 0.3 | $0 | 1.75 |
| Weight soup r3 plus r3n, dev A interpolation check first | zero | Core | 0.1 | $0 | 0.5 |
| M10 absent-logit bias on cached rows | zero | Core | 0 | $0 | 0.2 |
| Warm-start control, replay only, 2 seeds | patch | Core | 0.7 | $0 | 0.5 |
| M3 denial twins, 2 seeds | patch | Core | 0.7 | $2 to 5 | 1.5 |
| M6 hard negatives for invented presents, 2 seeds | patch | Core | 0.7 | $8 to 14 | 1.0 |
| M5 turn-tagged input, 1 seed (against existing r3n seeds 0 and 1) | full | Core | 1.45 | $0 | 1.75 |
| M14 English symptom-status stage (about 0.4) plus full r3n Bangla recipe, 1 seed | full, two-stage | Core | 1.85 | $2 to 5 | 2.5 |
| Phase 3: best patch arms combined, 3 seeds | patch | Core | 1.05 | $0 | 1.5 |
| One full retrain of the final recipe from base, to show the patch is not a warm-start artifact | full | Core | 1.45 | $0 | 0.3 |
| **Core planned** | | | **9.3** | **$12 to 24** | **15.0** |
| Reserve: one failed full retrain plus patch repeats | | | 2.7 | | |
| **Core ceiling** | | | **12.0** | | |
| M4 evidence-turn head, 1 seed, only if M3 or M5 shows a denial-link gain | full | Extended | 1.45 | $2 to 4 | 4.0 |
| Second seed of the one full-retrain arm that passes with the larger effect | full | Extended | 1.85 | $0 | 0.5 |
| Two more patch seeds for the final candidate | patch | Extended | 0.7 | $0 | 0.3 |
| Combined head or input arm with the best patch, only if M4 or M5 passes | full | Extended | 1.45 | $0 | 1.0 |
| **Extended planned** | | | **14.75** | **$14 to 28** | **20.8** |
| Reserve | | | 3.25 | | |
| **Extended ceiling** | | | **18.0** | | |
| M11 label-attention head over the 8k call, 1 seed, only if M2 gains on dev-B long calls | full | Ceiling | 8.0 | $0 | 3.5 |
| M7 concatenated calls, 2 seeds, only if M1 shows truncation matters (patch at 0.7 if its gate passes) | full | Ceiling | 2.9 | $0 | 1.0 |
| **Ceiling planned** | | | **25.65** | | **25.3** |
| Reserve | | | 4.35 | | |
| **Ceiling** | | | **30.0** | | |

The 12-hour core plan spends 9.3 GPU-hours on planned runs and keeps 2.7 in reserve, which covers one failed full retrain and a couple of patch repeats. If the PI wants more headroom, the 1.45-GPU-hour full retrain of the final recipe (the last core row) can be dropped to create a 1.45-hour reserve, at the cost of the control described above. Core uses about 15 engineer-days, and the largest item is M14 at 2.5 days, not the evidence-turn head.

Each step above 12 hours buys something different. The 12-to-18-hour band buys confidence rather than new arms: second seeds for the arm that passes, the evidence-turn head (M4) if the denial-link arms show a gain, and room for failures. Paired seeds matter here, because two r3n seeds differ by about 2 absent cells, or roughly 0.015 macro-F1, and a single seed cannot separate an effect of that size. The 18-to-30-hour band buys two large arms, and the evidence for both is thin on test. M11, the label-attention head over the full 8k call, costs about 8 GPU-hours and is estimated at +0.02 to +0.04, but that estimate comes mostly from 16 long dev-B calls, and **test has only 5 long calls out of 110**. M7, concatenated calls, is estimated at 0 to +0.01 and applies only if the window check shows truncation matters. The 30-hour ceiling is the whole weekly Kaggle quota, so it should be approved only if the window and sub-state checks show a long-call effect on dev-B, and even then the test gain is likely small.

Several arms are excluded from every tier. M8 (a judge filter on noisy copies, inside noise) and M9 (five full seeds, at 1.45 each) are left out. M12 (focal loss) is estimated at 0.01 or less and costs 1.45 per seed. M13 (distillation from an Azure teacher) would use $7 to 25 of the $52.73 headroom and would copy the teacher's known misses, since the teacher agrees with the synthetic labels only about 87% of the time. The paraphrase ensemble and the denial-focused second question add dev-B multiple comparisons and inherit a warning from the repo's yes/no ablation. Test-time training is rejected because it reads test text before the single read. Parameter-efficient methods (LoRA, BitFit) save memory, not much time, on a T4 ([LoRA, arXiv 2106.09685](https://arxiv.org/abs/2106.09685)), so they are not used. Data pruning is not funded until a learning-curve result exists, and no curve summary is in the repo.

## Each arm is checked on dev-B before the one test read

Every arm uses the same dev-B gate, applied to the continuous score and not to macro-F1 alone. An arm passes only if mean p(absent) on the 31 gold-absent cells rises against both r3n seeds, AUPRC on absent does not fall, present F1 does not fall by more than 0.01, and invented presents on gold not-discussed cells do not rise by more than 10% above the baseline of 47. The gate is written before any run and recorded in the write-up. Dev-B cannot resolve fewer than about 8 net absent cells in a discrete count, so the continuous score is the primary signal, and it is computed from the cached rows at no GPU cost. Only the final candidate is read on test, once, and the earlier r3n reads are disclosed.

| Step | Estimated test macro-F1 gain (evidence) | Pros | Cons and risks | dev-B check |
|---|---|---|---|---|
| M1 overlapping windows | +0.003 to +0.01 (dev-B +0.01 from repo counts) | No training; tests truncation directly | Max over windows raises invented presents; a window can split a question from its answer | Long-call present recall on 16 calls (47 present cells) must rise; invented presents on long calls must not rise |
| M2 8k single pass | Same ceiling as M1; no accuracy at 8k in any source | One pass, no window logic | Head trained at 1,024 (state budget 768); 2 to 4 times latency on long calls | Same long-call check; if M2 matches M1, M11 is dropped |
| Sub-state extraction (idea 3) | Dev-level +0.01 to +0.02 (low confidence) | Keeps the question next to the answer with no training ([arXiv 2404.16262](https://arxiv.org/abs/2404.16262), abstract, on yes/no answers) | Distribution shift; the lexicon can drop the denials it should keep | Count dropped gold-absent and gold-present cells first; then the continuous score on both seeds |
| Head-tail and max over logits | 0 to +0.01 (present) | Zero training | Invented presents rise with max-pooling | Where dropped gold-present cells sit (counts only) |
| Weight soup of r3 and r3n | -0.01 to +0.01 | One network with one-model inference cost | Needs its own test read under the test-read rule; r3 and r3n differ in noisy copies, so their basins may differ ([arXiv 2203.05482](https://arxiv.org/abs/2203.05482)) | Interpolation loss on dev A first; then dev-B gate |
| M10 absent-logit bias | At most +0.007 (one cell) | Zero cost | Overfits 31 cells; adds false absents | Reject if it moves more than one dev-B cell |
| Warm-start control | Zero by design; it measures the patch effect | Separates extra training from new data | 0.7 GPU-hours | Arms must beat the control on the continuous score |
| M3 denial twins (patch) | +0.01 to +0.02 (absent F1 +0.03 to +0.07) from counterfactual augmentation in NLI and sentiment ([arXiv 1909.12434](https://arxiv.org/abs/1909.12434), abstract) | Targets absent directly; patchable; $2 to 5 | Twins share context with their source call; no Bangla or clinical result | Full gate; twin pairs are built from training items only |
| M6 hard negatives (patch) | +0.01 (invented presents on gold not-discussed; about 3 of 8 sampled false presents were lexical) | Targets precision, reported separately from absent | Style collapse; round 2 of the repo lost recall this way; $8 to 14, the largest Azure item | Invented presents fall by 10% or more with recall unchanged |
| M5 turn-tagged input (full) | +0.01 to +0.03 (low confidence; speaker-aware dialogue extraction, [SAFE, EMNLP 2022](https://aclanthology.org/2022.emnlp-main.315.pdf)) | Puts each question next to the answer it needs | Input change means a full retrain; extra tokens push long calls into truncation; mis-pairs in overlapping turns | Full gate on both seeds against r3n seeds 0 and 1 |
| M14 English symptom-status stage (two-stage, full) | 0 to +0.01 (low confidence; may be negative) | Adds non-Bangla denial examples; 1.9k public dialogues, MTS-Dialog and ACI-Bench | The English skill may not transfer to Bangla; the labeller (gpt-4.1-mini) also produced the test answer key; licences unconfirmed | Full gate; disclose the labeller overlap; drop the arm if it fails |
| M4 evidence-turn head (full, extended only) | +0.003 to +0.013 macro (absent +0.01 to +0.04), from rationale supervision ([arXiv 2305.02301](https://arxiv.org/abs/2305.02301)) | Makes the question-to-answer link an explicit target | Largest code change (4 engineer-days); new head means a full retrain; learns the generator's index habits | Full gate, run only after an M3 or M5 denial-link gain |
| M11 8k label-attention head (ceiling only) | +0.02 to +0.04 on dev-B long calls (base-note estimate); test effect small (5 long calls) | Gives one vector per finding over the full call, per label-wise attention ([arXiv 2007.06351](https://arxiv.org/pdf/2007.06351)) | 8 GPU-hours; untested on transcripts | Long-call gain on dev-B only; the test gain is reported as its own small number |
| M7 concatenated calls (ceiling only) | 0 to +0.01 | Adds long examples without a new head | Unnatural joins; merged-label rule needed | Runs only if window checks show truncation matters |

The Azure spend in the core plan is $12 to 24, and the extended plan adds M4 at $2 to 4. The headroom in the cost file is $52.73 of $70, so either plan leaves at least $25 for repeat generation. That headroom is itself disputed (see section 5), so the PI should confirm it before any generation starts.

## Gains plausibly reach 0.88, and 0.906 needs routing

The projection is a judgment, not a sum. Adding the lower ends of the arm estimates in the table (M1, M3, M5, the patch-seed effect, and a -0.01 soup) gives about **+0.02**, so 0.85 is the lower end of the core band. Adding the upper ends gives about +0.13, which would exceed 0.90. The earlier report stated that the sum reaches 0.90 only if every arm lands at its upper estimate, and that arithmetic is wrong: the upper-end sum is well above 0.90. Overlap between arms is unmeasured, so the honest band is **0.84 to 0.87 for core** and **0.85 to 0.88 for extended**. The ceiling tier adds evidence on dev-B and little test movement. Reaching 0.906 with Laya alone would need every arm to reach its upper estimate, and no source gives that result. The routing cascade is the only route to Jev's score. It sends low-margin calls to Jev through OpenRouter, costs about **$0.16 per 1,000 calls** (measured over 110 calls in the paper), and is reported as a separate hybrid. Its error-margin curve can be computed for free from the cached dev rows, but the notes do not show that margin ranks the errors well, and the errors are confident.

The table below separates what was measured from what is estimated or unverified.

| Item | Status | Basis |
|---|---|---|
| r3n-s0 and s1 training 4,813 s and 4,543 s; full run 82 to 87 min wall-clock (1.45 GPU-h) | Measured | Manifests and log timestamps |
| Bench 5.3 min per model; kernel setup 230 s | Measured | Bench and stream logs |
| Template item about 23 ms per epoch; LLM-written item about 61 ms | Derived estimate | Subtraction across runs with different seeds and kernel days |
| Patch cost 0.35 GPU-h; M14 English stage about 0.4 GPU-h | Estimate | Step counts times measured per-item time |
| All arm gains (macro-F1) | Estimate | Abstracts, snippets and the repo's own counts |
| Long-call counts: 16 of 115 on dev-B, 5 of 110 on test | Measured | Repo counts |
| Jev cost $0.16 per 1,000 calls | Measured on 110 calls | Paper |
| r3n test 0.833, Jev test 0.906 | Measured (given) | Prior results |
| Kaggle weekly quota about 30 GPU-hours | Unverified; third-party source | Fastero guide, [Kaggle GPU 2026](https://fastero.com/blog/kaggle-gpu) |
| Whether a 2-GPU session bills double | Unverified | Not found in the repo or the notes |
| Session length 9 or 12 hours | Unverified; sources conflict | Kaggle tips page and third-party guides |
| Queue waits of about 4 hours | Reported in the issue document, not measured | `docs/issues/issue1_data_and_final_eval.md` |
| Azure headroom $52.73 | Unverified; other notes give about $11 and a $30 code cap | Cost file and PLAN_V2 disagree |
| mmBERT 22 layers | Source-stated, not checked in the repo | [mmBERT, arXiv 2509.06888](https://arxiv.org/abs/2509.06888) |

The paper's figure of 2.60 T4 GPU-hours for two seeds counts training time only. The per-run figure in this plan includes bench and setup, so the paper should state both. The earlier report's Azure and training figures also conflict in several places, and they must be settled before the budget is quoted.

The PI must decide the following before any run starts.

| # | Decision | Recommendation |
|---|---|---|
| D1 | Approve the 12-hour core plan now, with the 18-hour extended plan gated on core results | Approve core; extended after the core gate |
| D2 | Do not approve 30 hours now | Decline for now; revisit only if long-call dev-B gains appear |
| D3 | Confirm how Kaggle bills a 2-GPU session and the weekly quota on the account usage page | Check the meter before the first patch; run jobs in pairs |
| D4 | Which Azure cap binds ($70, $30 code default, or about $11 in PLAN_V2) | Confirm $70, and approve about $30 for the core generation |
| D5 | Approve the M6 generation spend ($8 to 14) and the M14 labeller, which also produced the test answer key | Approve with the overlap disclosed in the paper |
| D6 | Confirm the MTS-Dialog and ACI-Bench licences before download (CC BY 4.0 is stated in the notes but unchecked) | Confirm; download only, no purchase |
| D7 | Accept warm-start patches with replay as Laya variants under the single-model rule | Approve, with the control and the full retrain of the final recipe |
| D8 | Test-read policy: one logged read for the final candidate, after dev-B selection | Approve; no test reads for arms |
| D9 | Pre-register the dev-B gate and the patch learning rate before any run | Approve the gate in section 4 |
| D10 | Include M4 (4 engineer-days, the largest code change) in the extended tier | Include only if M3 or M5 shows a denial-link gain |
| D11 | Route low-margin calls to Jev as a separate hybrid system | Approve only after the de-identification status of the 354 calls is confirmed |

Two items need no PI decision but must be fixed before quoting numbers: the paper's GPU-hour figure, and the earlier report's sign and arithmetic errors (the Jev-versus-Laya interval sign and the 0.90 threshold).

## Conclusion

The budget finding changes what the team can run, not what it should expect. With the measured run cost of 1.45 GPU-hours, the earlier plan's full-retrain core falls to a feasible 9.3 GPU-hours once most arms become warm-start patches and only the head and input changes keep full retrains. The gains themselves remain estimates in a band of **0.84 to 0.88**, and dev-B cannot resolve most of them without paired seeds. The expensive ceiling tier buys evidence on long calls that the test set barely samples, so it should not be approved by default.

The most useful next step is free. Phase zero settles whether the absent misses are label errors or model errors, and it runs on cached rows and a Kaggle token histogram at 0.2 GPU-hours. The M1 and M2 windows and the patch control follow, and only then does the team spend the Azure credit and the full-retrain hours. The 0.906 score stays out of reach for Laya alone on the current evidence, so the paper should report Laya variants, the routed hybrid, and the minimum detectable effect next to every claim.
