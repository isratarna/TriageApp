# Measured cost of one Laya fine-tune run, and how to cut it

Scope: repo evidence only. No training, inference or Kaggle job was run, and no Bash command was used (a hook blocked Bash; file tools only). No real-call text is quoted. Items marked **measured** come from a log, manifest or file in the repo. Items marked **derived** are arithmetic on measured values. Items marked **estimate** are guesses that need a run to confirm.

## 1. Bottom line

- One r3n-size run (56,472 items, 2 epochs, one Tesla T4) takes **about 76 to 80 minutes of training and about 82 to 87 minutes of GPU wall-clock including the four bench sets** (measured). That is **about 1.4 GPU-hours per run**, not the 3 to 4 GPU-hours the plan assumed.
- At that rate a full retrain of every arm does not fit in 12 GPU-hours. The core plan in `reports/Laya accuracy improvement costed plan.md` (about 19 GPU-hours for phases 1 to 3 at full retrains, derived) is still over budget. It fits only if most arms are **warm-started patches** on the existing r3n checkpoints (estimate, section 5).
- About **two thirds of r3n training time goes to the 24,523 LLM-written and noisy-copy items**, which are 43% of items. Each of those items costs about 2 to 3 times a template item (derived from timings, section 2).
- Speedups already in the code: fp16 autocast, length-bucketed dynamic padding, one job per T4. There is little left to gain there. The real savings are in what is trained (items, epochs) and in warm starts.
- The r3n checkpoints are not in the repo, but they are on Kaggle as dataset `aalveeaarham2003/laya-r3n` (`r3n-s0.zip`, `r3n-s1.zip`). The per-cell probability rows for dev sets are in the repo, so dev-only analyses need no GPU.

## 2. What the real runs took

### 2.1 Run table (measured unless marked)

| Run | Kernel / GPU | Items train / dev | Epochs | Train time (training_manifest.json `train_seconds`) | Job wall-clock (log timestamps) | Result |
|---|---|---|---|---|---|---|
| r3n-s0 | `runs/kaggle-laya-r3n`, GPU 0, Tesla T4 15,360 MiB | 56,472 / 4,139 | 2 | 4,813.2 s (80.2 min) | started 22:03:31 UTC, bench finished about 23:30 (derived) = about 87 min | trained, benched |
| r3n-s1 | same kernel, GPU 1 | 56,472 / 4,139 | 2 | 4,542.6 s (75.7 min) | started 22:03:31, probe bench started 23:24:52, so about 82 min | trained, benched |
| r3n-s2 | same kernel, GPU 0 (queued after s0) | 56,472 | 2 | not in manifest | started 23:30:12; log reaches step 3,500 of 3,530 then `JOB FAILED: r3n-s2`; no manifest | **failed**, about 80 min of GPU 0 lost |
| r3 (seed 1) | `runs/kaggle-laya-r3` (GPU not verified for this seed; the GPU 0 log started 22:03:49) | 40,153 / 4,139 | 2 | 2,781 s (46.4 min; epochs 1,391.9 + 1,388.9 s) | see GPU 0 log, about 22:04 start | trained |
| curve-n0 (seed 0) | `runs/kaggle-laya-curve` | 31,949 / 3,206 | 2 | 1,629.3 s (27.2 min) | not logged | trained |
| curve-n250 (seed 0) | same | 33,338 / 3,618 | 2 | 2,072.2 s | not logged | trained |

GPU model is Tesla T4 (15,360 MiB) in every kernel log checked (`laya-r3n.log`, `laya-curve.log`, `laya-r3.log`, `laya-recipe.log`, `laya-round2.log`). No P100 was seen in these runs.

### 2.2 Settings (measured from manifests and the `BASE` string in `experiments/kaggle_finetune.py`)

- Base: `convaiinnovations/laya`, subfolder `multilingual`, 321.9M parameters.
- `--rl-weight 0` (cross-entropy only), `--amp` (fp16 autocast with GradScaler on the T4, because compute capability is 7.5; `src/triage/finetune.py` ~L270), micro-batch `--batch 8`, `--grad-accum 4` (effective batch 32).
- Steps: 1,765 optimizer steps per epoch at 56,472 items, so 3,530 for 2 epochs (log: `step 3500/3530`).
- LR: encoder 2.5e-5, head 1e-4 (manifest). Cosine schedule with 5% warm-up.
- `max_len` 1,024, `head_max_len` 256, so the state window is about 768 tokens (`src/triage/adapters.py` L67-68; `docs/paper/paper.html` L95-96 says the same).
- Epochs: 2 in every r3n, r3 and curve manifest read. In each one the best epoch by dev NLL was the last (r3n-s0 best_epoch 2; r3 best_epoch 2).

### 2.3 Per-epoch and per-step timings (measured)

- r3n-s0 epoch seconds: 2,242.1 and 2,231.2. Step time 0.28 to 0.31 s per micro-batch of 8.
- r3n-s1: `train_seconds` 4,542.6, so about 2,270 s per epoch.
- r3 seed 1 epochs: 1,391.9 and 1,388.9 s, step time 0.21 to 0.24 s.
- curve-n0: step time 0.16 to 0.17 s, epoch seconds 740.8 and 738.0.

Derived: per-epoch dev evaluation is about 2 minutes. Epoch seconds minus (micro-batches per epoch times step time) gives about 124 s for r3n epoch 1 and about 113 s for epoch 2. Dev evaluation runs in **fp32** because `evaluate_items` (`finetune.py` L220) has no autocast. After training, `run()` evaluates dev twice more (raw, then calibrated, L440-442). So roughly 4 dev passes, about 4 to 8 minutes per run, are spent on evaluation.

### 2.4 Bench time per model (measured from `train-gpu*.log` date lines, r3n)

- real-dev-b: about 108 s including model load.
- real-dev-a: about 90 s.
- gen-dev: about 85 s.
- probe: about 31 s.
- Total for four sets, one condition, two readers: **about 5.3 min** per model.

### 2.5 Setup and queue

- Kernel setup before the first job starts (pip install, uninstall torchvision, nvidia-smi): about 230 s (measured from the stream-log time stamps).
- Queue waits: "four hours in the queue" for the r3n run (`docs/issues/issue1_data_and_final_eval.md` L79; `docs/paper_draft.md` L413). These are wall-clock, not GPU, costs.

### 2.6 Doc claims that do not match the measurements

- `docs/finetune_laya.md` table says 1 to 2 h for "3 epochs (~32k items)" on a T4. Measured: 27 min for 2 epochs on 31,949 items (curve-n0). The table is stale.
- `docs/issues/issue2_learning_curve.md` L59 says the template set is "31,949 calls". It is **31,949 items** (typed questions) built from **6,000 template calls** (`data/synth/train.jsonl` has 6,000 lines; `finetune.py` L434 logs `items: train 31949`). The paper's "2.60 T4 GPU-hours for its two finished seeds (76 to 80 min each)" (`docs/paper/paper.html` L535) is the r3n **training** time only. It leaves out bench and setup.

## 3. Where the time goes

### 3.1 Item counts (measured from files)

| Source | Train calls | Train items | Notes |
|---|---|---|---|
| Template (`data/synth/train.jsonl`) | 6,000 | 31,949 | 5.3 items per call |
| `pool.jsonl` (LLM-written) | 727 | (in r3 and r3n) | 800 lines, 73 dev |
| `pool_v2.jsonl` | 179 | (in r3 and r3n) | |
| `pool_v3.jsonl` | 554 | (in r3 and r3n) | |
| `pool_noisy.jsonl` (noisy ASR copies of the above) | 2,920 | (r3n only) | 2 copies per call |
| **r3n total** | **10,380** | **56,472** | 5.4 items per call |
| r3 total | 7,460 | 40,153 | |

Derived: the r3 extras are 8,204 items; the noisy copies are 16,319 items. So the extra items in r3n are 24,523, which is 43% of r3n items.

### 3.2 Items are per question, and the call text is repeated

- `questions_for_call` (`finetune.py` L68-110) produces one item per (finding, state) question. For a plain-format call that is the stated findings plus `nd_per_call=4` not-discussed findings, so about 5 items per call. Smart-format calls produce the findings the smart reader would ask plus two extras.
- Each item is a **separate encoder forward** on `state + question` (`build_sequence`, L120). The question is inside the same input, so the call's transcript is encoded about 5.4 times per call per epoch. It cannot be shared across questions without changing the architecture.
- Items with `rl_weight 0` do no extra forwards. The RLCD term only reuses the logits, so turning it on would add small head-side cost, not encoder passes (estimate; not timed).

### 3.3 Padding

- Dynamic padding is already in use. `_batches(..., by_length=True)` (L206-217) sorts items by length inside shuffled chunks of 50 batches, and collate pads only to the batch maximum (L132-150). Padding waste is therefore already small.
- Token lengths are not measured anywhere in the repo. The only length facts are the 768-token state budget and that 24 of the 344 checked real calls exceed it (paper_draft L263). Synthetic and LLM-written token lengths: **not measured** (gap).

### 3.4 Per-item cost differs by source (derived)

Assuming the same T4, batch and code (all true per the logs):

- **Template items:** curve-n0 epoch 741 s for 31,949 items gives about 23 ms per item per epoch (estimate: this includes its own dev eval, roughly 60 s).
- **r3n epoch 2,242 s minus curve-n0 epoch 741 s** = 1,501 s for 24,523 extra items. That is about **61 ms per extra item**, so 2.7 times a template item.
- **r3 epoch 1,392 s minus curve-n0 741 s** = 651 s for 8,204 pool items, about 79 ms per item. Taking that away from the r3n extra time leaves about 850 s for the 16,319 noisy items, about 52 ms per item.

These are subtractions across runs with different seeds and kernel days, so treat them as estimates. The likely cause is that LLM-written and noisy calls are longer, so their padded batches are longer. Token counts would confirm this (gap, section 6).

Share of r3n epoch time (derived from the subtractions above, estimate): template items (including their dev eval) about 33%, pool items about 29%, noisy copies about 38%.

### 3.5 Why the GPU is slow here

- Micro-batch 8 at up to 1,024 tokens on a 322M model keeps the T4 far from saturated per call. The OOM below suggests that a bigger micro-batch is risky.
- r3n-s2 failed with `CUDA out of memory ... Tried to allocate 1.88 GiB ... 13.04 GiB in use` (of 14.56 GiB) in `runs/kaggle-laya-r3n/train-gpu0.log` L107. The line sits before the s2 `items:` line, and training continued to step 3,500, so the exact point of failure is **unresolved**. The paper says "no error logged" (`docs/HANDOFF_PAPER.md`). Memory headroom is small, which matters for any change to batch size or evaluation.

## 4. Cost per run and per plan (derived)

| Item | GPU-hours (estimate, one T4) |
|---|---|
| r3n full run (train + bench + share of setup) | 1.4 to 1.5 (measured wall-clock 82 to 87 min) |
| r3 full run | about 1.0 (train 46 min + bench + setup; estimate) |
| curve-n0 full run | about 0.5 (estimate; larger bench in its job file) |
| Dev-only inference re-run of one model on four dev sets | about 0.1 (5.3 min measured) |
| Warm-start patch, 1 epoch over about 6,000 items plus bench | about 0.2 (estimate: 6,000 items times about 40 ms, plus eval, load and bench) |

Re-costing the plan's core phases at measured rates (estimate):

- Phase 1 (M1, M2 on two seeds, dev sets only): about 0.3 GPU-h. The plan says 0.5, which is fine.
- Phase 2 (5 arms, 2 seeds each, full retrains of r3n size): 10 runs times 1.45 = **about 14.5 GPU-h**. The plan says 37, which overstates it. It still does not fit with phase 3.
- Phase 3 (3 seeds, combined): **about 4.4 GPU-h** full retrain.
- Full-retrain core total: **about 19 GPU-h** (over 12).
- With warm-start patches for phase 2 (10 runs at 0.2) plus two warm-start controls with no new data (0.4): about 2.4 GPU-h. Phase 3 as patches: about 0.6 to 1.0. Adding one full retrain of the final candidate (about 1.5): core total **about 4.5 to 5 GPU-h**, which leaves room for one failed or repeated job.

Caveat on the budget: whether Kaggle bills a 2-GPU kernel as 1 or 2 GPU-hours per session hour is **not verified** in the repo. The r3n GPU 1 worker ran about 1.4 hours (22:03 to about 23:25 UTC); the GPU 0 worker ran longer (s0 plus the failed s2), and its end time is not logged. This must be checked against the Kaggle quota page before the 12-hour figure is quoted.

## 5. Speedups, ranked by estimated saving per run

Each saving is an estimate of GPU-time per full r3n-size run. None has been run. "Risk" is what could make the result invalid under the dev-B rule.

| # | Change | Where in the code | Est. saving per run | Risk and gate |
|---|---|---|---|---|
| 1 | **Warm-start patch.** Start from exported r3n-s0 (or s1) and train 1 epoch on new items plus a replay sample. Cost falls from 1.45 to about 0.2 GPU-h (6 to 8 times). | `pretrained_base` (L181-201) already reads an exported directory (`rl_agent_config.json`, `model.safetensors`, `encoder/`, `tokenizer/`), so `--base <r3n dir>` should load. **Needs a flag** to skip template calls: `run()` only slices with `--train-limit` (L420-421), and `if train_limit:` treats 0 as "no limit". | 1.2 to 1.3 GPU-h | Forgetting. Use replay. Needs a warm-start control with no new data, so the arm's gain is not just extra training. Arms that add a head (M4) cannot warm-start without a new head. Arms that change input format (M5) are poor warm-start candidates. |
| 2 | **One noisy copy, not two** (or subsample noisy copies by half). | Data-level: `data/train_bn/pool_noisy.jsonl` has 2,920 train rows (2 copies). | 0.2 to 0.3 (about 8,000 items times 2 epochs times about 52 ms; estimate) | r3n's gain was noise robustness (0.008 loss under ASR noise vs 0.031 for r3, `docs/issues/issue1_data_and_final_eval.md` L92-95). Reducing copies may give back part of that. Gate on the ASR-condition dev score. |
| 3 | **Subsample template calls** (for example 50%). | `run()` `train_limit`, or an extra-subsample flag. | about 0.2 (about 16,000 items times 2 times 23 ms; estimate) | The repo has curve results (`runs/kaggle-laya-curve/`) but **no summary or saturation analysis**. Issue 2 says do not claim the curve has flattened. Do not use this without reading those curve numbers first. |
| 4 | **Cut "not discussed" questions** from 4 to 2 per call (`nd_per_call`). Items per call fall from about 5.3 to about 3.3. | `questions_for_call` `nd_per_call` (L68); the default is set in the function signature. | about 0.15 for template items (estimate); more if applied to noisy and pool items | Changes the label mix the head is trained on, which can shift calibration and the not-discussed precision that the plan targets. Gate on dev-B. |
| 5 | **Eval under autocast, and reuse logits** for the raw and calibrated passes. | `evaluate_items` (L220-238) has no autocast. `run()` L440-442 does two dev passes. | about 0.05 (3 to 5 min; estimate) | None in principle. Check that fp16 eval does not change dev NLL in a measurable way (it should not change ranking). |
| 6 | **Freeze the bottom half of the encoder** (`requires_grad=False`, backward skipped). | `train()` optimiser groups (L274-276). Layer count of mmBERT-base is **not in the repo** (check `encoder/config.json` on Kaggle). | 0.2 to 0.4 (estimate: backward is about two thirds of step time, so freezing half the layers saves roughly a third; untested) | Changes what the model can adapt. Must be an arm with its own dev-B gate. |
| 7 | **Expandable CUDA allocator** (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) and `torch.cuda.empty_cache()` before dev eval. | Kaggle job environment and `train()`. | 0 GPU-h, but avoids losing a whole run (about 80 min as with r3n-s2) | The OOM cause is unresolved. This is a safety change, not a speed change. |
| 8 | **Larger micro-batch** (16 with grad-accum 2, same effective batch 32). | Job args (`--batch 16 --grad-accum 2`). | about 0.1 to 0.2 (estimate; per-item time could fall 10 to 20%) | Memory: batch 8 already reached 13 GiB of 14.56 GiB. Test on one short run first. Not recommended without that test. |
| 9 | **One epoch instead of two.** | `--epochs 1`. | about 0.7 | r3n-s0 dev NLL was 0.102 after epoch 1 and 0.082 after epoch 2 under the 2-epoch schedule. A 1-epoch run with its own cosine schedule is untested. Use only as a screen, if at all. |
| 10 | **Early stopping on gen-dev.** | Not needed. | about 0 | The best epoch was the last one in every manifest read (r3, r3n, curve-n0). |
| 11 | **Two seeds at once on the 2 GPUs.** | Already done: `kaggle_finetune.py` L78-85 runs one worker per GPU. | 0 extra | Two seeds on one T4 would share memory and likely OOM. |
| 12 | **Length bucketing and dynamic padding.** | Already done: `_batches(by_length=True)`, L206-217. | 0 | No gain left unless token lengths show a long tail that a smaller chunk size could cut (not measured). |
| 13 | **fp16 AMP.** | Already on (`--amp`). | 0 | No gain left. |

The best combination for the budget is **#1 (warm start) with #5 and #7**, plus **#2 or #3 only after a curve or ASR-gate result** that justifies them.

## 6. Checkpoints, caches and what can be reused

### 6.1 Checkpoints

- **In the repo:** only `training_manifest.json` and `MODEL_CARD.md` per model (`runs/kaggle-laya-r3n/models/r3n-s0/`, `r3n-s1/`), and `results.zip` with logs. No weights. Model files are kept out of git (`issue2` rule 4).
- **On Kaggle:** `aalveeaarham2003/laya-r3n` holds `r3n-s0.zip` and `r3n-s1.zip`. `experiments/kaggle_jobs/issue1_r3n_posthoc.json` loads them with `"sources": ["aalveeaarham2003/laya-r3n"]` and `"from": "r3n-s0.zip"`. The seed-2 checkpoint was never written.
- **r3 final:** `runs/kaggle-laya-final-r3` has its benches and `r3-s*` manifests in the repo. Its Kaggle dataset name and weights location are **not found** in the repo (gap).
- The job-file `"from"` mechanism (`kaggle_finetune.py` L56-61) already unzips a model from an attached dataset, so a warm-start job needs only a job file, plus the `--base` or flag change in section 5 #1.

### 6.2 Dev probability rows (inference-only checks are free)

- `runs/kaggle-laya-r3n/runs/bench/r3n-s0--{real-dev-a,real-dev-b,gen-dev,probe}/rows.jsonl` and the same for `r3n-s1`. Each row has `reader`, `condition`, `case`, `cluster`, `set`, `variant`, `tags`, `finding`, `y` (gold) and `p` (probability). Only the `clean` condition is present for these dev sets.
- Those rows are enough for the plan's phase-0 continuous score (mean p(absent) on gold-absent cells, AUPRC on absent) and for the error-versus-margin curve for H1. No GPU is needed.
- `runs/scratch-r3n/` **does not exist** in the repo. The rows are in `runs/kaggle-laya-r3n/runs/bench/` instead.
- Rows for the r3n test read exist only from the post-hoc job (`kaggle-r3n-posthoc`). Do not re-read the test split.
- Caution: `rows.jsonl` on the real dev sets contains case-level text fields. Only key names were read for this note. Do not copy values into notes.

### 6.3 Window tests (M1, M2) do need a GPU

Changing the window or length changes the probabilities, so the cached rows cannot answer them. Re-inference of two seeds on dev-A, dev-B and gen-dev is about 0.3 GPU-h (estimate from the measured 85 to 108 s per bench set).

## 7. Recommended re-costing for the PI's 12 GPU-hour budget

1. Keep phase 0 (no GPU, or about 0.1 GPU-h for an inference check).
2. Phase 1 (M1, M2, two seeds): about 0.3 GPU-h.
3. Phase 2 as warm-start patches from r3n-s0 and r3n-s1, with a warm-start control: about 2.5 GPU-h. Full retrain only for arms that change the head (M4) or the input format (M5); about 1.45 GPU-h each.
4. Phase 3: best arms, three seeds as patches (about 0.6 to 1.0 GPU-h), with one full retrain of the final candidate for the record (about 1.5 GPU-h).
5. Reserve about 3 GPU-h for one failed run, a repeat, and the final test read.

Planned runs total about 4.5 to 5 GPU-h. With the 3 GPU-h reserve, the total is about 8 GPU-h, inside the 12 GPU-h budget. Without warm starts the same plan is about 19 GPU-h and does not fit.

## 8. Gaps and what to measure next (each cheap)

1. **Token lengths** per source (template, pool, noisy), counted with the Laya tokenizer on CPU. This tests the per-item cost explanation in section 3.4. It does not train.
2. **Curve summary** for `runs/kaggle-laya-curve/` (n0, n250, n500, nall, three seeds). Needed before any template subsampling (#3).
3. **Confirm the r3n-s2 failure point** from the full Kaggle kernel log (not in the repo), including whether the OOM came from evaluation or from training.
4. **Kaggle quota accounting** for a 2-GPU kernel (per GPU-hour or per session-hour).
5. **mmBERT layer count** from `encoder/config.json` (needed for #6).
6. **Warm-start check** on the existing r3n-s0 checkpoint: one short run (about 0.2 GPU-h) to confirm that `--base <exported r3n dir>` loads with no warning and reproduces the saved dev NLL.

## 9. Sources (repo paths)

- Runs and logs: `runs/kaggle-laya-r3n/{train-gpu0.log,train-gpu1.log,laya-r3n.log,models/*/training_manifest.json,jobs.json}`, `runs/kaggle-laya-r3/`, `runs/kaggle-laya-curve/results/models/curve-n*/training_manifest.json`, `runs/kaggle-laya-r3n/runs/bench/`.
- Code: `src/triage/finetune.py` (items L59-129; collate L132-150; batching L206-217; evaluate L220-238; train L262-334; run L404-463), `experiments/kaggle_finetune.py` (BASE L22; one worker per GPU L78-85; `from` L56-61), `src/triage/adapters.py` (L67-68).
- Job files: `experiments/kaggle_jobs/issue1_r3n.json`, `issue1_r3n_posthoc.json`, `issue2_curve.json`, `issue1_r3.json`; `experiments/kaggle_jobs/README.md`.
- Docs: `docs/finetune_laya.md` (L49-53, stale table), `docs/issues/issue2_learning_curve.md` (L59, item-versus-call wording), `docs/issues/issue1_data_and_final_eval.md` (L78-99), `docs/paper_draft.md` (L413-415), `docs/paper/paper.html` (L535), `docs/decisions.md` (L284-293, fp16 choice), `docs/HANDOFF_PAPER.md`.
- Data counts: `data/synth/train.jsonl` (6,000 lines), `data/train_bn/*.jsonl` (see section 3.1).
