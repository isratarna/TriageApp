# Training-recipe and objective changes for Laya: costed plan (Dec 2026)

Scope: changes to the training recipe or objective, same base model (Laya multilingual, mmBERT-base, 322M) and same or similar data. Data-side changes (new calls, counterfactual twins, evidence-turn generation) are in `research_notes/Improving Laya absent detection/` and `reports/Improving Laya absent detection.md`; they appear here only where they are a training objective.

No real-call text is quoted here. All numbers are counts, scores or prices.

## 0. Starting point (what the code already does)

From `src/triage/finetune.py` (default `train`) and `src/triage/bert_baseline.py`:

- Loss: soft-target cross-entropy over the choice options, with label smoothing 0.03 (`_target`, `smoothing=0.03`). Plus Laya's RLCD proper-scoring term, weight `rl_weight=1.0`, sigma annealed 0.4 to 0.1 over epochs, 4 noise samples.
- Optimiser: AdamW, weight decay 0.01, encoder LR 2.5e-5, head LR 1e-4 (Kaggle `rec-base`). Warmup is 5% of steps, then cosine. Gradient clip 1.0. Batch 8 with grad-accum 4 in the runbook (effective 32). Note `finetune.run` defaults to batch 16, grad-accum 1.
- Epochs: 2 for the base recipe (the runbook default is 3). Model selection: the epoch with the lowest dev NLL. Then one temperature fitted on dev.
- Data seed fixed (`SEED = 20261001`). Training seed varies batch order, dropout and RLCD noise only.
- Data mix: all template calls (31,949 train-grammar calls) plus LLM-written calls. The 1,626 LLM-written calls are pool (800) + pool_v2 (199) + pool_v3 (627), which matches the count. The issue #2/#3 docs still say 800; they predate rounds 2 and 3. Noisy copies (`pool_noisy`, 2,920 lines from 1,460 calls) are in r3n only.
- Smart-format share 0.5 (half the items use the lexicon-gated reader format).

Existing evidence on the recipe (`docs/paper_draft.md` §6.2 to §6.3, `docs/issues/issue3_recipe_sweep.md`):

- Eight single-setting recipes on seed 0, then 3 seeds for the top ones. gen-dev macro-F1 spread is 0.870 to 0.922.
- On real dev-B the recipes do not separate: with the layer 0.777 to 0.787, without it 0.694 to 0.757. The gen-dev winner (`ep3smart03`) is not the real-dev winner (`curve-nall`/base). **Rankings on LLM-written calls did not transfer to real calls.**
- Noisy copies add +0.04 to +0.06 macro-F1 on the synthetic and dev sets (paper §4.5). This is the largest recipe-side effect the project has measured.
- Probability averaging across 3 seeds: plain reader 0.757 against a per-seed mean of 0.714 on dev-B (+0.043). Averaging is already in the pipeline.
- Learning curve (gen-dev, plain reader): 0.634 at 0 generated calls, 0.859 at 250, 0.893 at 500, 0.899 at 727. Most of the gain is in the first 250 calls. Recipe changes compete with a flattening data curve.

Budget facts (as of 2026-12-14):

- Azure LLM spend so far: $17.27 of the $70 cap (`runs/gen/cost.json`). $52.73 left in code. Only the PI raises the cap.
- Jev (OpenRouter): PI cap $1 in total (2026-12-11). Measured in repo: $0.0173 for 110 calls, so about $0.16 per 1,000 calls (paper §7).
- Kaggle free GPU: about 30 GPU-hours per week. Queue waits were observed at about 4 hours (paper §6.3).
- Routing rule (PI, 2026-12-14): all LLM calls on Azure credit; OpenRouter only for Jev. Any teacher other than Jev must be an Azure deployment (llama33, gptoss120). The OpenRouter gpt-oss-120b price below is a proxy only and is not an allowed route.

## 1. Cost and time units used in this note

GPU-hour estimates are not measured on this repo. They are derived as follows: the issue #3 runbook estimates 1 to 2 h for 3 epochs on about 32k items on a T4 (the runbook's estimate, not measured). Base run (2 epochs, about 32k items plus 727 to 1,626 LLM calls): **about 1.5 GPU-h per run (estimate)**. r3n (about 3 times the data, per paper §6.3): **about 3 to 4 GPU-h per run (estimate)**. Calibrate against the `rec-base` and r3n `train-gpu*.log` timings (`s/batch` lines) before budgeting. Each 4-run batch costs about 6 GPU-h at the base size, so the weekly quota fits about 4 to 5 base-size batches including queue time.

Teacher-probability cost per 1,000 calls. Assumptions: one request per call that returns probabilities for all 23 findings (about 400 output tokens). Input is about 2,400 tokens (call text plus instructions). Bangla tokenisation can multiply input by about 3 (assumption, not measured; measure on 20 calls first).

| Teacher | Route | Price used | $ / 1k calls, base | $ / 1k calls, Bangla x3 input | Source of price |
|---|---|---|---|---|---|
| Llama 3.3 70B (`llama33`) | Azure AI Services deployment (allowed) | $0.71 / 1M in, $0.71 / 1M out | about $1.70 | about $4.50 | Aggregator listings, not Microsoft's page (WebSearch, 2026). Confirm on Azure's price page before use |
| gpt-oss-120b (`gptoss120`) | Azure AI Services deployment (allowed) | No Azure price found. Proxy below | about $0.13 (400 out tokens) to about $0.43 (2,000 reasoning tokens) | about $0.20 to $0.50 | Proxy: OpenRouter list $0.03 / 1M in, $0.15 / 1M out (WebSearch). Azure price unknown |
| Jev | OpenRouter (allowed, PI's Jev credit) | Measured in repo | about $0.16 | not applicable | `paper_draft.md` §7: $0.0173 for 110 calls |

Teacher-probability budget against the remaining credit:

- 4,000 calls on Llama 3.3: about $7 base, about $18 Bangla x3. Within the $52.73 left, but it uses about a third of the remaining headroom.
- 4,000 calls on Jev: about $0.64. The PI's $1 Jev cap allows about 6,000 calls at the measured rate, so Jev is not the binding limit; the cap is.
- Generation for a new evidence-turn target (step 4 below), 2,000 calls on Llama 3.3 at 1,000 input and 1,500 output tokens: about $3.6 base, about $6 with Bangla inflation.

Caveat on all $ figures: they are from aggregator listings and assumed token counts. They are estimates, not invoices. The real spend will be logged in `runs/gen/cost.json` when run.

## 2. Ranked list

Effect sizes marked "snippet" or "abstract" were read from search summaries only. The full papers were not opened. Expected gains are on dev-B (31 gold-absent cells, 226 stated labels). Dev-B resolves only about 8 net cells at p < 0.05 (paired exact test, per paper-level diagnosis), so most gains below will be noise on dev-B alone.

### Rank 1: More seeds with probability averaging (2 to 5 seeds)

- **What to change:** Add 2 more training seeds (seeds 3 and 4) of the current final recipe, then average probabilities over 5 seeds. Training seed only (`--seed`); data seed stays fixed.
- **Cost:** 2 extra runs. About 3 GPU-h on base, about 6 to 8 GPU-h if the final recipe is r3n. About $0.
- **Time:** 1 to 2 days of Kaggle wait, about 0.5 engineer-day to collect and compute.
- **Expected gain:** Going from 1 to 3 seeds gave +0.043 on the plain reader (paper §6.2). Diminishing returns: estimate +0.005 to +0.015 macro-F1 from 3 to 5 seeds. Estimate, not from a published effect; based on the paper's own 3-seed result and the usual sqrt-scaling of variance reduction.
- **Pros:** Zero engineering, no new data, no risk of hurting the model.
- **Cons:** Inference is 5 forward passes (the paper says 3 seeds already triple the plain reader's time; 5 seeds is about 5 times). Gain is inside the seed noise on dev-B (about 2 cells). Must be judged on dev-B continuous score (mean p(absent)), not recall.
- **Evidence:** Probability averaging of seeds is the paper's own result. Model soups (Wortsman et al. 2022, arXiv 2203.05482, abstract) report that weight-averaged fine-tunes beat the best single model on most image and some NLP tasks. A soup over seeds trained on different noisy-copy mixes is unchecked (paper and diagnosis note).
- **Risks:** Low. Seed variance may already be small on the template side, so the gain could be near zero.

### Rank 2: Checkpoint averaging, EMA or SWA over the last epochs (no extra runs beyond the seed sweep)

- **What to change:** Keep the last 2 to 3 epoch checkpoints (or an EMA of weights with decay about 0.99 per step) and average them instead of picking the lowest-dev-NLL epoch.
- **Cost:** About 0 extra runs if the save-and-average logic is added to the existing run; otherwise 3 runs of about 1.5 GPU-h (4.5 GPU-h). Engineering: about 0.5 to 1 day (touch `train()` and the export).
- **Expected gain:** Small. With only 2 to 3 epochs, there are few checkpoints to average, and the cosine LR already reaches near-zero at the end. Estimate +0.00 to +0.01. Not measured in this project.
- **Pros:** Cheap. Typically reduces variance of the final model.
- **Cons:** Changes the selection rule that the dev-NLL pick currently uses, so it must be re-run for a fair comparison. Interaction with the temperature fit (fitted on the averaged model).
- **Evidence:** Standard practice (SWA, Izmailov et al. 2018; EMA is common in BERT fine-tuning). No effect size retrieved in this pass (not searched; gap).
- **Risks:** Low. Averaging checkpoints from one run is less diverse than seeds, so the gain is usually below rank 1.

### Rank 3: Knowledge distillation from a teacher's soft labels, on synthetic calls only

- **What to change:** Add a KL term to the existing soft-target cross-entropy: target = (1 - λ) × code label (already smoothed) + λ × teacher probabilities (temperature T = 2 to 4), λ = 0.3 to 0.5, sweep 2 values. Teacher run only on synthetic (template and LLM-written training calls) with the 23 findings and the 3 states. Never on real calls (PI rule; the teacher labels would also be silver labels).
- **Cost:** Teacher labels: about $1.70 to $4.50 per 1,000 calls with Llama 3.3 on Azure (section 1). For the 31,949 template calls, the full set costs about $54 to $145 at Llama rates, which exceeds the remaining budget. So use a subset: 4,000 calls costs about $7 to $18. Then 2 runs × 2 λ values × 3 seeds = 12 runs at about 1.5 GPU-h each = 18 GPU-h, about 3 weeks of quota at 30 h/week minus other work. Realistic reduction: 4 runs (λ fixed, 2 seeds + base) = 6 GPU-h.
- **Time:** 2 to 3 engineer-days (teacher-label job with caching and rate limits, store probabilities per call, loss change, tests).
- **Expected gain:** Uncertain. Published evidence for encoder students: Walmart e-commerce relevance (arXiv 2505.07105, snippet): LLM soft labels distilled into a BERT-base student; the paper reports a gain over the hard-label baseline but the snippet gave no effect size I could confirm. Science-scoring (arXiv 2312.15842, snippet): a student learns from an LLM's probabilities and is much smaller and faster than its fine-tuned teacher, which is a size claim, not an accuracy-over-hard-label claim. Hsieh et al. 2023 (arXiv 2305.02301, abstract): gains from teacher rationales for small models, generative T5, not classification. My estimate for this project: +0.00 to +0.02 macro-F1, with the largest risk being that the teacher is wrong on the same rare absent cells the student misses.
- **Key point for this project:** The synthetic labels are exact by construction (from the generator's case card). A teacher adds information only where it disagrees with the code, which is either teacher error or real ambiguity. On absent cells, the teacher is also miscalibrated (the project's own LLM-label agreement is 0.974 between Llama and gpt-oss but about 0.87 with the original labels, per paper §3 and the diagnosis note). So KD mainly acts as a regulariser, not as new knowledge.
- **Pros:** Reduces overconfidence (the misses are confident, p(N) ≥ 0.93). Costs little with Llama or gpt-oss.
- **Cons:** Teacher cost per call is above Jev's rate. Teacher errors on absent cells would be copied. Needs per-call teacher probabilities at 23 × 3 precision, so output parsing must be strict.
- **Risks:** Medium-high on absent. Judge only on dev-B continuous score for absent and on the three seeds.

### Rank 4: Evidence-turn auxiliary target (multi-task), with generator-emitted indices

- **What to change:** Add a head that predicts the supporting turn index per finding (attention over turn embeddings), loss weight 0.1 to 0.3. Labels come from the generator's own index (the generator knows which turn carries each finding). For LLM-written calls, the index comes from the generator's output plus a deterministic check (the index exists, follows a doctor turn, carries a lexicon cue). Full method is in `research_notes/Improving Laya absent detection/`; this rank covers only the training objective.
- **Cost:** Regeneration of an index for 1,626 LLM-written calls, on Llama 3.3, about $2.80 base or $4.50 with Bangla x3 (assuming 1,000 in and 1,500 out tokens; $1.78 per 1,000 calls). Plus 2 × 3 = 6 runs at about 1.5 GPU-h = 9 GPU-h. For template calls, the index is free (generator-side, no LLM call).
- **Time:** 3 to 5 engineer-days (head, loss, index parsing, checks, tests).
- **Expected gain:** Targets absent, the one class that is far from the others (dev-B absent recall 0.58 to 0.65). Estimate +0.01 to +0.04 absent F1 if it works. No published effect for a 322M encoder on typed extraction from dialogue. Evidence: rationale and multi-task supervision help small models (Hsieh et al. 2023, abstract; generative T5, not classification). Label-wise attention on long clinical notes (LAAT, arXiv 2007.06351, search summary) is related but untested on transcripts.
- **Pros:** Gives the encoder a direct link to the evidence, which the diagnosis says is the likely failure (question to denial link). Index is free for template calls.
- **Cons:** The head may learn the generator's index habits (the notes flag this). Needs a held-out generator style for checking. More code than any other rank.
- **Risks:** Medium. If the index check passes too few LLM cells, the auxiliary loss is trained mostly on template calls.

### Rank 5: Two-stage fine-tune (template first, then realistic only) and curriculum

- **What to change:** Stage 1: current recipe on templates for 1 epoch. Stage 2: 1 epoch on LLM-written calls only (1,626) at a lower LR (for example encoder 1e-5). Alternative curriculum: sort by call length or by smart-share, not by template vs LLM.
- **Cost:** Two-stage: about 1.5 GPU-h stage 1 + 0.3 GPU-h stage 2 per run. 3 seeds plus base = 4 runs = about 7 GPU-h. Engineering: 0.5 to 1 day (add a stage argument; the `--extra-calls` path already exists).
- **Expected gain:** Small to moderate. The learning curve is already flattening (0.893 at 500, 0.899 at 727, paper §6.2), and "rankings on LLM-written calls did not transfer to real calls" (paper §6.3). Estimate +0.00 to +0.01. The two-stage recipe is a real-data-first objective, so it can overfit the 1,626 LLM calls.
- **Evidence:** Gururangan et al. 2020 (ACL 2020, 2020.acl-main.740, read in notes via search): task-corpus adaptation helps even without a big domain corpus. Not a curriculum study. No curriculum effect size found (gap).
- **Pros:** Cheap, uses data already built.
- **Cons:** Risk of forgetting the template coverage; needs the 1-epoch stage-2 LR tuned on dev-B only.
- **Risks:** Low-medium.

### Rank 6: Class-weighted cross-entropy, then focal loss, on the absent class

- **What to change:** Replace the smoothed soft-target CE by a class-weighted CE (absent weight 2 to 4, or inverse frequency) first, then focal loss (γ 1 to 2) as a second variant. Keep RLCD on.
- **Cost:** 2 variants × 3 seeds = 6 runs × 1.5 GPU-h = 9 GPU-h. About $0. Engineering: 0.5 day.
- **Expected gain:** Small. Estimate +0.00 to +0.01 macro-F1. The paper's diagnosis says the misses are confident (9 of 10 at p(N) ≥ 0.93), so a loss that reweights rare classes moves little on confident errors. The absent class is 37% of training stated labels, so it is not rare in training; the imbalance is between training and real calls.
- **Evidence:** Focal loss sensitive to γ, text results mixed (arXiv 2104.04197, snippet). Class-weighted CE described as "simple, yet effective" in a text-classification thesis (DiVA, snippet, not verified). LDAM and logit adjustment: vision evidence only (arXiv 1906.07413, 2007.07314).
- **Pros:** Cheapest objective change.
- **Cons:** Interacts with the RLCD proper-scoring term and with temperature fit. Changes calibration on present and not-discussed too.
- **Risks:** Medium. Could move the wrong class (present precision drops, as the diagnosis notes plain-reader invented-present is already 4 to 5 times Jev's).

### Rank 7: Hyperparameter search (second sweep)

- **What to change:** A small sweep around the current final recipe: encoder LR {1.5e-5, 2.5e-5, 4e-5}, head LR {1e-4, 2e-4}, epochs {2, 3}, batch {8, 16}. Full grid is 24 cells; use a one-at-a-time sweep (about 8 runs, as in the paper) with 3 seeds only for the top 2 (6 runs).
- **Cost:** 8 + 6 = 14 runs × 1.5 GPU-h = about 21 GPU-h, about 1 week of full quota. About $0.
- **Time:** 1 week of Kaggle wait; 0.5 engineer-day to run and summarise.
- **Expected gain:** Low. The paper's own sweep: gen-dev 0.870 to 0.922 but no separation on real dev-B (0.694 to 0.757 without the layer, 0.777 to 0.787 with). Expect +0.00 to +0.01 on real dev. The sweep's main risk is overfitting dev-B: a 24-cell grid on 31 absent cells selects noise.
- **Pros:** No new data or code.
- **Cons:** Multiple comparisons on a small dev set. Selection on gen-dev has already been shown not to transfer to real calls. Costs the full weekly quota.
- **Risks:** High chance of a null result.

### Rank 8: Layer-wise LR decay (LLRD)

- **What to change:** Encoder LR decays by factor 0.9 per layer from the top (mmBERT-base has about 22 layers, so the bottom gets about 0.1× the top rate). Head unchanged.
- **Cost:** 2 LLRD values × 3 seeds = 6 runs × 1.5 GPU-h = 9 GPU-h, or 3 runs for a single pass (4.5 GPU-h). Engineering: 0.5 day (parameter groups).
- **Expected gain:** Small. Estimate +0.00 to +0.01. Not searched in this pass (gap). Common for BERT fine-tuning on small data; the project has about 32k items, which is enough that LLRD is unlikely to matter much.
- **Risks:** Low.

### Rank 9: R-Drop (KL between two dropout passes)

- **What to change:** Add α × KL(p1 || p2) between two forward passes with different dropout masks, α = 1.0 (R-Drop default; sensitive per task).
- **Cost:** About 2× forward and backward compute, so about 3 GPU-h per base run. 3 seeds × 1 α = 3 runs = 9 GPU-h. About $0. Engineering: 0.5 day.
- **Expected gain:** Small. R-Drop reports GLUE gains of 1.21 points on BERT-base and 0.80 on RoBERTa-large (arXiv 2106.14448, snippet). Not measured on rare-class macro-F1. Estimate +0.00 to +0.01.
- **Risks:** Doubles training time; regularisation may slow convergence in 2 epochs.

### Rank 10: Domain-adaptive or task-adaptive continued MLM on public Bangla text

- **What to change:** Continue masked-LM pretraining on public, permissively licensed Bangla text (Bangla Wikipedia, IndicCorp-bn or CulturaX-bn subsets, open conversational or health text if licence clear) before fine-tuning. Start from the Laya checkpoint (mmBERT already covers Bangla in pretraining). Check each corpus licence first; no real-call text.
- **Cost:** $0. GPU: MLM on about 0.5 to 1 GB of Bangla text for one epoch on a T4 is estimated at 4 to 8 GPU-h (assumption; mmBERT-base with 15% masking, fp16). Then the fine-tune runs (3 seeds × 1.5 GPU-h = 4.5 GPU-h). Total about 9 to 13 GPU-h. Engineering: 1.5 to 2 days (corpus download and licence check, MLM script, tokenisation, checks).
- **Expected gain:** Uncertain, probably small. Gururangan et al. 2020 (ACL, 2020.acl-main.740, read via search summary): DAPT and TAPT improve RoBERTa across 8 tasks in high- and low-resource settings. Their domains were news, reviews, biomedical and CS papers; none was Bangla phone dialogue. They did not test synthetic-to-real transfer. Estimate for this project: +0.00 to +0.02, with a real chance of negative effect because formal Wikipedia Bangla differs from colloquial phone calls.
- **Pros:** No cost. Public text, no real calls.
- **Cons:** Domain mismatch is likely large. Needs a check that the MLM does not degrade the template-to-real transfer. Adds an extra stage to the reproducibility chain.
- **Risks:** Medium. The most likely result is a null or a small loss.

### Rank 11: Semi-supervised use of unlabelled real-like text (PI decision, NOT assumed)

- **What to change (if approved):** Pseudo-labels from Laya or a teacher on unlabelled text. Two candidate sources, each needing a PI decision:
  1. The PI's roughly 650 rejected-but-fever calls. These are real calls. Using them for training (even unlabelled, or with pseudo-labels) is outside the current rule: real calls are dev and test only. **PI decision required. Not assumed or recommended here.**
  2. Public Bangla health dialogue text with a permissive licence. Not identified in this pass; would need a licence and a domain check.
- **Cost (if approved):** Teacher labels on N unlabelled calls at the rates in section 1 (about $1.70 to $4.50 per 1,000 with Llama). Plus runs.
- **Expected gain:** Unknown. Self-training in NLP often helps with domain shift (no effect size retrieved in this pass). Pseudo-labels from a model with confident absent misses would propagate those misses.
- **Risks:** High. Real-call rule and the test-set freshness issue apply.

## 3. What this implies for the sweep

- The biggest measured effect in the project is data (generated calls, noisy copies), not the recipe. The recipe sweep spread on real dev-B is about 0.04 without the layer and about 0.01 with it, which is in the seed noise (about 2 absent cells).
- The cheapest safe gains are seeds (rank 1) and checkpoint averaging (rank 2). Both are inside the noise on dev-B; they reduce variance, which helps the final claim more than they raise the mean.
- Distillation (rank 3) costs money from the $52.73 Azure headroom and has the largest uncertainty on absent. Start with a 20-call token-count test (Bangla inflation) before any teacher job.
- Auxiliary evidence-turn (rank 4) is the only objective that targets the absent mechanism named in the diagnosis. It needs the most code.
- Dev-B can only confirm a net gain of about 8 absent cells. Any recipe comparison should use the continuous score (mean p(absent) on gold-absent cells) first, with 3 seeds per arm. Test is read-once; do not select on test.

## 4. Suggested order (smallest spend first)

1. Rank 1 (2 more seeds of the current final recipe, about 3 to 8 GPU-h, $0).
2. Rank 2 (checkpoint averaging, merged into the same runs, $0).
3. Rank 6 (class-weighted CE, 3 seeds, 9 GPU-h, $0) only if rank 1 shows the absent score has room to move.
4. Rank 3 (teacher probabilities): first a 20-call token-count test, then 4,000 synthetic calls on Llama 3.3 (about $7 to $18), then 2 seeds with λ = 0.3.
5. Rank 4 (evidence-turn head), only if ranks 1 to 3 leave absent below the level needed.
6. Rank 10 (Bangla MLM) and rank 9 (R-Drop) last; both are low expected value for their GPU cost.

Ranks 7 (sweep), 8 (LLRD) and 5 (two-stage) are optional and low-value.

## 5. Gaps and what was not checked

- No full paper was opened. All effect sizes are from abstracts, search snippets or secondary summaries, and are marked as such. Before any number enters the paper, open the source and check the table cited (the same rule the earlier notes set).
- Azure Llama 3.3 price is from aggregator listings. The Azure gpt-oss-120b (`gptoss120`) deployment price was not found; the OpenRouter figure is a proxy and is not an allowed route under the PI's routing rule.
- Bangla token inflation (the x3 assumption) and the request format (about 400 output tokens) are assumptions. Measure both on 20 calls.
- GPU-hours per run are estimates from the runbook, not measured. Check the `s/batch` lines in the r3 and r3n logs.
- Not searched in this pass: label smoothing, SWA/EMA, LLRD and curriculum effect sizes on rare-class F1; balanced softmax; any Bangla or mmBERT-specific fine-tuning recipe; any Bangla or health-dialogue DAPT corpus licence.
- Count discrepancy to settle before budgeting: the issue #2 and #3 docs say 800 LLM-written calls; the final r3n model uses 1,626 (800 + 199 + 627). The count of 1,626 matches the pool files.
- Teacher-label quality on Bangla calls is unmeasured. The only measured agreement is among the three LLM labellers (about 0.97), not against gold.

## 6. Sources

Read in full: none. Read as search snippets or abstracts:

- Gururangan et al., "Don't Stop Pretraining", ACL 2020, https://aclanthology.org/2020.acl-main.740/ (summary via earlier notes)
- Hsieh et al., "Distilling step-by-step", arXiv 2305.02301, https://arxiv.org/abs/2305.02301 (abstract)
- Liang et al., R-Drop, arXiv 2106.14448, https://arxiv.org/pdf/2106.14448 (snippet)
- Wortsman et al., model soups, arXiv 2203.05482, https://arxiv.org/abs/2203.05482 (abstract)
- Walmart LLM-to-BERT distillation, arXiv 2505.07105, https://arxiv.org/pdf/2505.07105 (snippet, search title)
- Science-assessment LLM distillation, arXiv 2312.15842, https://arxiv.org/html/2312.15842.pdf (snippet)
- Focal loss on text, arXiv 2104.04197, https://arxiv.org/pdf/2104.04197 (snippet)
- LAAT label-wise attention, arXiv 2007.06351, https://arxiv.org/pdf/2007.06351 (search summary)
- Price, Azure Llama 3.3 70B: aggregator listings found by WebSearch (not Microsoft's page), e.g. https://www.getmaxim.ai/bifrost/llm-cost-calculator/provider/azure/model/llama-3.3-70b-instruct
- Price, gpt-oss-120b on OpenRouter (proxy only): https://openrouter.ai/openai/gpt-oss-120b (search snippet)
- Repo: `src/triage/finetune.py`, `src/triage/bert_baseline.py`, `docs/paper_draft.md` §6.2 to §6.3 and §7, `docs/issues/issue2_learning_curve.md`, `docs/issues/issue3_recipe_sweep.md`, `runs/gen/cost.json`, `research_notes/Improving Laya absent detection/training_and_imbalance.md`, `research_notes/Improving Laya absent detection/internal_error_diagnosis.md`, `reports/Improving Laya absent detection.md`
