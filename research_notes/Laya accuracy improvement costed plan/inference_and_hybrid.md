# Inference-time and system-level options to raise Laya's accuracy (costed, ranked)

Date: 14 Dec 2026. Scope: no retraining (or minimal), local-first. Dev-A and dev-B are the only tuning sets. The test split (110 calls, 169 present / 20 absent cells) is read once per model; any new test read must be logged in `docs/issues/` and flagged.

Labels: **[local]** = Laya on CPU, the result can still be called "Laya" if no retraining and no hosted model is involved. **[hybrid]** = any hosted reader in the loop; must be reported as a separate system.

Verification status: items marked *(repo)* come from files in this repo. Items marked *(web, snippet)* come from search snippets I did not open. Items marked *(memory)* are well-known works I did not re-check this session. Token counts and $ per 1k calls are my estimates unless a source is given.

---

## 0. Baseline facts the options are measured against

- Laya r3n test macro-F1 0.833 (present 0.860, absent 0.649, not discussed 0.989); Jev 0.906; DeepSeek V4.1 Flash 0.884. *(repo: README.md, runs/per-state-f1-test-clean.md)*
- dev-B, 2 seeds, r3n: present recall 49% on the 16 long calls (>768 tokens, 23 of 47 present cells) vs 80% on the 99 short calls (118 of 148); absent recall 7/8 long vs 12/23 short; invented present 3/310 long vs 10/2105 short. *(repo: research_notes/Improving Laya absent detection/truncation_check.md)*
- Long-call handling today: `adapters.py` truncates the state **from the left** to a budget of max_len − head_max_len (about 768 tokens), and logs `context_truncated`. No chunking exists. *(repo: src/triage/adapters.py L61–125)*
- Seeds: per-cell probabilities are averaged across seeds, then argmax. Dev-B cached outputs exist per seed in `runs/scratch-r3n/r3n-s{0,1}--real-dev-b/rows.jsonl` (per-cell rows; I checked the keys only, no call text read). *(repo: runs/select-r3n.md)*
- The absent misses are **confident**: 9 of 10 plain-reader misses predicted N with p(N) ≥ 0.93. Threshold shifts recover at most 1 dev-B absent cell. *(repo: internal_error_diagnosis.md §2)*
- Test has only 5 long calls (of 110). Dev-B has 16 (of 115). So the window fix matters much more on dev-B than on test. *(repo: paper §5.1 via truncation_check.md)*

---

## 1. Ranked summary

| Rank | Option | Tier | Effort | CPU latency impact | $ per 1k calls | Expected macro-F1 gain (honest) | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | Window / chunked inference, max-over-windows for present | [local] | ~60 lines in `adapters.py` plus eval | ×(windows per long call), long calls only | $0 | dev-B +10–15 present hits; **test +0.003 to +0.01** | Do first, dev-only check |
| 2 | Calibrated routing of low-margin calls to Jev (OpenRouter) | [hybrid] | ~150 lines, threshold on dev | +0 for Laya; +1–3 s network on routed calls | $0.008 to $0.025 at 10–30% routing (Jev only) | Ceiling 0.906 (Jev); realistic 0.85–0.88 (estimate) | Highest ceiling; must be a hybrid |
| 3 | One scalar absent bias / temperature, tuned on dev-B | [local] | 10 lines | none | $0 | ≤ +0.01 on test (≈ one absent cell) | Cheap; overfit risk high |
| 4 | More seeds / noisy-copy TTA at inference | [local] | a loop | ×N forward passes | $0 | inside seed noise (≈2 dev-B cells) | Low priority |
| 5 | Stacked logistic regression: Laya probs + lexical cues | [hybrid] once lexical is used | 1 small file | +lexical (ms) | $0 | uncertain; prior evidence says the language layer did not help r3n | Probably skip |
| 6 | Local small LLM second opinion for absent | [hybrid] | prompt + parser | +5–15 s per call (estimate) | $0 (CPU) | unknown; weak Bangla expected | Only as a research probe |
| 7 | Speaker/turn re-serialisation at inference | [local] | small | +tokens (may cut more of long calls) | $0 | likely negative (train/serve mismatch) | Dev-B probe only |

Recommended order: 1 → 3 (dev-B only, with the continuous score) → 2 (report as a hybrid system). Items 4–7 are not worth the time before 1–3 have results.

---

## 2. Options in detail

### 2.1 Window / chunked inference with per-finding aggregation [local]

- **Mechanism.** Split each call into overlapping windows of at most ~700 Laya tokens (one-turn overlap). Run the existing head on each window. Aggregate per finding:
  - present: max over windows of P(present). Rationale: a present finding only needs one window that shows it.
  - absent vs not discussed: follow the repo's latest-statement rule. Take the latest window that contains a statement about the finding; if none, not discussed. Do not use max for absent, because one window's denial would override a later affirmation.
  - Cut windows at turn boundaries, never mid-turn.
- **Code change.** A `ChunkedLaya` wrapper around `Laya.__call__`, about 60 lines, plus one eval switch. No retraining.
- **CPU latency.** Long calls (about 14% of dev-B, 5% of test) cost ×k encoder passes where k = number of windows, about 2–3. Short calls are unchanged. Mean latency rises by about 5–8%. The repo's live Laya median is 5.3 s per caregiver turn (fast reader, uncached), so a long call may take roughly 2× that (estimate).
- **$ per 1k calls.** $0.
- **Expected gain.**
  - dev-B: if long-call present recall rose from 49% to the short-call rate of 80%, that is 0.80 × 47 ≈ 38 vs 23, i.e. about +15 present hits (repo, truncation_check.md).
  - test: 5 long calls, so roughly 8 long-call present cells, and at most about +3 hits. Estimated macro-F1 change: present F1 0.860 → about 0.869, macro +0.003. Upper bound about +0.01.
- **Risks.**
  - Max over windows raises false present, because each extra window is another chance for a lexical or homograph match. Dev-B short calls already give 10 invented present of 2,105 short-call cells; the guard is that long-call invented present must not rise.
  - The head was trained on at most ~768 state tokens with left truncation. Windows match that, so the risk is smaller than running it on longer input.
  - Windows can cut a question from its answer, which is exactly the absent failure mode. Keep one-turn overlap.
- **Label.** [local]. Still Laya: no retraining, no hosted model. Report it as "Laya with chunked inference".
- **Evidence strength.** Strong on mechanism (dev-B counts in the repo). Pappagari et al. (ToBERT/RoBERT, arXiv 1910.10781, verified title and venue) uses segment-level BERT with a document-level layer on long call transcripts. The snippet I saw does not give a head-to-head against truncation, and the method needs training. Simple max-pooling of windows is my own extension, untested in the literature I found.

### 2.2 Per-finding or per-state calibrated thresholds, temperature, bias terms [local]

- **Mechanism.** One scalar bias on the absent logit, or a temperature fitted on dev-A + dev-B. Per-finding thresholds are not advised: 23 findings × 3 states with 31 dev-B absent cells is far too many free parameters.
- **Code change.** About 10 lines. The repo already has `apply_temperature` and a calibration path (`evaluate.py`).
- **CPU latency.** None.
- **$.** $0.
- **Expected gain.** The repo's own sweep says at most one absent cell on dev-B, because the wrong absents are confident (p(N) ≥ 0.93). On test (20 absent cells) one cell moves absent F1 by about 0.03, so macro-F1 by about +0.01 at most. Literature: temperature scaling (Guo et al. 2017, arXiv 1706.04599, *memory*) improves calibration (ECE), not necessarily macro-F1. The repo's Laya card reports ECE 0.466 → 0.081 after per-question temperature on its own benchmark (*repo notes, cited from the Laya model card, not re-checked*). Calibration does not fix confident errors.
- **Overfit risk.** High. The seed spread alone is about 2 dev-B cells, and the Wilson interval for 20/31 is about [0.47, 0.79]. Use one scalar, choose it on dev-B by the continuous score (mean p(A) on gold-absent cells, plus AUPRC), require the sign to hold on all seeds, and check dev-A for false absent.
- **Risks.** A bias that helps absent usually adds false absent (the repo found 18 non-absent cells above p(A)=0.2 against 1 recoverable absent). Report the false-absent count with any change.
- **Label.** [local].

### 2.3 Test-time augmentation and seed / checkpoint ensembles [local]

- **Mechanism.**
  - Seeds: r3n is already 2 seeds averaged. A third or fourth seed is one more forward pass per window, with the same averaging.
  - Noisy-copy TTA: feed simulated ASR-noisy versions of the transcript (the same corruption used in training for r3n) and average. This is on the input side only.
  - Turn-order TTA: the repo's option rotation (3 orders) already gave no gain on probe v3 ("Option rotation buys nothing measurable … and costs 2.5x time", decisions/README). Treat it as already tested and negative.
- **Code change.** A loop over seeds or variants, about 20 lines, if the checkpoints exist. r3n has only two checkpoints (`runs/kaggle-laya-r3n/models/r3n-s{0,1}`); a third seed needs a Kaggle GPU run, which is training, so it is outside "no retraining" and needs PI approval for the Kaggle hours.
- **CPU latency.** ×N passes. With 2 seeds already, each extra seed adds about one full reading per call.
- **$.** $0.
- **Expected gain.** Inside seed noise. The repo's seed spread on dev-B is about 2 cells. I found no published text-TTA result that transfers to typed-decision classification. Vision TTA and deep-ensemble results (Lakshminarayanan et al. 2017, arXiv 1612.01474, *memory*) show small, reliable gains, but they are not measured here.
- **Risks.** Noisy-copy TTA shifts toward the noise-trained distribution, which may hurt the clean condition. Check both clean and asr-0.15 on dev, not test.
- **Label.** [local].

### 2.4 Confidence-based cascade: route low-margin calls to a hosted reader [hybrid]

- **Mechanism.** Laya reads every call. A margin score per call (for example, the minimum over findings of the top-1 minus top-2 probability, or the count of findings with max probability below a threshold) decides whether the call is sent to a hosted reader. Thresholds are set on dev-A and dev-B only. Routing is per call, because the hosted request is dominated by the transcript and the 23-question prompt. Routing one finding alone costs nearly the same as routing the call.
- **Important caveat from the repo.** The errors are confident, so margin-based routing may not catch them. 9 of 10 plain-reader absent misses have p(N) ≥ 0.93. Routing will catch present errors and borderline calls better than the absent gap. I have not measured the error-vs-confidence curve; the cached dev-B `rows.jsonl` files can give it with one script (not run here: Bash was blocked for this agent session).
- **Hosted reader options and prices** (see §3 for the cost table):
  - **Jev via OpenRouter**: the only hosted route the PI allows. Repo code gives $0.042 per million input tokens, output free (`src/triage/adapters.py`, from the typesafe docs quoted there; not re-fetched). It is also the most accurate reader (test 0.906).
  - **DeepSeek V4.1 Flash**: $0.30 in / $1.20 out per million (third-party trackers, *web snippet*). **Not usable as a direct API under the PI's Azure-only rule**: it must be an Azure deployment, and no Azure price was found for it. See §3.
  - **gpt-oss-120b** on Azure AI Foundry: $0.15 in / $0.60 out per million (third-party aggregators, *web snippet*; not Microsoft's own page). Allowed (Azure), and deployed (`gptoss120`).
  - **Llama 3.3 70B**: deployed on Azure (`llama33`), but no Azure price found. Its OpenRouter price ($0.10 / $0.32) must **not** be used, because OpenRouter is Jev-only.
- **Code change.** Margin function, threshold, routing branch, one hosted-reader call, merged output, cache. About 150 lines.
- **CPU latency.** Laya unchanged. Routed calls add the hosted round trip: Jev measured 1.0 s median and 2.9 s p90 per caregiver turn on the laptop (repo, 2026-10-04). Routed calls only.
- **Expected gain and literature.**
  - FrugalGPT (Chen, Zaharia, Zou, arXiv 2305.05176, verified in a search snippet): a cascade of LLM APIs with a learned scorer reaches the best single model's accuracy at up to 98% lower cost on some tasks. Its gains depend on a scorer trained on labelled data for that task.
  - Selective classification (Geifman & El-Yaniv 2017, arXiv 1705.08500, *memory*): accuracy rises as coverage falls, if the confidence ranks errors well. This holds only if the errors sit in the low-margin set, which is the open question above.
  - My estimate: at 10 / 20 / 30% of calls routed, macro-F1 on test lands roughly 0.85 / 0.86 / 0.88, if the errors rank well. If errors do not rank, the gain is smaller. Full routing gives 0.906 (Jev's own number). These are estimates, not measured.
- **Risks.**
  - Privacy and local-first: routed calls send the transcript to OpenRouter. Must be declared; real calls reach a remote API only when marked de-identified (repo rule 8). The de-identification status of the 354 calls must be confirmed before any routing run; I did not verify it.
  - Reporting: this is a separate hybrid system. It cannot be called Laya.
  - The test split: thresholds must be fixed on dev-A/B; a single test read, logged.
- **Label.** [hybrid]. Report as "Laya + Jev cascade". Keep Laya's own number as a separate row.

### 2.5 Fusion with the lexical layer: stacked logistic regression or veto [hybrid]

- **Mechanism.** A logistic regression per finding, inputs = Laya probabilities + lexical state + cue flags. Train on synthetic data only, tune on dev-A. A veto variant: if lexical sees a clear denial cue and Laya says present, flip to absent.
- **Code change.** One small module, plus producing Laya outputs on synthetic data (CPU, minutes to hours for a few thousand calls).
- **CPU latency.** Lexical is about 2 ms per call (repo). The LR is negligible.
- **$.** $0.
- **Expected gain.** Low, with evidence against. Lexical alone: macro 0.713, absent F1 0.326 (test). The repo's "smart" reader, which gates by the lexicon, scored below plain r3n on dev-B (0.777 vs 0.810; repo: select-r3n.md), and Laya plus the language layer was not better (paper). The gate misses 9 of 9 absent cells with no cue. A veto on absent would add false absent; the lexical false-absent rate on probes is near zero, but its precision on real calls is unmeasured.
- **Risks.** Stacking on synthetic data tests the stacker on the same generator that built the lexicon. Bangla cue lists are engineer drafts (`configs/bangla.yaml`, PENDING).
- **Label.** [hybrid] once lexical features enter. Do not call it Laya.

### 2.6 Local small LLM as second opinion for absent [hybrid]

- **Mechanism.** A small instruction model (1–4B, local, CPU) answers per call: "did the caller deny finding X?" for each finding, or per finding with only the denial-candidate turns. Combine with Laya only for absent.
- **Problem.** The absent misses are confident and not lexically cued (9 of 9 in the smart reader). A small model that cannot read Bangla well will not fix them. Bangla fertility is 4–8 tokens per word for most tokenizers (web snippet, arXiv 2507.23248: 6.7–7.4 average across 10 open LLMs; 7.9 for Llama 3's tokenizer), so the prompt is long.
- **CPU latency.** Estimate: 1–4B model, prefill of 1.5–4k tokens, 4 cores: about 5–15 s per call. This roughly doubles per-call latency. Estimate, not measured here.
- **$.** $0 (local), but a Bangla-capable 1–4B model was not identified, and I did not search for one.
- **Expected gain.** Unknown, probably small. No evidence found.
- **Label.** [hybrid].

### 2.7 Speaker / turn preprocessing at inference [local]

- **Mechanism.** Reformat the call before Laya reads it: caller vs host tags, '>>' markers, or inserting the nearest doctor question before each caller turn (the "turn-tagged input" idea from the earlier report, rank 3).
- **Problem.** Laya was trained on the serialisation in `serialize_state` and synthetic turns. Changing the format at inference is a train/serve mismatch, and it adds tokens, which pushes more calls into truncation (present recall is the class hurt by that).
- **CPU latency.** Small rise in tokens, which matters for long calls.
- **$.** $0.
- **Expected gain.** Likely negative or neutral without retraining. The gain for absent depends on the question-to-denial link, which the earlier report links to training data, not input format.
- **Label.** [local], but test on dev-B only, and only if the format matches training.

---

## 3. Hosted cost per 1,000 calls (estimates)

### 3.1 Assumptions (marked as estimates)

- Input per call (including fixed 23-question prompt, instructions and transcript): **2,000 tokens** base; **6,000** for Bangla inflation (3×). The base reflects a modern tokenizer. Llama-3-tokenizer Bangla fertility of about 7.9 tokens per word (web snippet) would push a 500-word call far higher. Laya's own tokenizer is efficient enough that only 24 of 354 calls exceed 768 tokens, so the transcript median is well under 768 Laya tokens.
- Output: **400 tokens** per call (23 findings as a short JSON; reasoning off).
- Cached prompt prefix would lower input costs further; not assumed.
- Routing percentages are per call.

### 3.2 Cost per call and per 1,000 calls at 100% routing

| Reader | Route | $/M in | $/M out | $ per call (2k in, 400 out) | $ per 1k calls (base) | $ per 1k (6k in) |
|---|---|---|---|---|---|---|
| Jev (OpenRouter) | allowed | 0.042 (repo) | 0 | 0.000084 | **0.08** | 0.25 |
| gpt-oss-120b (Azure) | allowed; deployed | 0.15 | 0.60 | 0.00054 | **0.54** | 1.14 |
| DeepSeek V4.1 Flash (DeepSeek direct) | **not allowed** under Azure-only rule | 0.30 | 1.20 | 0.00108 | 1.08 (reference only) | 2.28 |
| Llama 3.3 70B (Azure) | allowed; deployed | not found | not found | unknown | unknown | unknown |

Off-peak DeepSeek halves these; not relevant if the route is refused.

### 3.3 Routing at 10 / 20 / 30% of calls ($ per 1,000 calls)

| Reader | 10% | 20% | 30% | 6k-in case at 30% |
|---|---|---|---|---|
| Jev (OpenRouter) | 0.008 | 0.017 | 0.025 | 0.075 |
| gpt-oss-120b (Azure) | 0.054 | 0.11 | 0.16 | 0.34 |
| DeepSeek (reference, not allowed) | 0.11 | 0.22 | 0.32 | 0.68 |

Per-call routing on 1,000 calls means 100–300 hosted requests. At these prices the hosted cost is negligible; the constraints are the privacy and routing rules, not money.

### 3.4 Honest reading of the cost table

- Even at 100% routing, Jev costs under $0.25 per 1,000 calls. Money is not the limit for a hybrid; the reporting label and privacy are.
- Price sources: Jev from repo code; gpt-oss-120b and DeepSeek from third-party aggregators (*web snippets*); Llama 3.3 price not found on Azure. Confirm on the Azure retail price page and OpenRouter before any run.

---

## 4. Evidence and literature used

- FrugalGPT, arXiv 2305.05176 (*web snippet*): cascade reduces cost up to 98% at matched accuracy on some tasks; scorer trained per task.
- Pappagari et al., Hierarchical Transformers for Long Document Classification, arXiv 1910.10781, ASRU 2019 (*web snippet*): segment-level BERT with document-level layer on long call transcripts. Training needed.
- Bengali tokenizer fertility, arXiv 2507.23248 (*web snippet*): 6.7–7.4 tokens per word across 10 open LLMs vs about 1.3 for English; 7.9 for Llama 3 tokenizer. Numbers from snippets; not checked in the paper.
- Azure gpt-oss-120b price $0.15 / $0.60 (*web snippet*, third-party aggregators; not Microsoft's page).
- DeepSeek V4.1 Flash $0.30 / $1.20 direct (*web snippet*, third-party; not DeepSeek's own page).
- OpenRouter Llama 3.3 70B $0.10 / $0.32 (*web snippet*); sources disagree by up to 6×. Not usable under the rule anyway.
- Repo sources: `README.md`, `docs/PLAN_V2.md`, `docs/decisions.md`, `reports/Improving Laya absent detection.md`, `research_notes/Improving Laya absent detection/internal_error_diagnosis.md`, `truncation_check.md`, `runs/select-r3n.md`, `src/triage/adapters.py`.
- *Memory, not re-checked this session*: Guo et al. 2017 (temperature scaling, arXiv 1706.04599); Geifman & El-Yaniv 2017 (selective classification, arXiv 1705.08500); Lakshminarayanan et al. 2017 (deep ensembles, arXiv 1612.01474); Lipton et al. 2014 (F1-optimal thresholds, arXiv 1402.1892, as cited in the earlier report); Kaushik et al. 2019 (counterfactual augmentation, arXiv 1909.12434, as cited in the earlier report).

---

## 5. Gaps

- **Error-vs-confidence curve** for the cascade: not computed. Needs one script over `runs/scratch-r3n/*--real-dev-b/rows.jsonl`. Bash was blocked for this session, so it was not run. Without it, the 10/20/30% accuracy numbers are estimates.
- **Long-call count per window size** and per-window latency: not measured. Needs the mmBERT tokenizer (as in truncation_check.md).
- **Llama 3.3 70B Azure price** and **DeepSeek V4.1 Flash Azure deployment and price**: not found. Needed before any cascade on Azure.
- **Small Bangla-capable local LLM**: not searched.
- **Text TTA evidence**: no transferable study found.
- **Laya's own ECE** figure (0.466 → 0.081) is taken from the repo's notes, citing the Laya model card; not re-checked.
- **Test-split reads**: none made here. Any final test read of a chunked, thresholded or cascaded system is a new logged read (`docs/issues/`) and must be flagged, with the dev-only selection rule stated.

## 6. Recommendation for the paper

1. Run option 1 (chunked windows) and option 3 (one absent scalar) on dev-A and dev-B first. Report them as "Laya with chunked inference", with the dev-B present gain and the test gain shown separately.
2. Run option 2.4 (cascade to Jev) as a separate hybrid system, reported with its own cost (under $0.25 per 1k calls at full routing), its privacy statement and its routing thresholds fixed on dev.
3. Do not combine lexical fusion (2.5) or the local second opinion (2.6) into "Laya". If run, report as separate systems.
