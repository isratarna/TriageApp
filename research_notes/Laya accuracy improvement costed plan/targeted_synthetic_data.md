# Targeted synthetic-data interventions for Laya (costed, ranked)

Date: 2026-12-14. Estimates are marked (est.). Nothing here was run. No real-call text is used or quoted. Dev-B counts are cell counts only.

## 0. Starting facts (from repo files)

- Spend so far: $17.27 of the $70 cap (`runs/gen/cost.json`, cap_usd 70). Headroom $52.73. Note: `gen_pool.run()` has a default cap of $30 and reads the same file, so the file cap is what binds.
- Generator in code: `src/triage/gen_pool.py`, Azure `gpt-4.1-mini` (deployment `mini`, $0.40 / $1.60 per 1M). Code-sampled spec (variety x pattern x stated findings) → LLM writes the call → `check()` rejects any mismatch (script share, evidence turns, final states, correction, lexical layer finding an unlisted finding). The spec is the label; no judge is needed for the label itself.
- Patterns: v1 (plain, negation, correction, sibling_distractor, numbers, hedge); v2 (host_advice, unanswered, other_person, paraphrase, near_miss x2); v3 (monologue x2, persisting, compound_cold, general_question, blanket_denial, near_miss_v3 x2). Round 3 states findings present 70% of the time.
- Varieties: 6 Bangladeshi colloquial, 3 code-mixed, 3 Banglish, 2 Kolkata, 6 regional (Chittagonian, Sylheti, Noakhali, Barishal, Mymensingh, Rajshahi), out of 20 slots.
- ASR: `synth.py` line 233 garbles template calls at 12% per word (`asr_noise(text, 0.12)`), `bench.py` `asr_noise` for test conditions. The r3n noisy copies are the 15% condition. Real speech recognition is not measured yet (plan T2).
- Learning curve (paper draft §6.2): on gen-dev, 0→250 generated calls 0.634→0.859; 250→500 0.859→0.893; 500→727 0.893→0.899. Gains on the generated dev set saturate quickly, so more of the same generator will not move real dev-B much. That argues for targeted data.
- Error modes (internal_error_diagnosis.md, counts only): plain reader misses 11 of 31 dev-B absent cells, 9 of them at p(N) ≥ 0.93 (confident, not a threshold problem). Plain reader has 47 invented presents on gold-not-discussed cells (1.9%) vs Jev 10. The smart reader's absent misses are mostly a lexicon-gate coverage problem (9 of 9 misses have no cue), which is outside data generation. Long calls: 16 dev-B calls exceed 768 tokens (dev-A 3, test 5); truncation is untested for misses.
- Constraint from memory (PI, 2026-12-14): all LLM calls on Azure credit; OpenRouter only for Jev. A Gemini paid tier would need a PI exception.

## 1. Prices used (USD per 1M tokens)

| Model | Input | Output | Source and status |
|---|---|---|---|
| gpt-4.1-mini (Azure, deployment `mini`) | 0.40 | 1.60 | `gen_pool.py` docstring, Azure retail prices read 2026-12-11. Same as OpenRouter listing. Used for generation. |
| Llama 3.3 70B (Azure, `llama33`) | 0.71 | 0.71 | Azure retail API read 2026-12-14: Global ("glbl") $0.00071 per 1K for input and output, several regions. **Conflict:** `gen_pool.py` JUDGE_PRICES uses 0.94 (a higher meter read 2026-12-11), used there as the conservative cap. Use 0.94 for budgeting until confirmed. |
| gpt-oss-120b (Azure, `gptoss120`) | 0.15 | 0.60 | Third-party trackers (Azure AI Foundry Global Standard). Matches `gen_pool.py` JUDGE_PRICES (read 2026-12-11). The Azure retail API was not parsed for this model. Reasoning tokens bill as output; the code gives it 8,000 output tokens. |
| Gemini 2.5 Flash-Lite (paid) | 0.10 | 0.40 | AI Studio pricing page, read 2026-12-13 (`docs/` notes). Not on Azure; needs PI exception. |

Per-call token assumptions (est.): generation 1,200 input and 2,000 output (Bengali script inflates output; the code's MAX_OUT is 3,000). Judge pass 1,500 input and 200 output (no reasoning). Real Bangla token counts were not measured (plan item in `research_notes/Improving Laya absent detection/synthetic_data_and_budget.md`); a 20-call measurement is needed before committing.

Per-call / per-1k costs (est., computed from the table):

| Pass | gpt-4.1-mini | Llama 3.3 70B (0.94 meter) | gpt-oss-120b |
|---|---|---|---|
| Generate one call (1.2k in, 2.0k out) | $0.0037 → $3.7 per 1k | $0.0030 → $3.0 per 1k (Llama writes Bangla worse; expect more retries) | $0.0014 → $1.4 per 1k, plus reasoning tokens (est. $2–4 per 1k) |
| Judge one call (1.5k in, 0.2k out) | $0.0014 → $1.4 per 1k | $0.0016 → $1.6 per 1k | $0.0004 → $0.4 per 1k, plus reasoning (est. $0.4–1.5 per 1k) |

Rejection rate: the existing pipeline rejects an unknown share (the pilots kept 9/40, 25/40, 20/40 in HANDOFF.md). Budget at 2.5× the kept count (est.).

Kaggle retrain: r3n is 3× r3 in size and sat in the Kaggle queue for about four hours (paper draft §6.3). Per seed on a Kaggle GPU, est. 2–4 GPU-hours; check the last run log before committing. Each intervention below needs 2 seeds for a fair comparison (est. 4–8 GPU-hours, plus dev-B evaluation).

## 2. Ranked interventions

Ranking = expected dev-B gain per dollar and risk. Gains are estimates with wide uncertainty and no direct evidence from this repo.

### R1. Denial twins from existing calls (counterfactual minimal pairs) — $ est. 3–8 total

- **Recipe:** Take a call already kept by `check()` that has one finding stated `present` (or `absent`) in a CG answer turn. Ask the generator for a replacement of that single CG turn that flips the state (present → absent denial in a linked answer, or absent → present), keeping all other turns fixed. Recompute the spec label, re-run `check()` and the lexical-layer check, then keep the twin. Output is one turn (~150–300 Bengali tokens), not the whole call.
- **Count and cost:** 1,000 twins. Input ~1,300 tokens (call + instruction); output ~300 tokens. gpt-4.1-mini ≈ $0.001 per twin → **≈ $1–2 per 1,000** (est.), with rejects maybe $3–5 total. Kaggle: one retrain pair, est. 4–8 GPU-h.
- **Time:** 1 day to write the script (reuse `cached_call`, `check`); generation ~1–2 h at 8 workers.
- **Pros:** Directly targets the confident-absent misses. Minimal pairs keep everything else fixed, so the model must learn the finding-to-answer link. Cheap.
- **Cons:** Twins of the same call share context, so the model may learn "one denial = absent" (style collapse). Label noise is low because the spec defines the flip, but the rewritten turn may not link to the doctor's question.
- **Evidence:** Kaushik et al. 2020 (counterfactually-augmented data, arXiv:1909.12434): classifiers trained on original + revised data are less sensitive to spurious cues. The evidence is sentiment/NLI, not clinical negation; no source on clinical or Bangla negation flips (synthetic_data_and_budget.md, Gaps).
- **Expected gain (est.):** +2 to +5 of 31 dev-B absent cells recovered → absent F1 +0.03–0.07 → macro-F1 +0.01–0.02 (absent is one of 3 states per finding, so divide by 3).
- **Risks:** Unlinked denials. Over-correction producing false absents on gold-not-discussed cells (watch the 47 invented presents).
- **Detect:** dev-B absent recall and absent precision separately (31 cells; one seed noise is about ±4 cells); count invented presents; dev-A absent is 3 cells and is not usable.

### R2. Hard negatives for invented presents (host, other person, hypothetical, question-only) — $ est. 6–10

- **Recipe:** Reuse the existing `other_person`, `host_advice`, `unanswered`, `general_question` and `near_miss_v3` specs with new seeds, at a higher share (v3 patterns, each 2× weight), and add a "hypothetical" pattern ("if a child has X, you should…"). Keep the same `check()` rules so the stated-findings label remains `not_discussed` for the patient. Use a judge only on this subset.
- **Count and cost:** 1,500 calls. Gen ≈ $3.7 per 1k (gpt-4.1-mini) → **$5.6** (est.; with 2× rejects ~$11). Judge (Llama 0.94 meter) ≈ $1.6 per 1k → $2.4. Total est. $8–14. Kaggle: 2 seeds, 4–8 GPU-h.
- **Time:** 1 day coding (mostly done); 2–3 h generation.
- **Pros:** Targets the largest precision gap (plain reader 47 invented presents on gold-N, Jev 10). Uses existing tested code paths.
- **Cons:** These patterns were already in rounds 2 and 3; the marginal gain may be small. Repeating the same templates risks style collapse. Watch the 1,500 vs the 2,600 existing LLM calls ratio.
- **Evidence:** Repo evidence only: round 2 and 3 targeted these kinds (paper §6.3 says dev gains from rounds 2–3 were optimistic; only test measures them fairly). NegEx/ConText-style assertion literature (in `research_notes/Improving Laya absent detection/negation_assertion_literature.md`) supports treating hypothetical and experiencer contexts as separate assertion classes.
- **Expected gain (est.):** Cut invented presents on gold-N cells by a third → about 15 fewer false presents on dev-B → present precision +0.01–0.02; macro-F1 +0.01 (est.).
- **Risks:** Diminishing returns; a larger share of not-discussed items may hurt present recall (round 2 lost recall this way, per the comment in gen_pool.py).

### R3. Concatenation for long calls (truncation) — $0

- **Recipe:** Concatenate two kept calls from different specs (same speaker roles) into one call of 900–1,200 Laya tokens. Merge labels: a finding stated in both parts keeps the later state; if the states conflict, keep the second part's state and add the first part's evidence turns as "corrected" (or drop the pair). Keep evidence turn indices shifted. Mark each such call `structures: ["concat"]`.
- **Count and cost:** 800 concatenated calls, $0 generation. Kaggle: 2 seeds, 4–8 GPU-h (longer sequences cost more: est. 1.3–1.5× per step).
- **Time:** 1 day of script (reindexing evidence, label merging). Verify with `check()` after the merge.
- **Pros:** Free. Directly addresses the 768-token truncation for present misses on long calls. Real broadcast calls are sometimes long monologues (per v3 patterns).
- **Cons:** Concatenated calls are unnatural (a second greeting, abrupt topic changes). Could teach "the last part wins" as a rule. Conflicts in labels need a clear rule.
- **Evidence:** The repo does not yet know whether truncation causes misses: the tokenizer check (internal_error_diagnosis.md §7) has not been run. Only 16 dev-B calls exceed 768 tokens. Do that check first (local, $0).
- **Expected gain (est.):** If the misses concentrate in truncated calls, +1–3 present cells on dev-B. Otherwise near zero.
- **Detect:** dev-B present recall split by calls above and below 768 tokens (16 long calls; small). Also a position check: are missed present statements past turn ~N?

### R4. Programmatic augmentation of existing calls (turn shuffling, distractor insertion, ASR-style noise) — $0

- **Recipe:** (a) Distractor insertion: insert host-advice or unrelated-family turns (from existing templates) between CG turns without touching evidence turn indices (re-index). (b) Turn-order shuffling within a clause-safe window. (c) Vary the garble rate (12% in `synth.py`, 15% in r3n) across calls, not one fixed rate. Do not build confusions from the real transcripts (real text never reaches training); a confusion table from public Bangla spelling variants is a gap, not researched here.
- **Count and cost:** Re-augment 10,000 existing calls (~$0; CPU 1–2 h). Kaggle: 2 seeds, 4–8 GPU-h.
- **Pros:** Free. Broadens position and noise coverage.
- **Cons:** Shuffling can change meaning (a denial moved before its question). Style-level robustness only; does not add new findings or denial forms.
- **Expected gain (est.):** ≤ +0.005 macro-F1. Mostly a robustness check.

### R5. Realistic ASR noise via TTS → STT round trip — $ est. 15–40

- **Recipe:** For 1,000 calls (≈1.5k characters each), synthesise CG and HW turns with a Bangla neural TTS (Google Cloud TTS, Azure Speech neural bn-BD/bn-IN voices), then transcribe with the offline Bangla recogniser or faster-whisper medium (already pinned in `asr.py`) on Kaggle. Keep the transcript as the input and the original spec as the label. The current `asr.py` has a TTS→ASR path marked "not built" (ponytail comment).
- **Count and cost:** 1.5M characters of TTS. Prices I did not verify in this session: est. $4–16 per 1M characters (standard vs neural), so **$6–24** (est.) for 1,000 calls. STT on Kaggle GPU: est. 1–2 GPU-h for 1,000 calls. Retrain 2 seeds, est. 4–8 GPU-h.
- **Time:** 2–3 days (voice selection, script, pipeline). T2 (real speech on the test split) needs the PI's go-ahead.
- **Pros:** Realistic recognition errors (homophones, dropped clitics, English drug names) instead of uniform garbling. Could replace the 12–15% garble with measured error shapes.
- **Cons:** Costs real money. TTS voices are not dialect-matched (Chittagonian, Sylheti). Uses TTS on synthetic text only, which is fine under the rule that real calls never reach the generator.
- **Expected gain (est.):** Robustness under asr-0.15: r3n already drops only 0.008 (0.833 → 0.825). The headroom is small; expect +0.00–0.01 on the asr condition and no clean-condition gain.
- **Note:** The Google $300 trial credit is a possible source (PI to confirm; not verified in this session).

### R6. Dialect lexical substitution (free dialect corpora) — $0, but blocked on licences

- **Status: not researched.** I did not verify Vashantor, ONUBAD, BanglaDialecto or any other corpus, their licences or their size. Do not use NC-SA corpora outside internal use. The existing generator already asks for 6 regional dialects in prompt form (10% of slots: 6 of 20). A lexical layer would need a dialect-to-standard word list from a licence-clear source. Gain: unknown; the dialect paper (arXiv:2603.21359) shows dialect bias is real, not that lexical swaps fix Laya's errors.
- **Ceiling:** dialect is only 2 of 4 varieties in the dev-B note (Kolkata 0.841, Bangladeshi 0.810 on test; too few calls to rank dialects, paper §6.5).

### R7. Error-driven generation loop (active learning) — $ est. 5–10 per round

- **Recipe:** Each round, count dev-B errors by (finding, gold state, predicted state) and by pattern tag, not text. Generate the next 500–1,000 calls only for the top 5 error cells (e.g. absent ← not-discussed for findings with most misses), using the existing spec sampler with those findings forced into `stated`. Pre-register the selection rule before reading the new dev-B numbers.
- **Count and cost:** 3 rounds of 800 calls ≈ 2,400 calls; gen $3.7 per 1k → $9 + rejects ≈ **$10–15** (est.). Kaggle: 2 seeds per round, est. 4–8 GPU-h per round.
- **Time:** 1 week for three rounds including retraining.
- **Pros:** Directs spend at the cells the model gets wrong. Matches how r2 and r3 were built.
- **Cons:** Choosing targets on dev-B and then reporting dev-B inflates dev gains (paper §6.3 already says so). Only the test split is fair, and the test split can be read only once. Dev-A has 3 absent cells, so it cannot guide absent targets.
- **Expected gain (est.):** Roughly the same as R1 + R2 combined, with more risk of overfitting dev-B. Use only with a pre-registered rule.

### R8. Label-quality filter by a cross-family judge — $ est. 1–4 per 3,000 calls

- **Recipe:** Run the existing `judge_run()` (in `gen_pool.py`) on the noisy copies (`pool_noisy`, 2,920 lines) and on any new round. Keep calls where the judge agrees on every stated cell. Judges: Llama 3.3 70B (Azure) and gpt-oss-120b (Azure), per the code's order. Gemini 2.5 Flash-Lite paid tier ($0.10 / $0.40) needs a PI exception.
- **Count and cost:** 3,000 calls. Llama judge ≈ $1.6 per 1k → **$4.8**. gpt-oss ≈ $0.4–1.5 per 1k → $1.2–4.5. Gemini Flash-Lite ≈ $0.23 per 1k → $0.7 (only with PI exception). Kaggle: none.
- **Time:** 2–4 h wall clock.
- **Pros:** Removes labels that disagree with the spec. Cheap relative to generation.
- **Cons:** Judges read the call without the spec, so they miss what the spec wanted but the call did not say. Agreement with the spec is a filter, not a label-accuracy check. The judge cannot see patient vs other-person distinctions well (the judge prompt itself is a guess).
- **Evidence:** Feeding LLM labels to BERT at your own risk (arXiv:2504.15432, snippet only): label instability in BERT trained on LLM labels, minority classes do worse; filtering suggested. Confident learning (arXiv:1911.00068, abstract) reports cleaning moderately improves accuracy on CIFAR; no text number.
- **Expected gain (est.):** +0.00–0.01 macro-F1; mostly protects against bad absent labels.

### R9. Use the Opus labels (sibling dataset repo) — answer key only, never training

- The Opus 5.5 labels on the 354 real calls are **an answer key for evaluation only (T1)**. They must not be used as training labels, teacher labels, rationales, or prompts for the generator. Using them to write the generator spec would leak real-call content and violate the no-real-calls-in-generation rule. This item is excluded from the ranked list for that reason.

## 3. Summary table (ranked)

| Rank | Intervention | Calls | $ (est.) | Kaggle GPU-h (est., 2 seeds) | Expected macro-F1 gain (est.) | Main risk |
|---|---|---|---|---|---|---|
| 1 | R1 denial twins | 1,000 twins | 1–5 | 4–8 | +0.01–0.02 | unlinked denials; false absents |
| 2 | R2 hard negatives for invented presents | 1,500 | 8–14 | 4–8 | +0.01 | diminishing returns, style collapse |
| 3 | R3 concatenated long calls | 800 | 0 | 4–8 (longer seqs) | 0 to +0.01 | unnatural joins; label merge rule |
| 4 | R7 error-driven loop (3 rounds) | 2,400 | 10–15 | 12–24 | as R1+R2, overfit risk | dev-B reuse; pre-registration needed |
| 5 | R8 judge filter | 3,000 re-judged | 1–5 | 0 | +0.00–0.01 | judge cannot see spec intent |
| 6 | R5 TTS→STT round trip | 1,000 | 6–24 + STT | 4–8 + 1–2 | +0.00–0.01 on asr only | TTS voices not dialect-matched |
| 7 | R4 programmatic augmentation | 10,000 re-augmented | 0 | 4–8 | ≤ +0.005 | meaning changes on shuffle |
| - | R6 dialect lexical substitution | - | 0 | - | unknown | licences not checked |
| - | R9 Opus labels | - | - | - | not training | answer key only |

Total for R1 + R2 + R3 + R8 (the cheap set): est. $10–20 and 12–24 GPU-h, well under the $52.73 headroom. R7 adds $10–15.

## 4. How to measure on dev-B (before any test read)

- Pre-register the arm and the dev-B rule (pick the best seed-averaged dev-B macro-F1 with absent recall and invented-present count reported). Log the plan in `docs/issues/` before running.
- Report per cell: absent recall (31 cells, Wilson 95% about ±0.15), absent precision, invented presents on gold-N (currently 47 plain, 15 smart), present recall split by call length (16 calls over 768 tokens).
- Use two seeds at minimum; a difference of a few cells is noise on 31 absent cells.
- Do not read the test split for a new arm without the PI's go-ahead (decision on the third read of test, plan T5).

## 5. Gaps and what I did not verify

- Azure Llama 3.3 price: 0.71 (retail API) vs 0.94 (code, read 2026-12-11). Unresolved.
- gpt-oss-120b price comes from third-party trackers, not parsed from the Azure retail API (the API response was truncated).
- Token counts for Bangla output were not measured. All costs scale with them.
- TTS prices for Bangla voices (R5) were not verified. The Google $300 trial credit is not confirmed for this account.
- Dialect corpora (R6): not searched in this session. Licences unknown.
- Not searched: the literature on counterfactual negation for clinical text beyond the existing notes. The only evidence cited is from the repo's earlier notes, and the Kaushik paper's negation section was not opened.
- Kaggle retrain hours are estimates from the r3n queue delay, not from a logged run.
- Macro-F1 gain estimates assume absent is one third of the macro average. They are not simulated.
