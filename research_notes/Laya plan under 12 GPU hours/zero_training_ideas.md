# Zero-training ideas for raising Laya's accuracy (new, beyond M1 to M14 and H1 to H2)

Scope: ideas that cost under about 2 GPU-hours and no new training data or training runs, or only a small inference-side change. Existing arms (M1 window, M2 8k pass, M3 denial twins, M4 evidence-turn head, M5 turn-tagged input, M6 hard negatives, M7 concatenation, M8 judge filter, M9 seeds and EMA, M10 absent bias, M11 label attention, M12 focal loss, M13 distillation, M14 English stage, H1 routing, H2 BanglaBERT) are not repeated.

Estimates are marked (est.). Macro-F1 gains are estimates unless stated. Dev-B has 31 gold-absent cells, so no gain below about 8 net absent cells is separable there.

## 0. Facts from the repo that change the ranking

- **The state text is built from `speaker: text` lines and truncated from the left** (`src/triage/adapters.py`, budget = max_len − head_max_len, about 768 tokens for the state; the file header says a list state is truncated from the left and the truncation is logged). So the most recent turns are already last, and the oldest turns are what gets lost. Any "put recent turns last" idea is already true. The real question is which turns to drop.
- **Question text is fixed by `configs/prompts.yaml`.** The choice question is "In this phone call between a health worker (HW) and a child's caregiver (CG), what has the caregiver said about the child having: {en}{bn}?", with three options (present / absent / not discussed). The `examples` field injects colloquial synonyms from the registry. The head was trained on exactly these templates, so any rephrasing is an input shift the head has never seen.
- **The header of `prompts.yaml` says that any prompt change after the test lock counts as prompt tuning (protocol rule 6) and is allowed only on train or calibration splits.** Every inference-time idea below must therefore be pre-declared, chosen on dev-B, and read on test at most once.
- **Temperature scaling does not change argmax.** Laya uses one temperature per question family, fitted on dev. Per-state bias or thresholds do change argmax. This matters for idea 4 and for H1 (thresholds only).
- **r3n is already a two-seed probability average** (README). It is not a single network. Labelling matters for idea 5.

## 1. Question rewording and paraphrase ensemble at inference

- **Mechanism.** Average the head's probabilities over K paraphrases of the finding question (for example, a "caregiver says the child has" form and a "does the child have" form). Paraphrase averaging reduces sensitivity to one wording.
- **Cost.** $0. About 0.2 to 0.5 GPU-h per dev-B pass per paraphrase (est., one pass per finding per call; calibrate from the r3n run log). Engineer-days: 0.5.
- **Expected gain.** Macro-F1 +0.00 to +0.01 (est.). The head was trained on one template family, so an unseen paraphrase is more likely to lower accuracy than raise it. Rewording the caller-side criterion text ("The caregiver says the child does not have X") is the variant with the best chance, because it is closest to the training criteria.
- **Evidence.** Repo: option rotation "buys nothing measurable" on the lexical-plus-Jev probe (README, probe v3). No paraphrase study for this head.
- **Risk.** Dev-B selection over several paraphrases is a multiple-comparison problem on 31 cells. Pre-declare K and the set.
- **Counts as Laya?** Yes, if the same weights and the same head are used, and the prompt file hash is logged as a new prompt version.

## 2. Bangla synonyms and dialect words added to the question

- **Mechanism.** Add the `examples` list for each of the 23 findings with more colloquial, regional and code-mixed words (Chittagonian, Sylheti, Noakhali, Barishal variants listed in `prompts.yaml`, plus Latin-script and English-in-Bangla-script spellings).
- **Cost.** $0. Engineer-days: 1 to 2 for the lists, plus a lexicon check. GPU-h: about 0.3 per dev-B pass (est.).
- **Expected gain.** +0.00 to +0.01 (est.). It attacks the present-recall side only if the synonyms reach real caller wording. The head's invented-present rate (47 on gold-N cells) could rise, because a longer synonym list adds lexical matches. The M6 precision arm points the other way.
- **Source rule.** Synonyms must come from published or engineer-written material, never from dev-B or test text. Quoting dev-B phrasings spends the dev-B signal (the same rule the M3 generator prompt follows). Record the source of every added word.
- **Counts as Laya?** Yes, same weights.

## 3. Question-to-denial linkage by sub-state extraction (zero-training M5)

- **Mechanism.** For each finding, build a short state (about 300 tokens) from the top caller turns with a lexical or lexicon hit, each with the nearest preceding HW turn, in original order. The head then reads the sub-state instead of the full call. This keeps the question adjacent to the answer, which is the M5 claim, but without retraining. Pick sub-states with the lexicon only, never with the model's own probabilities (that would make the subset depend on the answer).
- **Cost.** $0. About 0.5 GPU-h per dev-B pass (est., shorter inputs). Engineer-days: 1 to 1.5.
- **Expected gain.** Absent +0.02 to +0.06, macro +0.01 to +0.02 (est.). Low confidence. The head was trained on full states, so short states are a distribution shift. This is the cheapest test of whether the denial miss is a context-length issue or a link issue.
- **Evidence.** Indirect-answer work says that the indirect answer alone is often insufficient and that context matters (NAACL 2022 "Disentangling indirect answers", via search snippet; NAACL 2024 "Interpreting answers to yes-no questions", [arXiv 2404.16262](https://arxiv.org/abs/2404.16262), abstract). Not a result on this head.
- **Risk.** A lexicon filter misses the cases the model currently misses (paraphrase denials), so sub-states may drop the very evidence needed. Check the count of dropped gold-absent cells before reading results.
- **Counts as Laya?** Yes, provided the lexicon selection is a pre-declared input rule with no model in the loop. If the lexicon from `configs/bangla.yaml` is used, it is a Laya variant that uses the lexical layer for input, which the plan's labelling rule should treat as borderline. Declare it.

## 4. Head-and-tail windows and max over logits (zero-training M1 and M2 variants)

- **Mechanism.** The current window keeps the most recent state and drops the oldest turns. Two cheap alternatives: (a) keep the first and last part of the call (head plus tail, as in the repo-cited "first 128 and last 382 tokens" result), and (b) max-pool the logits over windows, which is M1. A hierarchical max-pool over per-chunk logits is the best single-label option in a clinical-text comparison.
- **Cost.** $0. Under 0.5 GPU-h per dev-B pass (est.). Engineer-days: 0.5 beyond M1.
- **Expected gain.** Present +0.00 to +0.01 macro (est.). The head-and-tail variant matters only if symptom onset is usually in the first turns and the denials and late disclosures are in the last turns. That is testable on dev-B by counting where the dropped gold-present cells sit (count only).
- **Evidence.** Hierarchical max pool over logits, [clinical text classification study (IEEE 9364676)](https://ieeexplore.ieee.org/document/9364676), search snippet. Chunk-level max pooling in [ChunkyBERT, 2026](https://www.nature.com/articles/s41598-026-46646-z_reference.pdf) (search snippet, a different domain). Head-and-tail is cited secondhand in the same paper and not checked against the primary source.
- **Risk.** Same as M1: max over windows raises invented presents. Keep the rule "present only if the same window also contains the lexicon cue" as a pre-declared check, not a tuned one.
- **Counts as Laya?** Yes.

## 5. Weight soup of r3 and r3n (zero training)

- **Mechanism.** Both checkpoints start from the same mmBERT base and the same head recipe. Average their weights (uniform soup, or greedy on dev-B). The result is one network with the inference cost of one model, instead of two forward passes for the seed average.
- **Cost.** $0. Minutes of CPU or about 0.1 GPU-h for the eval pass (est.). Engineer-days: 0.5.
- **Expected gain.** Macro-F1 −0.01 to +0.01 (est.). Model soups help when runs share a starting point, but the paper's BERT text-classification results are mixed: the greedy soup matched or slightly beat the best single model, and the uniform soup collapsed on some tasks ([Wortsman et al., arXiv 2203.05482](https://arxiv.org/abs/2203.05482); [search summary of the paper's appendix](https://arxiv.org/html/2203.05482v1)). Here r3 and r3n differ in their data (noisy copies), so the models may sit in different basins. Check interpolation loss on dev-A before dev-B.
- **Labelling and test policy.** Two real consequences. (a) A soup is a new weight set. Under the plan's own test-read rule (D3), it needs its own single test read, which would be a third test read of Laya-family weights. Decide that with the PI before running. (b) A soup would turn r3n's two-seed average into a single network, which is cleaner for the "single local model" label than a probability average of two networks. The paper should say which the final is.
- **Counts as Laya?** Yes, as a single model, after the test-read decision.

## 6. Calibration fitted on synthetic gen-dev

- **Mechanism.** Fit the temperature (and, if used, per-state bias) on synthetic held-out calls instead of dev-B, so that dev-B stays a clean screen.
- **Cost.** $0. Under 0.2 GPU-h (est.). Engineer-days: 0.3.
- **Expected gain.** Argmax gain 0.00, because a single temperature per question does not change argmax (see section 0). Calibration matters only for the H1 cascade thresholds and for any bias term. Synthetic calibration is likely to be miscalibrated on real calls, because the generator is more regular than real speech.
- **Evidence.** Synthetic data for calibration transfer is reported on image and text benchmarks ([Fill In The Gaps, arXiv 2410.10864](https://arxiv.org/pdf/2410.10864), search snippet, not verified in full). Transferable temperature scaling for noisy text ([AAAI, transferable post-hoc calibration](https://ojs.aaai.org/index.php/AAAI/article/download/26632/26404)) adjusts T from clean to noisy text, which is the closest analogue (spelling noise, not synthetic-to-real). Temperature scaling is less reliable under large covariate shift (search snippet; unverified source).
- **Risk.** Low value for argmax. Useful only as the H1 threshold base. Keep it out of the Laya headline.
- **Counts as Laya?** Yes for calibration. H1 is hybrid regardless.

## 7. kNN interpolation over encoder embeddings of synthetic calls

- **Mechanism.** Embed the training calls (encoder CLS or pooled state plus finding id). At inference, retrieve k nearest synthetic (state, finding) pairs and mix their label distribution with the head: p = λ·p_head + (1−λ)·p_kNN. Analogue: kNN-LM interpolation (Khandelwal et al., 2020; URL not fetched in this pass).
- **Cost.** About 0.5 to 1 GPU-h to embed about 32k synthetic calls once (est.), plus a FAISS-style index on CPU. Engineer-days: 2 to 3. Storage: the index is about 32k × 23 vectors at the encoder width, which is manageable.
- **Expected gain.** Macro-F1 −0.02 to +0.01 (est.). The synthetic pool is template-generated, so nearest neighbours of a real state will be template neighbours, and the kNN term will copy the generator's label habits, including its absent prior. This is the same concern as M13. The classification evidence is weak: the kNN-augmented text classifier of [arXiv 1708.07863](https://arxiv.org/abs/1708.07863) concatenates kNN features before a softmax and reports gains on BiLSTM baselines. It does not interpolate probabilities, so it is not the same method.
- **Risk.** High chance of an absent-side regression (the synthetic absent share is 37% against 2 to 14% in real calls). Would need a prior correction, which is another tuned term.
- **Counts as Laya?** Borderline. It adds a retrieval index at inference. The plan's labelling rule says "no second encoder at inference"; a kNN index is a second component, so label it hybrid unless the PI rules otherwise.

## 8. Test-time training or self-training

- **Mechanism.** Adapt the encoder on the unlabelled calls being scored (entropy minimisation, pseudo-labels).
- **Verdict.** Reject for test. Adapting on unlabelled test calls is a second read of test text before the single read, and it changes weights per call set. On dev-B it is only a screen and would need the same single-read rule. Cost is small (about 1 to 2 GPU-h, est.), but expected gain is near zero on 31 cells and the pseudo-labels inherit the model's confident absent misses, which are the target.
- **Evidence.** None found for this task. The 2024 and 2025 calibration literature covers image shift only in the sources surfaced.

## 9. Lexical veto for clear contradictions (consistency across findings)

- **Mechanism.** Use a deterministic rule to override only the clearest model errors: for example, a finding is set to "not discussed" only if no lexicon cue occurs in any caller turn, or "present" is vetoed when only a negated cue occurs in that same turn. Cross-finding rules (for example, one finding implying another) are weak in this domain and are not proposed.
- **Cost.** $0. Engineer-days: 1 to 2 (rule writing, with the existing negation scope logic in `bangla.py`).
- **Expected gain.** Invented presents: a veto on "present with no cue" could cut some of the 47 gold-N presents (est. −10 to −20 cells on dev-B only if most invented presents lack any cue, which the repo's sample of 8 false presents suggests is not the case: 3 of 8 were lexical or homograph, so the rest had cues). Absent: no gain (the misses are confident and not vetoed by a cue). Net macro +0.00 to +0.01 (est.).
- **Evidence.** The smart reader that gates on the lexicon scored below plain r3n on dev-B, and its gate missed all 9 absent cells with no cue (plan section "Hybrid routing"). That is a warning against cue-gated decisions.
- **Counts as Laya?** No, if the rule overrides the model's output. It is a hybrid; label accordingly.

## 10. Verification question as a second template (same model, different question)

- **Mechanism.** Ask the same head a second, denial-focused question for each finding (for example, "Has the caregiver said the child does NOT have X?") and use it only to move cells from "not discussed" or "present" to "absent" when the two questions agree.
- **Cost.** $0. About 2 forward passes per cell (est., 0.5 GPU-h per dev-B pass).
- **Expected gain.** Absent +0.01 to +0.05 (est.). The head was never trained on a denial-focused question, so its answer to it is uncalibrated. The repo's `noul_instructions` ablation (yes/no form) is the closest existing evidence and it confused "denied" with "never asked" (prompts.yaml comment). That is a direct warning against this idea.
- **Verdict.** Low priority. Keep as a dev-B check only.

## 11. Head-and-tail extraction of symptom evidence sentences (combined check)

Not proposed as a separate arm. It combines idea 3 (sub-states) and idea 4 (head-and-tail). If either wins on dev-B, the combined check is the second run, not a new arm.

## What was checked and rejected

- Reordering turns by recency: already the case (left truncation).
- Dropping host turns globally: changes the input format the head saw; only as the sub-state variant in idea 3.
- Bangla denial-cue lists as gates: the smart reader result (above) shows gating loses cells.
- Per-finding cross-encoder at inference: about 23 times the encoder time (already noted in the architecture note), and it is a retrained model if the head is new.

## Ranked short list (zero training, under about 2 GPU-h each)

| Rank | Idea | Cost (GPU-h / $ / eng-days) | Est. macro-F1 gain | Evidence | Main risk | Still Laya? |
|---|---|---|---|---|---|---|
| 1 | Sub-state extraction, zero-training M5 (idea 3) | 0.5 / $0 / 1 to 1.5 | +0.01 to +0.02 (low confidence) | Indirect-answer work, abstracts | Lexicon filter drops the cases that matter | Yes, declare input rule |
| 2 | Head-and-tail windows and max over logits (idea 4) | under 0.5 / $0 / 0.5 beyond M1 | +0.00 to +0.01 present | Clinical max-pool snippet | Invented presents rise | Yes |
| 3 | Weight soup r3 + r3n (idea 5) | about 0.1 / $0 / 0.5 | −0.01 to +0.01 | Model soups, mixed for BERT | Needs its own test read | Yes, if single model |
| 4 | Paraphrase ensemble (idea 1) | 0.2 to 0.5 per paraphrase / $0 / 0.5 | 0.00 to +0.01 | Repo: rotation gave nothing | Dev-B multiple comparisons | Yes |
| 5 | Synonym and dialect list (idea 2) | about 0.3 / $0 / 1 to 2 | 0.00 to +0.01 | None | Invented presents | Yes |
| 6 | Denial-focused second question (idea 10) | about 1 / $0 / 0.5 | +0.00 to +0.02 | Warning from yes/no ablation | Head uncalibrated on this question | Yes |
| 7 | Lexical veto (idea 9) | 0 / $0 / 1 to 2 | 0.00 to +0.01 | Smart-reader warning | Hybrid | No |
| 8 | Calibration on synthetic gen-dev (idea 6) | under 0.2 / $0 / 0.3 | 0.00 (argmax); matters for H1 | Transfer snippets | Miscalibrated on real | Yes |
| 9 | kNN interpolation (idea 7) | 0.5 to 1 / $0 / 2 to 3 | −0.02 to +0.01 | Weak, different method | Prior copying | Borderline |
| 10 | Test-time training (idea 8) | 1 to 2 | about 0 | None | Test read before single read | Reject for test |

Recommended order: ideas 1 (sub-state check) and 2 (head-and-tail) on dev-B first, since they test the length mechanism at no cost. Then idea 5 (soup) only after the PI decides the extra test-read question. Everything else is inside noise or hybrid.

## Protocol notes for the PI

1. Declare every inference variant (sub-state rule, head-and-tail rule, paraphrase set, synonym list, soup) before scoring dev-B. Log the prompt file hash for each.
2. A soup is a new model; a third test read of Laya-family weights needs approval (D3).
3. Dev-B cannot separate gains below about 8 net absent cells. Report continuous scores (mean p(absent) on gold-absent cells) next to the discrete counts, as the M3 to M6 rule already says.
4. Source any new Bangla words from literature or engineer lists, not from dev or test text.

## Gaps

- Did not verify the Khandelwal kNN-LM paper or the Sun et al. head-and-tail result from primary sources in this pass.
- The Fill In The Gaps and ChunkyBERT results are from search snippets only.
- No cost was measured. All GPU-hour figures are estimates to calibrate against the r3n logs.
- Whether the lexicon sub-state filter (idea 3) drops gold-present cells was not counted; that needs a counts-only run on dev-B.
- Did not check the models directory for the r3 and r3n checkpoint files or their architectures; the soup feasibility claim assumes they share the base and head layout.
