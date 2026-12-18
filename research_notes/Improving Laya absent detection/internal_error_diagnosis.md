# Internal diagnosis: why fine-tuned Laya (r3n) misses "absent"

Scope: existing run outputs only (runs/, data/ manifests and pools, cache/, src/triage/, docs/paper_draft.md, runs/error_tags_dev_b.md). No model was run, no API or Kaggle call was made, and no repo file was changed. No real-call text, case IDs or evidence strings are recorded here. Numbers are counts, probabilities and categories.

Limits of this pass: Bash was unavailable (a hook rewrote every Bash call and the classifier would not review it), so there was no Python. That means no tokenizer run, no script-based joins, and no per-labeller vote check. Those items are listed under Gaps.

Labels in tables: P = present, A = absent, N = not discussed. The confusion-matrix order is gold P/A/N in rows and predicted P/A/N in columns. The probability vector order is [P, A, N], which matches the confusion rows.

## 1. Absent cells per split

| Split | Gold-absent cells | Cells per reader | Stated labels (P+A) | Absent share of stated | Source |
|---|---|---|---|---|---|
| dev-A (real) | 3 | 2,734 | 184 | about 1.6% | rows files; paper §5.1 |
| dev-B (real) | 31 | 2,641 | 226 | about 14% | rows files; paper §5.1 |
| test (real) | 20 | about 2,700 | 189 | about 11% | r3n confusion; paper §5.1 |
| gen-dev (generated) | 119 | 2,737 | n/a | n/a | rows files (238 across 2 readers) |
| probe (hand-written) | 15 | n/a | n/a | n/a | rows files (30 across 2 readers) |

- dev-A has only 3 gold-absent cells per reader. Its absent recall (1 of 3) has no statistical value. Dev-B is the only usable dev split for absent.
- Dev-B recall for absent, plain reader, by seed: 0.645 (seed 0) and 0.581 (seed 1). Smart reader: 0.516 and 0.548. Test, seed 0, plain: 0.60. Test, seed 1, plain: 0.65.
- With 31 cells, the 95% Wilson interval for 20/31 is about [0.47, 0.79]. Differences of a few cells are not separable.

### Training data

- Template set (data/synth/manifest.json, train): 15,079 stated labels, of which 9,450 present (62.7%) and 5,629 absent (37.3%). Not-discussed cells are not counted in that manifest. In src/triage/finetune.py the generator adds up to 4 not-discussed questions per call.
- LLM-written rounds: the pool files record the number of calls containing at least one absent label, not label counts. Lines with absent / total lines: pool.jsonl 705/800; pool_v2 161/199; pool_v3 309/627; pool_noisy 2,108/2,920. These are line-level approximations, so treat them as rough.
- pool_v3 manifest: 627 calls kept (554 train, 73 dev). Its stated purpose was to target error kinds from the round-1 model: blanket denial, persisting, compound cold, general questions, near misses.

Verdict on under-representation: absent is not under-represented in training. In the template data it is about 37% of stated labels. The real calls have 2% to 14% absent among stated labels. So the model sees more absent than real calls contain, and the misses are not a prior problem. The more likely cause is a phrasing gap between templated denials and how real callers deny things. This is a hypothesis, not tested here.

## 2. Plain reader (laya-ft, clean), dev-B, seed 0

Confusion rows gold P/A/N, columns predicted P/A/N: [[145, 5, 45], [1, 20, 10], [47, 10, 2358]].

- Absent found: 20 of 31. Missed: 11 (10 predicted N, 1 predicted P).
- False absent: 15 (5 from gold P, 10 from gold N).
- False present on gold-N cells: 47 of about 2,415 (1.9%). Dev-A, same reader: 37 of about 2,550 (1.5%).

Missed absents by probability:
- 9 of the 10 misses predicted N have p(N) of 0.93 or higher. The reader is confident in its wrong answer.
- Absent as second-highest class: 1 of 11 has p(A) above 0.2 (0.21, the predicted-P case). The highest p(A) among the N-predicted misses is 0.149.

### Would a per-class bias or threshold shift recover absents?

- Non-absent gold cells with p(A) at or above 0.2: 18 for the plain reader and 13 for the smart reader.
- Any threshold that brings in the one recoverable missed absent (p(A) of 0.21) also brings in cells that are not absent, and most of the 18 are already in the false-absent count. The likely net gain is at most 1 cell. This is a dev-B-only result and the test split was not used.

## 3. Smart reader (laya-ft-smart, clean), dev-B, seed 0

Confusion: [[136, 4, 55], [6, 16, 9], [15, 0, 2400]]. Absent found: 16 of 31.

Key mechanism: the lexicon layer gates which cells reach the model.
- About 93% of smart-reader cells carry the same fixed output vector, with p(A) = 0.02 and p(N) = 0.96. This holds on dev-A (2,552 of 2,734) and dev-B (2,461 of 2,641). The plain reader never produces it. So for most cells, the smart reader's answer is a default, not a reading.
- Of the 31 absent cells, 22 have lexicon evidence attached and 9 do not.
  - All 9 without lexicon evidence are predicted N with the fixed default vector. Those 9 are the entire N-error group for the smart reader.
  - Of the 22 with evidence, 16 are read correctly as absent and 6 are read as present (lexicon cues of both polarities appear; 7 evidence arrays contain a present-polarity cue).
- The Jev smart variant also finds 16 of 31 absent (same as Laya smart). The shared ceiling points to the lexical gate, not the model, as the limit for smart variants.

Implication: the smart reader's absent problem is a coverage problem in the lexicon gate. Denials and indirect phrasings with no cue are never sent to the model.

## 4. Comparison with Jev (dev-B, plain, clean)

Jev confusion row for gold absent: 26 of 31 found (5 missed: 4 to N, 1 to P).

Cell-level overlap (31 gold-absent cells, same cells in both readers):
- Both wrong (3 cells): two predicted N, one predicted P. Both readers agree these are hard.
- Laya wrong, Jev right (8 cells): 7 of the 8 are cells where Laya predicts N at 0.93 or higher; the eighth is at 0.74. Jev gives these 0.60 to 1.00 for absent.
- Jev wrong, Laya right (2 cells): both predicted N by Jev; p(A) is 0.22 on one and 0.09 on the other.
- Discordant pairs 8 vs 2. Exact binomial two-sided p is about 0.11. Not significant at 0.05 on 31 cells with one seed.

Hard shared cells: the 3 cells both readers miss are the main candidates for a gold-label audit. The error-tag file (runs/error_tags_dev_b.md) also flags one gold-absent cell as uncertain ("label_disagreement (uncertain)"). An audit is needed before any conclusion about label noise.

## 5. Missed absents: linguistic form

Not fully done. Categorising the form of each missed absent needs reading the call text. This pass did not do that, to keep text out of the notes.

What is available without reading call text:
- Error tags from the paper's dev-B sample (runs/error_tags_dev_b.md, 30 errors from the round-1 reader with the layer, 4 of them gold absent): 2 negation (a denial the reader did not catch, including a broad denial), 1 speaker or context (the host's question is read as the statement, and the caller's denial is ignored), 1 label disagreement (uncertain).
- Smart reader: 9 of 9 misses have no lexicon cue. This is the "indirect description" group.
- Plain reader: 9 of the 10 N-predicted misses have p(N) of 0.93 or higher. The model does not hedge on these.

## 6. Invented present (dev-B, for comparison)

- Plain reader: 47 false present on gold-N cells on dev-B (1.9%), and 37 on dev-A (1.5%). Jev plain: 10 on dev-B. Smart reader: 15 on dev-B.
- The plain reader over-calls presence about 4 to 5 times as often as Jev on the same dev-B cells, and more than the smart reader. That makes precision on present the bigger gap for the plain reader, while absent recall is the gap for the smart reader.
- Error-tag sample, 8 false-present errors: 3 lexical-match or homograph errors, 3 label disagreements, 2 speaker or context errors.
- Test invented present (25 on the r3n confusion) was not analysed here, to respect the dev-only rule for thresholds.

## 7. Window and position (not computed)

Status: not computed in this pass.

- Paper §5.1: 24 calls exceed the 768-token window (dev-A 3, dev-B 16, test 5). This is the best available figure.
- A character-length proxy from data/real/calls.jsonl (345 of 354 lines at least 2,000 characters; 155 at least 4,000; 5 at least 8,000) cannot be turned into tokens without the mmBERT tokenizer. It also cannot be squared with the paper's 24, so it was not used.
- cache/laya holds 26 entries flagged context_truncated. These are zero-shot Laya cache entries, not r3n outputs, so they do not answer the question either.
- Position of absent evidence: the smart-reader evidence arrays carry a turn index for each cue. That gives positions for the 22 smart-evidence absent cells only, not for the missed cells. Not joined in this pass.
- Hypothesis (untested): the plain reader sees the whole call up to 768 tokens, so long-call truncation is a more likely cause of its misses than of the smart reader's. The smart reader's focused state is short, so truncation should matter less for it. Its misses are mainly the gate.

Next step (local, not run here): tokenize each dev-B call with the mmBERT tokenizer, mark calls over 768 tokens, and join with the 31 gold-absent cells by call and finding. Report how many missed absents fall in truncated calls, and the turn position of each absent statement relative to the window start.

## 8. Gaps

- Per-labeller votes for absent cells: calls.jsonl has no per-labeller field (no matches for vote or labeller keys). data/real/label_sheet.xlsx is binary and was not read. Agreement on absent cells is unknown.
- Label counts for each LLM round: only line-level approximations are available.
- Linguistic-form categories for all 11 plain misses: needs a supervised read of call text, which was out of scope here.
- Truncation and position for missed absents: needs the tokenizer (see §7).
- Multiple seeds for Jev: only one run per reader on dev-B.

## 9. Summary

1. The absent problem is concentrated in dev-B (31 gold-absent cells). Dev-A has 3, so dev-A numbers carry no weight.
2. Plain reader: 11 of 31 missed, mostly with confident N. A bias or threshold shift is not a fix on dev-B. At most 1 cell is recoverable without adding false absents.
3. Smart reader: 9 of 15 misses come from the lexicon gate, where the reader returns a fixed default and the model never runs. The 6 others are read as present.
4. Jev shows the same ceiling for smart variants (16 of 31), so the gate is the shared bottleneck. Jev's plain variant finds 26 of 31, and 8 of the 11 plain Laya misses are cells Jev gets right. The difference is not significant on 31 cells.
5. Absent is over-represented in template training (37% of stated labels), not under-represented. The misses look like a phrasing gap on real calls. Hypothesis, not tested here.
6. Next steps, in order: (a) audit the 3 shared-miss cells for gold label quality; (b) add denial and indirect cue coverage to the lexicon gate and re-check the default-vector rate; (c) run the tokenizer over dev-B to test the truncation hypothesis for the plain reader.
