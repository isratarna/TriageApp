# Truncation check (coordinator, 2026-12-13)

Method: tokenised every real call with the fine-tuned checkpoint's tokenizer (`models/laya-ft-grammar-s0/tokenizer`,
same text join as `experiments/error_analysis.py`), marked calls over 768 tokens ("long", left-truncated by Laya),
averaged r3n seeds 0 and 1 at probability level per cell (clean condition), argmax. Dev splits only; test not touched.
Script: scratchpad trunc.py (not in repo). Counts only; no call text.

| split | calls long / short | present recall long | present recall short | absent recall long | absent recall short | invented present long | invented present short |
|---|---|---|---|---|---|---|---|
| dev-A | 3 / 116 | 4/5 | 142/176 | 0/0 | 1/3 | 1/63 | 19/2487 |
| dev-B | 16 / 99 | 23/47 (49%) | 118/148 (80%) | 7/8 | 12/23 (52%) | 3/310 | 10/2105 |

Findings:
- **Truncation is NOT the cause of missed absents.** On dev-B the 2-seed r3n finds 7 of 8 absents in long calls but only
  12 of 23 in short calls. Absent misses happen in calls Laya sees whole.
- **Truncation IS a big cause of missed presents.** dev-B present recall is 49% in long calls vs 80% in short calls;
  long calls hold 47 of 195 dev-B present cells (24%). Fixing the window could add roughly 10-15 present hits on dev-B
  (inference: if long-call recall rose to the short-call rate, 0.80*47 ≈ 38 vs 23).
- Combined with the internal diagnosis (9 of 10 missed absents read as not discussed with p(N) ≥ 0.93; only 1 missed
  absent with p(A) > 0.2): Laya sees the denial but does not link it to the finding — most likely the short "no" answer
  to a doctor question, or a blanket denial, i.e. a cross-turn question→answer link the encoder has not learned from
  the synthetic data. Hypothesis, to verify by reading the 11 dev-B misses locally (never copied into notes).
- So absent and present need different fixes: absent = training signal for question→short-answer denials (data and/or
  input design); present = longer window / chunking.
