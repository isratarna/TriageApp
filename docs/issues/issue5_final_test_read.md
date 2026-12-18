# Issue 5: the last read of the test split (final model and all baselines)

**Written 17 Dec 2026, before any run. Approved by the PI on 17 Dec 2026** (gate G5, comment on issue #14) as written at commit `4d5f12b`.
Since then only this paragraph, the "Where" answer under Recognisers and the "Deviations" section at the end have changed. The PI's other
answers: the test calls, both answer keys and the saved rows come from the private dataset repo; BanglaBERT and XLM-R are included, and
are left out only if their weights cannot be reached on the day.

**What.** The final mmBERT-small model is scored once on the 110 scored test calls, next to the baselines. Earlier reads of this split:
13 Dec (final model choice), 15 Dec (T2, `issue4_t2_local_asr_test.md`). This is the last one.

**Nothing will be changed after the numbers are seen:** no model, seed, threshold, text cleaning, condition or table. Every row
below is reported, whatever it shows. The model was chosen on dev sets only, before this read (`docs/decisions.md`).

## Readers

| Reader | Checkpoint | New run or saved rows |
|---|---|---|
| **Final model** (headline) | `mmbsfin-s0`, `-s1`, `-s2` averaged; Kaggle `bojackhorsemanonna/t11-mmbs-final` | new |
| Laya r3n | `r3n-s0`, `-s1` averaged; Kaggle `aalveeaarham2003/laya-r3n` | saved rows for clean, asr-0.15, local-asr; new for `asr-indic` and `asr-current` |
| BanglaBERT, XLM-R base (T5b) | 3 seeds each, averaged; Kaggle kernel `t5b-bert` | new, clean and asr-0.15 only |
| Lexical layer | code, no weights | saved rows for clean, asr-0.15, local-asr; new for `asr-indic` and `asr-current` |
| Jev | hosted | saved rows (clean, asr-0.15); not run again |
| Hosted LLMs, Laya before fine-tuning | as in `docs/benchmarks.md` T1 | saved rows; not run again |

- The final model is run plain, without the language layer: that is how it was chosen.
- If the T5b weights are not available on the day, those two rows are left out, and that is decided before any test number is seen.
- Single seeds of the final model are printed under the main table. `mmbsfin-s1` is the one file used on the page and the phone.
- The quantised phone file is **not** run on test: it is reported on dev only (T12).
- Number answers are **not** scored: real calls have no number labels.

## Conditions

| Name | Text | Where it runs |
|---|---|---|
| `clean` | de-identified dataset transcript | B's laptop, CPU |
| `asr-0.15` | the same with 15% of words garbled (seed as in the first read) | B's laptop, CPU |
| `local-asr` | current recogniser, the saved text used in T2 | B's laptop, CPU |
| `asr-indic` | **Indic-Transcribe** (`bodhan-ai/indic-transcribe-core`), the winner of #18, without speaker labels | B's laptop, CPU |
| `asr-current` | current recogniser run again on the same clips as `asr-indic` (`current-rerun` in #18) | B's laptop, CPU |

- `asr-current` is there because the saved `local-asr` text covers more audio than the call itself (`docs/benchmarks.md` T24). The
  two recognisers are therefore compared on the same clips: `asr-indic` against `asr-current`. `local-asr` only continues T2.
- Recogniser text is not de-identified, so it is never sent to a hosted model and the readers run on the laptop. That is why Jev has no
  such row.
- In recogniser text without speaker labels every segment counts as the caller's, as in T2.

## Recognisers

The text of the test calls from `asr-indic` and `asr-current` does not exist yet. It is made once with `experiments/t24_recognisers.py`, with the
models and settings of #18 (C's job; Indic-Transcribe took 5.9 s per audio minute on a T4, the current one 6.0 s on Kaggle's CPU). The script
refuses test calls today; it gets an option for this one job.

**Where (PI, 17 Dec 2026):** a private Kaggle dataset on C's account, shared only with B and A. C transcribes the test clips with both
recognisers and the settings of #18. The dataset and the kernel outputs are deleted when the read is done, and that is recorded here.
This extends gate G1b to the test audio for this one job only.

## Tables

All with macro-F1, 95% CI from 2,000 resamples of calls, missed-present and false-absent rates, under both answer keys (the
3-LLM vote, which is the main key, and Opus 5.5).

1. Clean: every reader, paired difference against the final model.
2. Each other condition: every reader that has it, paired difference against the final model.
3. The final model in every condition, paired difference against its own clean row, and `asr-indic` against `asr-current`.
4. Final model: F1 per state, calibration (ECE, Brier), and the review cut-off with the limit already fixed on dev-A (0.990, T11).

**Main comparisons, fixed now:** final model against Laya r3n, and final model against Jev, clean text, vote key. A difference counts
as shown only if its 95% CI excludes 0. With 20 absent cells in the split, small differences will not be resolved.

## Commands

```
python -m triage bench --set real-test --readers bert --checkpoint <mmbsfin-sN> --conditions clean asr-0.15 local-asr --name final-mmbsfin-sN--real-test
TRIAGE_ASR_DIR=<indic or current folder> python -m triage bench ... --conditions local-asr --name final-mmbsfin-sN-<indic|current>--real-test
python experiments/rescore_opus.py ...      # Opus key, same rows
python experiments/final_table.py --set real-test --ref <final model> <folders>
python experiments/calibration.py ...
python experiments/review_cutoff.py ...
```

**Outputs.** `runs/bench/final-*--real-test` (rows), `runs/final-test/` (tables), a section in `docs/benchmarks.md` and the README results.
Cost: no hosted calls; GPU time only for transcribing with Indic-Transcribe (estimate: under 1 hour).

## Deviations

Written before any reader in this plan was run:
- **Two stages.** The conditions `clean`, `asr-0.15` and `local-asr` are run now. `asr-indic` and `asr-current` are run when C hands over the text of the
  test audio. Nothing in the plan changes between the stages, whatever the first one shows.
- **One check outside the plan.** The lexical layer was run again on `clean` and `asr-0.15` to prove that the test calls received on 17 Dec are the ones the
  saved rows were made from: all 2,523 cells have the same answer key and the same output in both conditions. The saved rows are the ones reported.

Written on 18 Dec 2026, after C handed over the text and before any reader in stage 2 was run:
- **Two calls without audio.** `DHNwK8N74wE_01` and `YyJqiOCUBYg_01` (both scored) have only `.srt` files in the dataset repo, so C could not transcribe
  them (#14). The `asr-indic` and `asr-current` rows are scored on the **108 scored calls that have audio** (C's option 1), and every paired difference
  that involves them uses the same 108 calls. Option 2, the saved `local-asr` text for those two calls, was not taken: these rows exist to compare
  the recognisers on the same clips.
- **How the rows are made.** `bench` names the rows `local-asr` whatever folder `TRIAGE_ASR_DIR` points to, and it stops at a call missing from the
  folder. So each run reads a copy of C's folder in which the two calls hold their saved `local-asr` text. Their rows are deleted before any score is
  computed, and the condition is renamed to `asr-indic` or `asr-current`.
- **Laya r3n runs on the laptop for the first time in this read** (its earlier rows came from Kaggle). Before the test rows, seed 0 is run on dev-B on
  the laptop and compared with Kaggle's dev-B rows.

Stage 2 ran on 18 Dec 2026, once, as written above: 12 runs (final model 3 seeds, Laya r3n 2 seeds, lexical layer; two texts each). The Laya
check on dev-B: the laptop gives Kaggle's answer in all 2,641 cells (largest probability difference 0.016). The two calls without audio gave
exactly their stage-1 rows for every reader, and were then deleted. Results: `docs/benchmarks.md`, "Stage 2".
- **Deletion of the test audio and text on Kaggle** (C, `nowshinanamikaurmee/t24-test-audio` and the kernels `t24-test-recognisers`,
  `t24-test-current-recogniser`): asked on #14 on 18 Dec; C confirms there when done. B's local copy (`runs/t24-test`, `runs/t24-run`) is not committed.
