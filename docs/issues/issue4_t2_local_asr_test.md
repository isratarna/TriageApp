# Issue 4: T2, real offline speech recognition on the test split (a new test read)

Logged 15 Dec 2026 before any reader ran on this text. PI go-ahead given 15 Dec 2026 (overnight session).

**What.** The final model (Laya r3n, seeds 0 and 1 averaged, as in the paper) and the lexical layer read the offline
Bangla Conformer transcripts (`work/local_asr/<call>.json` in the dataset repo, origin/main, merged 13 Dec 2026) of the
110 scored test calls. Gold labels unchanged (3-LLM vote; Opus key reported too). Condition name `local-asr`.

**Fixed before running.**
- Each recogniser segment becomes one turn. The recogniser gives no speaker labels, so every segment is tagged `CG`
  (caller); the health worker's lines are therefore read as caller lines. This is a known handicap of a diarisation-free
  pipeline and is reported, not corrected.
- Readers: `laya-ft` and `laya-ft-smart` (r3n-s0 + r3n-s1, laptop CPU, fp32), `lexical`. Run once; no change to the
  model, threshold or condition after seeing the scores.
- **Jev is not run** on this text: the recogniser output is not de-identified (it contains caller names), and Jev is a
  hosted service. Jev needs the same de-identification step as the clean transcripts first (left for the PI).
- Word disagreement between the recogniser and the dataset transcript (`transcript_dataset`, itself Gemini or YouTube
  captions, not a human reference) is reported as a word error rate against that transcript.
- Offline pipeline time per call = recogniser decode seconds (from the JSON, `decode_sec`, measured on the machine that
  ran it) + Laya CPU latency on this laptop (i5-1145G7, 16 GB).

**Outputs.** `runs/bench/t2-r3n-s{0,1}--real-test` (rows), `runs/t2/` (tables), summary in `docs/benchmarks.md`.
