# Team plan (agreed with the PI, 15 Dec 2026)

Task details: [PLAN_V2.md](PLAN_V2.md) (T numbers). Every result goes into [benchmarks.md](benchmarks.md).
Each task below is a GitHub issue with full instructions, labelled `member: B` or `member: C`.

## Roles

| Member | Accounts | Stream |
|---|---|---|
| **A, lead (PI)** | own Kaggle, OpenRouter (Jev) | Handover, decisions at each gate, merges pull requests, checks every number against its run folder, plans next work. Runs nothing. |
| **B, models and app** (Israt Jahan Arna, `isratarna`) | own Kaggle | mmBERT vs Laya, new Laya, final model training, int8/ONNX, CPU speed, guideline rules, web app, final test read |
| **C, Azure, speech and data** (Noushin Anamika Urmee, `urmee111`) | own Azure ($50 cap) + own Kaggle | Every LLM call; speech-recognition fixes; new training data; English data (T5); triage study (T6) |

B and C never wait on each other directly. They hand over only through files merged by A:
C's training data (C4, C5) -> B's final training (B4); B's guideline rules (B3) -> C's triage study (C7);
A's model choice (gate G2) -> B4 and C6.

## Final model and way of working (PI, 16 Dec 2026)

- **Final model: mmBERT-small** (T22 recipe) with number answers, quantised for phones and low-end CPUs
  (issues #11, #12). Laya r3n is a baseline. Reasons and conditions: `docs/decisions.md`.
- **Teammates decide and merge themselves.** Take the recommended option, log it in `docs/decisions.md`, merge your own
  PR when tests pass and every number names its run folder. Stop for your human only for: person-only tasks,
  more money or GPU hours than the issue's budget, the final test read (#14), privacy rules. A audits later.

## Rules for everyone (and their Claude)

1. **Test split: never.** No reader, analysis or tuning on test calls. The dataset repo holds test calls too: skip
   every call whose split is `test`. The one final test read (B7) runs only after A approves, logged in
   `docs/issues/` first.
2. Real calls are never training data, never go to the generator, never appear in the paper.
3. LLM calls only through Azure (C's account). OpenRouter is for Jev only, and only A holds that key.
4. Keys go in `.env`, typed by the human. Never in chat, issues, commits or logs. Claude never prints a key.
5. Branch from `overnight-2026-12-15` as `b/<task>` or `c/<task>`; open a pull request into `overnight-2026-12-15`.
   `runs/` is git-ignored: never commit it (bench rows contain call text).
6. Every result: a section in `docs/benchmarks.md` naming the run folder behind each number. No number without a file.
7. A choice rule is written in the issue or plan **before** the first result it judges.
8. Stop and ask the human (who asks A if needed) before: spending money beyond the issue's budget, using more
   Kaggle GPU hours than the issue says, reading anything from the test split, or changing a rule.

## Handover (done 16 Dec)

Files are on private GitHub releases; download them yourself, never commit them:
- `gh release download handover-2026-12-16 --repo Aalvee-Aarham/bengali-patient-calls-dataset -p dev-handover.zip`:
  de-identified dev-A/dev-B calls (`data/real/calls.jsonl`, no test) and dev bench rows (Laya r3n, BanglaBERT/XLM-R,
  Jev/lexical/LLM baselines).
- `gh release download handover-2026-12-16 --repo Aalvee-Aarham/realtime-triage -p lindvall-handover.zip`: Lindvall
  English benchmark outputs (`runs/lindvall/`) and the benchmark itself (`cache/lindvall/`).
Unzip at the repo root. B and C are collaborators on both repos.

## Order of work

| Phase | B (models and app) | C (Azure, speech and data) |
|---|---|---|
| 1 | **B0** setup · **B1** T22 mmBERT-small/base vs Laya r3n · **B2** T21 new Laya 0.5/0.6 check, long calls · **B3** T15 guideline rules · **B6** T14 web app (starts now with r3n) | **C0** setup + Azure · **C1** T17 generator + T4c Lindvall LLMs · **C2** T24 error analysis + real error rate · **C3** T24 other recognisers |
| gate G2 | A picks the main model by the rule in B1 | |
| 2 | **B4** T11 improve and retrain the chosen model, with C's merged data | **C4** T24 realistic-noise training text + sound-alike spellings · **C5** T11 new generated data · **C6** T5 English data · **C8** mmBERT-small accuracy arms (all new data) |
| 3 | **B5** T12/T13 ONNX int8 + CPU speed · **B7** final test read | **C7** T6 triage-decision study |
| later | A with Claude: T10 paper, T19 release. T9 skipped, T23 dropped. | |

## Gates (A decides)

| Gate | Asked in | Decision |
|---|---|---|
| G1b | C2, C3, C7 | **approved 15 Dec** with conditions (comment on #17): dev-call audio and text to C's own Azure and a private Kaggle dataset only; never test; delete the Kaggle audio after #18 |
| G2 | B1 | **changed 16 Dec (#8): final model = mmBERT-small** (post-result decision; was: Laya r3n on 0.6.0) |
| G3 | B4 | **pre-approved:** up to 12 Kaggle GPU-hours |
| G4 | B5 | **pre-set rule in #12** (lossless variant everywhere; else phone build may lose <= 0.01) |
| G5 | B7 | the one final test read: **approved 17 Dec** (comment on #14); stage 1 run 17 Dec, the other recognisers' text is still to come from C |

## Issues

| Code | Issue |
|---|---|
| A0 | #6 |
| B0 | #7 |
| B1 | #8 |
| B2 | #9 |
| B3 | #10 |
| B4 | #11 |
| B5 | #12 |
| B6 | #13 |
| B7 | #14 |
| C0 | #15 |
| C1 | #16 |
| C2 | #17 |
| C3 | #18 |
| C4 | #19 |
| C5 | #20 |
| C6 | #21 |
| C7 | #22 |
| C8 | #27 |
