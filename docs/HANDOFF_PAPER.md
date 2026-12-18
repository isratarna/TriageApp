# Handoff: editing the paper (13 Dec 2026)

Start a new session with: *"Read docs/HANDOFF_PAPER.md, then use the paper-edit skill."*

## State

- **The paper is complete**: `docs/paper/paper.pdf` (9 pages after the 13 Dec rewrite of title, abstract and contributions; prep notes in `docs/paper/SUPERVISOR_PREP.md`), two-column A4, built from `docs/paper/paper.html`.
  `docs/paper_draft.md` holds the same content as working notes, with the run file behind each number.
- **All results are final.** The test split and probe v3 were each read once per model: r3 first, then r3n
  (Kaggle `laya-final-r3`, `laya-r3n-posthoc-test`); do not run anything else on them. **Done 13 Dec (later session): the paper now presents r3n as final** (abstract, Table 3, Figure 2, §6.1, §6.3,
  §6.5, Table 7, conclusion). Still open: r3n probe-v3 table; update the Claude Doc and GitHub issue #2.
- **Final model: r3n** (round 3 + noisy transcription copies, `laya-r3n`, seeds 0-1 averaged, plain reader), by the
  PI's decision on 13 Dec 2026 (see "Final-model change" below). Test: 0.833 [0.747, 0.897] clean, 0.825 [0.743,
  0.887] with asr-0.15. r3 (round 3 without noisy copies, 3 seeds, 0.825) was tested first and stays in the paper.
  Decision log: `docs/issues/issue1_data_and_final_eval.md`.
- Supervisor report (Claude Doc): https://claude.ai/artifact/CRyEG3yFZHURL9BJoXMPqD (updated with test results).
- GitHub: results posted on issue #2; #3 and #4 closed.

## Final-model change: write it exactly this way (first task of the editing session)

The PDF currently presents r3 as final. Change it to **r3n as the final model**, transparently:

1. **Order of events, stated in §6.3:** r3n (§4.4 noisy copies) was still training when the paper deadline came, so it
   was removed from the choice and r3 was tested (0.825). r3n then finished; applying the pre-registered dev-B rule
   to it selects it (dev-B 0.810 vs r3's 0.771 on the same two seeds, also above r3's 3-seed 0.798). It was then
   tested once (0.833). Suggested sentence: *"The noisy-copies arm finished training after the test split was first
   read. Applying the pre-registered dev-B rule to it selects it (0.810 against 0.771 on matched seeds), so it is our
   final model; its single test run gives 0.833. The round-3 model without noisy copies, tested first, scored 0.825."*
2. **Headline numbers (abstract, §6.1, conclusion, Figure 2, Table 3):** r3n clean 0.833 [0.747, 0.897], vs Jev
   −0.073 [−0.165, +0.008] (not significant), vs lexical: compute with `experiments/final_table.py --ref laya-ft` on
   the r3n dirs (not yet run); asr-0.15 0.825 [0.743, 0.887], vs Jev −0.020 [−0.103, +0.058]. Keep r3's rows
   (0.825 clean, 0.794 asr) labelled "round 3 without noisy copies (tested first)".
3. **Main finding to add:** noisy copies make the reader robust to recognition noise: r3n loses 0.008 under
   asr-0.15, r3 loses 0.031; matched-seed gains +0.057 [+0.007, +0.107] clean and +0.044 [+0.009, +0.087] noisy.
4. **Caveats to state:** r3n has 2 seeds (seed 2 stopped at the end of training, no error logged); compare it with
   r3 only on matched seeds, since r3's own 2-seed average is 0.776 against its 3-seed 0.825.
5. **Numbers still to compute from the r3n dirs** (`runs/kaggle-r3n-posthoc/runs/bench/r3n-s*--real-test`): test
   confusion counts (present found / invented), Bangladesh vs Kolkata (`experiments/by_variant.py`), latency,
   probe-v3 table (`final_table.py --set probe-v3`). Redraw Figure 2 with
   `experiments/test_figure.py` after adding r3n to the table it reads.
6. Update the supervisor report (Claude Doc) and post the change on GitHub issue #2.

## Open items for the editing session

| Item | Notes |
|---|---|
| Author names, order, affiliations | Names in the paper (PI, 13 Dec): Aalvee Aarham, Israt Jahan Arna, Noushin Anamika, Tanjila Broti (supervisor, last). PI typed "Aahram": confirm spelling. Affiliations and corresponding author: ask. |
| Noisy-copies arm (`laya-r3n`) | **Finished, dev and post-hoc test results in, not yet in the paper.** Seed 2 failed at the last training steps (no error logged). Dev (2 seeds each vs r3): dev-B 0.810 vs 0.771 (+0.039 [+0.009, +0.071]); dev-A 0.676 vs 0.669. **Post-hoc test** (PI asked after r3's test was read; logged before results): clean 0.833 [0.747, 0.897] vs r3's same 2 seeds 0.776 (+0.057 [+0.007, +0.107]), vs Jev −0.073 [−0.165, +0.008] (not significant); asr-0.15 0.825 vs 0.781, vs Jev −0.020 [−0.103, +0.058]; noise costs it 0.008 vs r3's 0.031. Sources: `runs/select-r3n.md`, `runs/r3n-vs-r3-test-clean.md`, `runs/r3n-vs-r3-test-asr.md`, `runs/final-table-real-test-r3n.md`; log in `docs/issues/issue1_data_and_final_eval.md`. Put in the paper as a clearly labelled **post-hoc** result (r3 stays the headline, chosen before the test); compare it only with r3's same two seeds, since r3's 2-seed average (0.776) is below its 3-seed 0.825. |
| CPU latency | Not measured (Kaggle's two GPU sessions were busy). Job file ready: `experiments/kaggle_jobs/issue1_cpu.json`; push with `bash experiments/kaggle_push.sh aalveeaarham2003 experiments/kaggle_jobs/issue1_cpu.json full` once a session is free. Optional. |
| Reviewer pass | Use the paper-edit skill's reviewer loop (peer-review + scientific-critical-thinking). No new experiments. |
| Venue formatting | No venue chosen. If one is, its official template is LaTeX; no LaTeX is installed here (Overleaf, or `tectonic`, would be needed). |
| Future work already named in the paper | Human or stronger-model labels (`experiments/prompts/opus_labeller.md`, not run), real speech via a local recogniser, native-speaker dialect data, the r3n evaluation. |

## Skills available in this repo (`.claude/skills/`)

- `paper-edit` (this project): files, number sources, build/check commands, rules, reviewer loop.
- `scientific-writing`, `literature-review`, `scientific-brainstorming` (added 13 Dec 2026), `peer-review`,
  `scholar-evaluation`, `scientific-critical-thinking`: all from K-Dense-AI/claude-scientific-skills, MIT. The
  literature-review scripts that called paid OpenRouter image models were removed (`LOCAL_CHANGES.md`).

## Rules that still apply

No fabricated numbers or citations; no real-call text; real calls never training data; test read once; never
print API keys; caveats (LLM labels, optimistic dev, simulated noise, no clinician) stay in the paper.
