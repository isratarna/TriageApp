# Data, real-call evaluation and final model choice (PI's machine)

> **API keys and credit (PI decision, 2026-12-11).** No paid Gemini key is used anywhere in this project.
> All LLM work uses only:
>
> - the PI's **one free Gemini key**, for synthetic text only and within its free limits;
> - the PI's **Azure for Students credit** (gpt-4.1-mini, Llama 3.3 70B), capped at $30 in code;
> - the PI's **Jev credit**, capped at **$1 in total** for now (PI, 2026-12-11; more credit may come later).
>   Measured: 1,350 logged Jev calls cost $0.139, about $0.0001 per call, so $1 covers roughly 9,000 calls.
>   Bench limits apply per reader and per run (defaults `--max-calls 80 --max-cost 0.05`): before each Jev run,
>   add up Jev's `cost_usd` in `logs/calls.jsonl` and set `--max-cost` to what is left of the $1.
>
> All three are on the PI's machine only. Real calls never go to the free Gemini tier.

**Owner:** the PI's machine, with this repository's main Claude Code session.
**Time:** about 1–1.5 days, alongside issues 2 and 3.

## Context

This issue supplies the data that issues 2 and 3 train on. It also owns everything that touches real calls,
because real calls stay on one machine. When the Kaggle runs finish, it picks the final model.
Plan: `docs/ROADMAP_TO_PAPER.md` §5a; state: `docs/HANDOFF.md`.

## Tasks, in order

1. **Training data (needed before issues 2 and 3 can start).**
   - The label check (`python -m triage gen-judge`) of `runs/gen/pool-v1/calls.jsonl` finishes.
   - Copy `judged.jsonl` to `data/train_bn/pool.jsonl` and write `data/train_bn/manifest.json`:
     - counts by variety, pattern and split;
     - generator and judge models;
     - prompt hash and cost.
   - Commit and push, then comment on issues 2 and 3 that they can start.
2. **Fix the language-layer fusion.** `laya-ft-smart` scores 0.759 against 0.859 for `laya-ft` on synth-test.
   - When the lexicon finds nothing, it must not pull the prediction.
   - Develop on synth-dev and probes v1/v2 only.
   - Finding 2026-12-11 (template-only P5.1 model, real dev-B, diagnosis only, nothing tuned on it):
     - Without the layer, the model invents symptoms: 204 present predictions on not-discussed cells, against
       10 for Jev, while finding about as many real ones (156 of 195, Jev 160).
     - With the layer, its gate removes most invented symptoms (16 left) but loses 31 real ones; in all 31 the
       lexicon heard nothing. Real-call words must not enter the lexicon (HANDOFF §1).
     - Letting the model's "present" through the gate costs 4 to 6 invented symptoms for each real one
       recovered, at any confidence threshold (0.5 to 0.995). So no fusion change fixes this; the model must.
     - Decision: no fusion change for now. Rerun `experiments/error_analysis.py` on the issue #3/#4 models, then
       choose with or without the layer on dev-B.
3. **Real calls.**
   - Done 2026-12-11: de-identified under `docs/DEIDENTIFICATION.md`, into `data/real/calls.jsonl` (git-ignored).
     - Run `experiments/prepare_real.py` (local layers), then `experiments/real_remote.py` (name-finder and turn
       split on Azure).
   - Done: split by channel. dev-A 120 (Kolkata), dev-B 120 (BD), test 114 (79 BD, 35 Kolkata).
     - 344 calls have checked turns: dev-A 119, dev-B 115, test 110.
   - To do: count how many calls exceed the 768-token state window.
4. **Labels for the real calls.**
   - **Model labels only (PI decision, 2026-12-11: no time for human labels).** `experiments/real_labels.py`:
     - gpt-4.1-mini, Llama 3.3 70B and gpt-oss-120b, all paid on Azure, label every call with checked turns,
       using only de-identified text.
     - Each finding takes the majority answer. Cells where all three differ are left out of scoring.
     - The labelling sheet (`experiments/label_sheet.py`) and the `real-test-human` set stay unused.
   - **Bias to report:** gpt-4.1-mini both wrote the training calls and is one of the three labellers. Do not run
     the labelling models as readers on real calls, and state the shared-model risk in the paper.
   - Done: bench sets `real-dev-a`, `real-dev-b` and `real-test` read `data/real/` locally.
5. **Probe A.** Build and freeze the dialect consistency test from `cache/dialect/raw`.
6. **Pick the final model.**
   - Download the models from issues 2 and 3.
   - Score them all on dev-B with the call-level paired bootstrap.
   - Average the probabilities of the 3 seeds of the best recipe.
   - **Done 2026-12-12** (Kaggle `laya-select`, all 29 issue #3/#4 models on real dev-A and dev-B; PI allowed
     de-identified real calls on Kaggle). Recipes do not separate on dev-B (with layer 0.777–0.787, without
     0.694–0.757). **Chosen: `curve-nall`** (base recipe, all 727 generated calls, 3 seeds averaged): best 3-seed
     arm with the layer (0.787) and without (0.757); Jev 0.852 (+0.065 [−0.010, +0.149]). Both arms go to test.
     A present-confidence threshold lowered dev macro-F1 at every t, so none is used. LLM readers on real calls
     and Probe A dropped (labellers; time). Final run: Kaggle `laya-final-test` (`experiments/kaggle_jobs/issue1_final.json`;
     the first push, `laya-final`, was deleted while still queued, before reading test).
   - **Round 2 (2026-12-12, Kaggle `laya-round2`, base recipe + 179 round-2 calls, 3 seeds):** with layer dev-B
     0.788 vs 0.787 (+0.001 [−0.001, +0.004]); without layer 0.741 vs 0.757. Plain reader invents 66 vs 93 but
     finds 138 vs 157 of 195 present. Not better by the dev-B rule: `curve-nall` stays final.
   - **Round 3 (2026-12-13, Kaggle `laya-r3`, base recipe + rounds 1–3 generated calls, 3 seeds):** without
     layer dev-B 0.798 (best arm; with layer 0.781) vs curve-nall's best 0.787: +0.011, above the 0.005 margin;
     dev-A 0.696 vs 0.677. **Chosen: `r3`**, both arms to test. The noisy-copies arm (`laya-r3n`) was still
     training on Kaggle (it started only at 21:59 UTC after four hours in the queue); the PI removed it from
     the choice on 2026-12-13 before any of its results existed, to finish the paper on time. It is reported
     later on dev only. Final run: Kaggle `laya-final-r3` (`experiments/kaggle_jobs/issue1_final.json`).
   - **Noisy-copies arm, dev only (2026-12-13, Kaggle `laya-r3n`, finished after the test run).** Seed 2 stopped at
     step 3500/3530 of epoch 2 with no error logged; seeds 0-1 finished. Against r3's same two seeds: dev-B plain
     0.810 vs 0.771 (+0.039 [+0.009, +0.071]; stated accuracy 0.721 vs 0.779), with layer 0.777 vs 0.791; dev-A
     plain 0.676 vs 0.669, with layer 0.692 vs 0.684 (`runs/select-r3n.md`). By the rule it would probably have
     been chosen (0.810 vs r3's 3-seed 0.798), but it was removed before its results existed and the test split
     is already read, so it is reported as a dev-only result and future work.
   - **Post-hoc test run of r3n (PI decision, 2026-12-13, before any r3n test result existed).** The PI asked to
     run r3n (seeds 0-1) on the test split and probe v3 after r3's test results had been read. It is reported as
     an exploratory, post-hoc result; r3 stays the pre-registered final model and headline, whatever r3n scores.
     Kaggle `laya-r3n-posthoc-test` (`experiments/kaggle_jobs/issue1_r3n_posthoc.json`).
     **Result (post-hoc, 2 seeds; `runs/r3n-vs-r3-test-*.md`, `runs/final-table-real-test-r3n.md`):** clean
     0.833 [0.747, 0.897] vs r3's same two seeds 0.776 (+0.057 [+0.007, +0.107]) and vs Jev 0.906 (−0.073
     [−0.165, +0.008], not significant); asr-0.15 0.825 vs r3's two seeds 0.781 (+0.044 [+0.009, +0.087]) and vs Jev
     0.844 (−0.020 [−0.103, +0.058]). Noise costs r3n 0.008 against r3's 0.031. With the layer: 0.773 clean.
     Probe v3: 0.957 clean. Note r3's own 2-seed average (0.776) is below its 3-seed headline (0.825): seed count
     matters, so compare r3n only with r3's same seeds.
   - **Final model changed to r3n (PI decision, 2026-12-13, after both test runs).** Basis: the pre-registered
     dev-B rule, applied to r3n once it finished, selects it (0.810 vs r3 0.771 on matched seeds; above r3's
     3-seed 0.798); its test score (0.833) does not enter the choice. The paper states the order of events and
     keeps r3's test result (0.825).
   - Hosted LLM references (not the labellers) ran once on real calls: Phi-4, Claude Haiku 5.5, Qwen4 35B-A3B,
     DeepSeek V4.1 Flash (reasoning off) (`experiments/llm_readers.py`).
   - Then run every reader **once** on the real test split, Probe A and probe v3:
     - Laya arms: fine-tuned Laya (`laya-bn`), with and without the language layer.
     - References: Jev, and LLM readers on Azure (gpt-4.1-mini, Llama 3.3 70B) for the real calls.
     - A free-Gemini reference runs on probes and synthetic sets only, never on real calls.
     - Floor: the lexical reader.
7. **Local speech recognition for the demo and the speech results.**
   - Engine: `kazalbrur/bangla-asr-conformer-120m-dialects` ("Bhatiyali"), facts from its model card, read 2026-12-11:
     - Apache-2.0, NeMo Conformer-CTC, 121.5M parameters;
     - 16 kHz mono input; unpunctuated output with numbers as words;
     - self-reported speed of about 51x real time on 8 CPU threads.
   - The "120m" in the name is the parameter count, not a dialect count.
   - Self-reported dialect results are weak: WER 40.6 on dialect5 (15 Bangladeshi dialects) and 56.8 on
     regspeech12; Noakhali about 55.
   - a. Add it as a `speech.py` engine. NeMo is a heavy install, so run batch jobs on Kaggle.
   - b. Run it on the 25 real clips in `data/raw/yt_call_clips` (PI's machine only).
     - Report WER and CER against the Gemini transcripts.
     - Report the change in reading accuracy between local-ASR and Gemini transcripts.
   - c. Build the T5 training source.
     - Turn about 30% of the generated calls into speech with Text-to-Speech, paid from the PI's Google credit.
     - Transcribe the audio back with Bhatiyali, and add those versions to training with the same labels.
   - d. Rebuild the ASR repair table (`configs/bangla.yaml` `asr_variants`) from Bhatiyali's errors, using
     development scripts only.
   - e. Demo design: record the health worker's microphone and the phone line as two streams, so the speaker of
     each utterance is known. The system has no diarization for a single mixed recording.
8. **Write it up.** Results ledger, figures, then the paper (Stage 5 of the roadmap).

## Rules

- Raw real calls (text and audio) never leave this machine. De-identified text may go to Azure, the PI's private
  Kaggle dataset and the LLM reader providers (PI decision, 2026-12-12: the calls are public broadcasts).
- Test data is run once.
- The standing rules of `docs/HANDOFF.md` §1 apply.
