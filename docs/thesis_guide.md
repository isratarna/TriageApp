# Thesis guide: using this prototype as research

This page maps the code to thesis chapters, says what can be claimed today and what cannot,
and gives one command per piece of evidence. Read it with `study_spec.md` (the study) and
`PROJECT_BREAKDOWN.md` (the code map).

## 1. Contributions you can write about

| # | Contribution | Where | Evidence available now |
|---|---|---|---|
| C1 | "Model reads, code decides" triage architecture with hard-coded safety invariants | `safety.py`, `engine.py`, `state.py`, `voi.py` | Unit tests (invariants each break a test when removed) |
| C2 | A transparent **Bangla language layer**: cue matching robust to inflection and ASR spelling, clause-scoped negation (incl. negated verbs `-নি`, collective denial `কিছুই নাই`, regional `নাইক্যা`), hedges, yes/no answers linked to the question, entailed denials | `bangla.py`, `configs/bangla.yaml` | `tests/test_bangla.py`; probe benchmark (below) |
| C3 | **Smart reader**: language layer around a typed-decision model (Laya or Jev): gating, focused state, option-rotation debiasing, geometric fusion | `smart.py` | `tests/test_smart.py` (fake backends); live runs need the models |
| C4 | A **reader benchmark** with held-out probe, simulated ASR noise, cluster-bootstrap CIs, budget-guarded remote calls | `bench.py`, `data/bench/` | `python -m triage bench` |
| C6 | **Domain fine-tuning of Laya** on a labelled-by-construction synthetic Bangla corpus with held-out phrasings; proper-scoring training, calibration, pinned export | `synth.py`, `finetune.py`, `docs/finetune_laya.md` | Pipeline tested end to end; small from-scratch model trained in the cloud session (§2b) |
| C5 | A live speech test bench: Web Speech STT with alternatives and auto-punctuation, TTS, voice round-trip, per-line WER/CER logging | `live.py`, `live_static/` | Export files from the page |

## 2. Results that exist (development diagnostics, not study results)

Lexical reader only (no model; the cloud session that produced these could not reach
OpenRouter or Hugging Face). Expectations are engineer-written, not clinical gold.
"Acc. stated" is accuracy on findings the case states; overall accuracy is dominated by
not-discussed rows and flatters every reader.

| Set | Role | Condition | Acc. stated | Macro-F1 [95% CI] | False absent |
|---|---|---|---|---|---|
| `probe_v1` (37 cases) | dev (lexicon tuned on its errors) | clean | 1.000 | 1.000 [1.000, 1.000] | 0.000 |
| `probe_v1` | dev | ASR noise 15% | 0.929 | 0.981 [0.960, 0.995] | 0.000 |
| `probe_v2` (29 cases) | **held out** | clean | **0.867** | 0.944 [0.875, 0.991] | 0.000 |
| `probe_v2` | held out | ASR noise 15% | 0.778 | 0.895 [0.800, 0.964] | 0.000 |
| `probe_v2` | held out | ASR noise 30% | 0.756 | 0.878 [0.765, 0.950] | 0.000 |

Reproduce: `python -m triage bench --readers lexical --set probe --conditions clean asr-0.15 asr-0.3`.

What this shows: the gap between dev (1.000) and held-out (0.867) is the size of the
over-fitting risk of hand-written rules, and the reason the probe is versioned. The
lexicon never invents a denial (false absent 0.000): its misses are paraphrases it does not
know (they come out "not discussed"), which is the safer error and exactly what the model in
the smart reader is meant to recover.

**Honesty notes to carry into the thesis.**
- Lexicon, scripts and probes share one (non-native) author. A native-speaker-written probe is
  the next held-out set.
- `probe_v1` was run once, then its errors drove lexicon fixes: it is dev data now.
- The smart reader's rule "a finding the health worker asked about always goes to the model"
  was added after looking at `probe_v2` lexical errors, so smart-reader numbers on `probe_v2`
  are not fully held out. Use `probe_v3` for those.
- The simulated ASR noise shares confusion pairs with the lexicon's spelling folds; real
  speech (role-play recordings, the voice round-trip exports) is the real test.

## 2b. Fine-tuning results (cloud session, small model trained from scratch)

The cloud session could not download Laya's pretrained weights, so the fine-tuning pipeline was
run with `--base tiny`: Laya's DecisionModel on a 3-layer, 192-wide encoder (2.3M parameters)
trained **from scratch** on the synthetic train split (10 epochs, 67 min on 4 CPU cores; dev
accuracy 0.767 on all items, temperature 1.02). Model: `models/laya-tiny-bn-v1` (weights sha256
`fedb54f41b4f…`). The smart reader's fusion weight (0.4) was fitted on synth-dev only.

Accuracy on stated findings (held out; 95% case-cluster bootstrap CIs in the reports):

| Reader | synth-test clean | synth-test ASR 15% | probe v2 clean | probe v2 ASR 15% |
|---|---|---|---|---|
| Bangla layer alone (`lexical`) | 0.707 | 0.643 | **0.867** | **0.778** |
| Small model, plain format (`laya-ft`) | 0.415 | 0.399 | 0.311 | 0.267 |
| Small model, smart format, no fusion | 0.391 | 0.360 | 0.378 | 0.289 |
| Small model fused with the layer (`laya-ft-smart`) | **0.724** | **0.664** | 0.800 | 0.711 |

Paired difference, fused minus layer alone (case-cluster bootstrap): synth-test +0.017
[+0.010, +0.023] clean and +0.020 [+0.013, +0.028] with ASR noise; probe v2 −0.067
[−0.178, 0.000] (0 wins, 3 losses). False-absent rate stays at or below 0.001 for every
fused or lexical reader.

Reading: a model trained from scratch on one grammar learns that grammar, not Bangla. Fusion
helps on new phrasings drawn from the same grammar and hurts slightly on independently written
calls. This is the case for fine-tuning a *pretrained multilingual* encoder (Laya multilingual,
mmBERT) instead, and for keeping the language layer in the loop. Reproduce:
`python -m triage finetune --base tiny --out models/laya-tiny-bn-v1 --epochs 10 --batch 32 --tiny-hidden 192 --tiny-layers 3 --rl-weight 0.5`,
then the two `bench` commands in `docs/finetune_laya.md` §4 with `--set synth-test` and `--set probe`.

## 2c. Speech and held-out readers (2026-10-04, local laptop + Groq/Gemini/OpenRouter)

- **Held-out probe v3** (37 cases, written and hash-frozen before the ASR repairs, the confidence
  refit and smart-v2): stated-finding accuracy jev 0.960, jev-smart 0.900, laya-smart (one option
  order) 0.880, laya-smart 0.860, lexical 0.860, plain laya 0.240. Claim carefully: 50 stated
  findings, engineer-written. The defensible statements: (a) the language layer eliminates false
  "absent" readings (jev 0.009 -> jev-smart 0.000; laya 0.439 -> 0.001); (b) it costs recall on
  phrasings outside the lexicon (jev 0.960 -> 0.900); (c) option-order rotation shows no benefit
  on v2 or v3 at 2.5x cost.
- **Speech**: synthetic speech (Gemini TTS) through Groq Whisper large-v3 gives WER 0.64 / CER 0.32
  on the dev scripts, in line with published zero-shot Bangla Whisper figures. The errors are
  mostly sound-spellings; a versioned repair table built from the dev round trip cuts lexical
  missed-present from 0.686 to 0.244 there (in-sample). The held-out estimate is
  `runs/bench/heldout-probe-v3-asr` (`experiments/heldout_asr_probe_v3.sh`).
- **Honesty notes**: same TTS vendor for all speech; phone channel is simulated; repairs and the
  lexical confidences were fit on dev data only (synth-dev, scripts), never on v2/v3; Gemini
  Transcribe was compared on one clip only until its quota allows the full run.
- **Method notes for the discussion chapter**: myopic VOI undervalues groups of findings
  (danger signs) and assumed perfectly read answers; both are now configurable for the live page.
  The engine's independence assumption counts one clause's doubt once per finding, which drives
  over-triage under an asymmetric loss (decisions.md 55).

## 3. Experiments to run next (one command each)

| Question | Command | Cost |
|---|---|---|
| **Fine-tune pretrained Laya** (main experiment) | `python -m triage finetune --base convaiinnovations/laya --subfolder multilingual --out models/laya-ml-bn-v1` (GPU recommended; `docs/finetune_laya.md`) | free, local |
| Does Jev read the probe? (small) | `python -m triage bench --readers jev jev-smart lexical --set probe --max-calls 40 --max-cost 0.01` | About $0.002 at $0.042 per million input tokens; stops at $0.01 |
| Does Laya read it, plain vs smart? | `python -m triage bench --readers laya laya-smart laya-smart:rotate=0 laya-smart:gate=0 lexical --set probe` | Free (local CPU) |
| Robustness to ASR noise | add `--conditions clean asr-0.15 asr-0.3` | same per condition |
| Fit fusion weights (train data only) | `python -m triage bench --set scripts --readers lexical laya jev --fit` | as above |
| Full study pipeline with smart readers | `python -m triage run experiments/dev_smart.yaml` | needs case cards + gold |
| Speech recognition accuracy | Live page → script → read aloud (or **Voice round-trip**) → Export session: `asr.lines` holds WER/CER per line | free |

Every remote call is cached by input hash, so re-running a benchmark costs nothing.

## 4. Suggested chapter outline

1. Introduction: concurrent measles–dengue outbreaks; phone triage; why System-1 typed decisions.
2. Related work: typed-decision models (Laya, Jev), LLM triage, Bangla NLP and negation, ASR for Bangla.
3. System: architecture (C1), Bangla layer (C2), smart reader (C3), live bench (C5).
4. Method: RQ1–RQ3 as pre-registered (`preregistration.md`); the probe benchmark (C4) as a
   development instrument; data governance (rules 1–8).
5. Results: RQ1 calibration (reliability diagrams from `run`/`bench`), RQ2 under-triage, RQ3 questions-to-decision; reader ablations (rotation, gating, fusion weight); ASR WER/CER.
6. Discussion: safer error modes (false absent vs not-discussed), cost/latency, limits.
7. Ethics and limitations (`limitations_and_ethics.md`).

## 5. Before any claim leaves the lab

- Clinicians fill and approve `configs/` (rules, Bangla wording, danger-sign tags).
- A native speaker reviews `configs/bangla.yaml`, `configs/lexicon.yaml`, the scripts and probes,
  and writes `probe_v3`.
- Pre-registration is finalized (`Status: REGISTERED`), the test set locked, and only then the
  final run. The code refuses a final run with any PENDING item, including `bangla.yaml`.
