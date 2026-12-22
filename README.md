# Reading Bangla health call-ins with a local typed-decision model (Laya)

Research code for the paper *"Fine-Tuning a Local Typed-Decision Model to Read Bangla Health Call-ins for Measles–Dengue
Triage: Code-Labelled Synthetic Training Calls and a Broadcast Test Set"*
([PDF](docs/paper/paper.pdf)). A 322M-parameter model (Laya), running locally, reads a Bangla phone call and states
for each of 23 fever–rash findings whether it is **present**, **absent** or **not discussed**. Fixed code, not the
model, makes every triage decision. **Research decision support only. Not for use with real patients.**

## Status (18 December 2026)

- **Done:** training data (6,000 template calls + 1,626 LLM-written calls in 3 rounds, of which 1,460 train, plus 2,920 simulated-noise copies), fine-tuning on Kaggle,
  model choice on development calls, **one run on the 110 held-out real test calls**, paper
  ([docs/paper/paper.pdf](docs/paper/paper.pdf)).
- **Final model since 16 December 2026: plain mmBERT-small** (`mmbsfin`, 3 seeds averaged; `docs/decisions.md`), tested once on 17 December. The paper
  still describes Laya `r3n`, which is now a baseline.
- **Final model of the paper: `r3n`**: round-3 training data plus noisy transcription copies, 2 seeds averaged, without the
  language layer. The round-3 model without noisy copies (`r3`, 3 seeds) was tested first; the dev-B selection rule,
  fixed in advance, picks `r3n` once it finished training (dev-B 0.810 vs 0.771 on the same seeds). Both test runs
  are reported. Decision log: [docs/issues/issue1_data_and_final_eval.md](docs/issues/issue1_data_and_final_eval.md).
- **Also done since:** real speech through a local recogniser, and timing on a laptop CPU and a phone ([docs/benchmarks.md](docs/benchmarks.md)).
- **Also done (18 December):** the test calls' audio through the newer recogniser (Indic-Transcribe), the last part of the final test read.
- **Not done:** human-checked labels, a clinician review.
  Every triage rule has a guideline source (T15), and is `PI_APPROVED`, not clinician-reviewed (one added later is still pending). All
  other values in `configs/` are still engineer placeholders (`PENDING_CLINICIAN_REVIEW`).
- Editing the paper next: [docs/HANDOFF_PAPER.md](docs/HANDOFF_PAPER.md).

Every benchmark and its tables (this test split, the English Lindvall benchmark with robustness runs, external
sets considered): [docs/benchmarks.md](docs/benchmarks.md).

## Results on the real test split

110 de-identified phone-in segments from Bangladeshi and Kolkata TV/radio health shows, from channels never used for
training or model choice, read once per model. 23 findings × 110 calls = 2,523 scored cells: **169 present, 20
absent, 2,334 not discussed** (gold labels).

> **The answer key is not human-verified.** Each cell's gold label is the majority vote of three LLMs
> (gpt-4.1-mini, Llama 3.3 70B, gpt-oss-120b; all three agree on 86.3% of cells). No clinician or native speaker
> checked them, and those three models are never scored as readers. Treat every number below as agreement with
> that LLM majority, not as clinical accuracy.

**Clean transcripts** (source: `runs/per-state-f1-test-clean.md`, `runs/final-table-real-test*.md`; mmBERT-small:
`runs/final-test/`, [docs/benchmarks.md](docs/benchmarks.md#final-test-read-the-final-model-and-all-baselines-110-test-calls-17-dec-2026)):

| Reader | F1 present | F1 absent | F1 not discussed | **Macro-F1** [95% CI] |
|---|---|---|---|---|
| Jev (hosted typed-decision model) | 0.915 | 0.809 | 0.994 | **0.906** [0.855, 0.941] |
| DeepSeek V4.1 Flash (hosted LLM) | 0.931 | 0.727 | 0.994 | **0.884** [0.796, 0.942] |
| **mmBERT-small, final model (ours, local)** | 0.886 | 0.696 | 0.991 | **0.858** [0.790, 0.901] |
| Jev + language layer | 0.904 | 0.629 | 0.992 | **0.842** [0.761, 0.903] |
| Laya `r3n`, final model of the paper (ours, local) | 0.860 | 0.649 | 0.989 | **0.833** [0.747, 0.897] |
| Laya `r3`, tested first (ours, local) | 0.824 | 0.667 | 0.985 | **0.825** [0.750, 0.881] |
| Qwen4 35B-A3B (hosted LLM) | 0.902 | 0.492 | 0.988 | **0.794** [0.699, 0.918] |
| Phi-4 (hosted LLM) | 0.810 | 0.545 | 0.984 | **0.780** [0.707, 0.843] |
| Claude Haiku 5.5 (hosted LLM) | 0.894 | 0.326 | 0.983 | **0.734** [0.670, 0.861] |
| Lexical layer only (no model) | 0.824 | 0.326 | 0.991 | **0.713** [0.642, 0.782] |
| Laya before fine-tuning | 0.122 | 0.008 | 0.484 | **0.205** [0.181, 0.227] |

**With simulated speech-recognition noise** (15% of words garbled; `runs/per-state-f1-test-asr.md`):

| Reader | F1 present | F1 absent | F1 not discussed | **Macro-F1** |
|---|---|---|---|---|
| Jev | 0.875 | 0.667 | 0.991 | **0.844** |
| **mmBERT-small, final model** | 0.862 | 0.667 | 0.991 | **0.840** |
| Laya `r3n` | 0.836 | 0.650 | 0.988 | **0.825** |
| Laya `r3` | 0.793 | 0.605 | 0.983 | **0.794** |
| Lexical layer only | 0.836 | 0.400 | 0.990 | **0.742** |

What the tables say:
- **No clear difference between the final model and Laya `r3n` or Jev on clean text:** mmBERT-small − Laya `r3n` = +0.025
  [−0.037, +0.089], mmBERT-small − Jev = −0.048 [−0.115, +0.014].
- **On text from a real offline recogniser** it scores 0.757, against 0.696 for Laya `r3n` (+0.061 [+0.018, +0.105]; not a
  comparison fixed in advance), and it misses 29% of present findings.
- **With the newer recogniser (Indic-Transcribe, 108 test calls with audio)** it scores 0.759 [0.672, 0.824], +0.035 [+0.004, +0.068]
  over the current recogniser on the same clips, and still 0.099 below clean text. On the same clips the gap to Laya `r3n` is small
  and not consistent (+0.033 with Indic-Transcribe, -0.021 with the current recogniser). Tables: [docs/benchmarks.md](docs/benchmarks.md#stage-2-the-test-audio-through-indic-transcribe-and-the-current-recogniser-18-dec-2026).
- **Fine-tuning works:** Laya goes from 0.205 to 0.833 and beats the lexical layer and three of four hosted LLMs.
- **Jev still leads:** Laya − Jev = −0.073 [−0.165, +0.008]. With 110 calls that gap is not statistically significant.
- **The noisy copies buy robustness:** under recognition noise `r3n` loses 0.008, `r3` loses 0.031, and the gap to
  Jev shrinks to 0.020.
- **Absent is the hard state for every reader.** There are only 20 absent cells, so one cell moves its F1 by about
  0.03, and the absent F1 pulls each macro-F1 down the most.
- Qwen4 failed to return 23 cells, so it is scored on 2,500 cells.

### How macro-F1 is computed

Every (call, finding) cell is one decision with three possible states. For a model with several seeds, the seeds'
probabilities are averaged per cell and the most probable state is taken.
1. Count all cells into one 3 × 3 confusion matrix (rows = gold, columns = predicted).
2. For each state, compute F1 = 2·TP / (2·TP + FP + FN), where TP = cells correctly given that state,
   FP = cells wrongly given it, FN = cells of that state given something else.
3. **Macro-F1 = the plain average of the three F1s**, each with weight 1/3, however rare the state.

Worked example, Laya `r3n` on clean test calls:

| gold ↓ / predicted → | present | absent | not discussed |
|---|---|---|---|
| present (169) | **148** | 3 | 18 |
| absent (20) | 2 | **12** | 6 |
| not discussed (2,334) | 25 | 2 | **2,307** |

- present: TP 148, FP 2 + 25 = 27, FN 3 + 18 = 21 → F1 = 296 / 344 = **0.860**
- absent: TP 12, FP 3 + 2 = 5, FN 2 + 6 = 8 → F1 = 24 / 37 = **0.649**
- not discussed: TP 2,307, FP 18 + 6 = 24, FN 25 + 2 = 27 → F1 = 4,614 / 4,665 = **0.989**
- Macro-F1 = (0.860 + 0.649 + 0.989) / 3 = **0.833**

Why not plain accuracy: 92.5% of cells are *not discussed*, so a reader that answered "not discussed" everywhere
would score 0.925 accuracy but only 0.32 macro-F1. Macro-F1 gives present and absent the same weight as the common
state. The 95% CIs come from resampling whole calls 2,000 times (`experiments/final_table.py`).

Recompute the per-state table with `experiments/per_state_f1.py` (usage in its header). Development-split results,
the learning curve and the recipe sweep are in the paper and in `docs/paper_draft.md`.

## Earlier work in this repository

The repository began as a full triage co-pilot (live page, decision engine, speech input). Those parts are built
and tested and are described below. Their "results so far" section (2026-10-04) holds early development
diagnostics on hand-written probes, not the study results above.

## Setup

```
python -m venv .venv
.venv\Scripts\activate                    # Windows; elsewhere: source .venv/bin/activate
pip install -r requirements.lock          # core, exact versions
pip install -e ".[live,laya]"             # live page (fastapi, uvicorn) + local Laya; add llm, asr as needed
python -m unittest discover -s tests -v   # 174 tests, no network needed
node --test tests/js/*.test.mjs           # page-logic tests
```

The health-worker page at `/` is React, in `web/`. Its build (`src/triage/live_static/hw/`) is committed, so
running the server needs no Node. After changing `web/` or the shared `hw-*.js` files: `cd web && npm install && npm run build`.
While editing, `npm run dev` serves it with live reload and forwards `/api` to a server on port 8600.

API keys go in a `.env` file in the repository root (gitignored; read by every `python -m triage`
command; its values override the machine's environment):

```
GROQ_API_KEY=...          # server speech-to-text: Groq Whisper large-v3 / turbo
GEMINI_API_KEY=...        # Gemini 3.5 Transcribe; Gemini TTS for the ASR round trip
OPENROUTER_API_KEY=...    # Jev readers (or TYPESAFE_API_KEY for the direct route)
```

Free-tier limits seen on 2026-10-04: Gemini Transcribe **25 requests/day**, each Gemini TTS
model **10 requests/day**; Groq Whisper about 2,000/day. For live use Groq is the practical
default; Gemini Transcribe was the most accurate in the one clip compared so far.

**New here?** Start with the live page (`python -m triage live --open`, or `start.bat` on Windows; works offline with the
"Bangla layer only" reader) and `docs/thesis_guide.md` (what can be claimed, what to run next).

Tested with Python 3.14.6 on Windows 11.
- **Core lock:** `requirements.lock`.
- **Model stacks:** exact pins in `pyproject.toml` extras.
- **Credentials** (only for the backends you use):
  - `OPENROUTER_API_KEY` (Jev through OpenRouter, as the experiments use), or `TYPESAFE_API_KEY` for the direct route (`--via typesafe`)
  - `ANTHROPIC_API_KEY` (LLM baseline)
  - `OPENAI_API_KEY` (dialogue generator and simulated caregiver)

  Laya, ASR and the Bangla language layer run locally.

## Live test page (speech → real-time scores)

```
set OPENROUTER_API_KEY=...        # PowerShell: $env:OPENROUTER_API_KEY="..."
python -m triage live --open      # http://127.0.0.1:8765  (Chrome or Edge)
```

- **Getting started.** Tick "no real patient information", pick a reader (the recommended one is
  marked), then start a script, simulate it, or press the microphone and talk. The interface
  switches between English and Bangla (top right). New users get three starter tasks at the top
  (play a script, open a clip, compare two readers), and every control has a tooltip.
- **Open a call** (button next to the scripts) takes, after the same confirmation:
  - *A recording* (wav, mp3, m4a, ogg): needs `ffmpeg` on the PATH. The server converts it to 16 kHz mono,
    cuts it at pauses and transcribes it piece by piece; on replay the transcript follows the sound.
    A recording has no speaker labels: every piece starts as the caregiver, and ✎ changes the speaker.
  - *A transcript*, from a file or pasted: lines starting `HW:` / `CG:`, text with `>>` at each change of
    speaker, or JSON (a list of `{"speaker", "text"}`, an object with `turns`, or `>>` text).
  - *An exported session* (JSON): transcript, every reading with its probabilities and the reader and model
    versions come back without calling a reader. The audio is not in the file, only its name and id.
- **Correcting a turn** (✎): text and speaker; only that call is read again.
- **mmBERT-small (the final model):** `python -m triage live --bert-checkpoint DIR` (or
  `TRIAGE_BERT_CHECKPOINT`), where DIR is a `bert-train` output folder. The page shows its name and weights
  hash and recommends it over every other reader. The final checkpoint is `mmbsfin-s1` (`docs/decisions.md`). A checkpoint
  trained without `--numbers` does not read numbers (age, days of fever, vaccine doses, breaths), and the page says so. Add
  `--no-laya` to save memory.
- **Fine-tuned Laya:** `python -m triage live --laya-checkpoint DIR` (or `TRIAGE_LAYA_CHECKPOINT`). The page
  shows the folder's name and weights hash, and recommends the plain fine-tuned reader (`laya-ft` in
  `docs/benchmarks.md`).
- **Readers.** `laya-smart-fast` (recommended when Laya is installed), `laya-smart`, `jev-smart`:
  the Bangla language layer around the model; `lexical`: the layer alone, offline and instant;
  `laya` / `jev`: plain baselines (plain Laya is unusable zero-shot: see Results). Each reading
  shows the words it was based on.
- **Scripts.** 14 Bangla / code-mixed scripts (`configs/live_scripts.yaml`), including
  `danger-screen` (next-question flow), `asr-phonetic` (lines spelled as Whisper writes them),
  `asr-traps` (জোর করে, মার্চ মাসে, জোরে কাঁদে) and `codemixed-english` (ফিভার, কফ, রানি নোজ).
- **What it scores.** After each caregiver utterance the reader scores all 23 findings
  (present / absent / not discussed) and code parses the 4 numbers
  (not with mmBERT-small, which answers no number questions). The page compares the
  readings with what the script says.
- **Control over sending.** "Send to reader" sends the call now; "Auto-send" (on by default)
  sends after every caregiver turn; "Cancel" abandons a slow request. A status line shows the
  running time, whether a newer request is queued, and for the last reading the server time
  split into reader and decisions, plus "the call changed since: press Send" when it is stale.
- **Speed** (uncached, every caregiver turn of the 14 live scripts, laptop CPU, 2026-10-04;
  median / p90 per turn): `lexical` 0.5 / 0.9 s, `jev` 1.0 / 2.9 s, `jev-smart` 1.3 / 1.8 s,
  `laya-smart-fast` 5.3 / 10.3 s, `laya-smart` 9.0 / 18.2 s, plain `laya` 17.2 / 24.2 s. About
  0.5 s of each is the decision engine. Details: `docs/MODEL_COMPARISON.md`.
- **The decision card** shows what changed since the previous caregiver turn (▲▼ on every
  probability), the expected loss behind each label, and a turn-by-turn table. A label changes
  only when another option's expected loss becomes lower. With the placeholder 3:1 loss (it was
  10:1, under which "Go now" held whenever P(go now) > 1/11 and so never moved) "Go now" holds
  while P(go now) is at least 25%: it drops to "Facility within 24 h" once the danger signs are
  denied (`danger-screen` script) and stays at 94-100% when one is reported (`danger-signs`).
- **Decisions** (ISOLATE, URGENCY, NEXT QUESTION, ESCALATE) run on the rules in `configs/` and are
  locked while any needed value is TODO. They currently run partly on **placeholders** (see Status). The
  next question can be a group asked together (`question_groups`, e.g. the danger signs), and
  "Why this next question" lists every open candidate with P(decision changes) and its value.
- **Settings → Clinical rules and findings** shows `rules.yaml` / `findings.yaml` and saves edits
  after the same validation a run applies; the next scoring uses them.
- **Speech to text** (Settings → Speech engine):
  - *Browser* (Chrome/Edge service): 3 alternatives (the one matching the script line wins), a
    "।" at every pause, low-confidence turns flagged.
  - *Groq Whisper large-v3 / turbo* or *Gemini 3.5 Transcribe*: the page records 16 kHz audio,
    cuts utterances at pauses (adjustable, default 700 ms) and sends each one to `/api/stt`; the
    browser recognizer is off. "Also transcribe with" runs a second engine for comparison; its
    text is offered under ✎ but never chosen automatically. "Domain word hints" sends the
    lexicon's words as Whisper's prompt / Gemini's custom vocabulary.
  - *Offline Bangla Conformer* (default for recordings): audio never leaves this computer. Install with
    `pip install -e ".[asr-local]"` and set `LOCAL_ASR_DIR` in `.env` to a folder holding
    `sherpa-model/model.int8.onnx`, `sherpa-model/tokens.txt` and `webapp/model/silero_vad.onnx`
    (default `models/local-asr`, not in git: ask the team for it).
  - Speech-recognition spellings are repaired before reading (জোর → জ্বর, ছায় মাশ → ছয় মাস,
    চোক → চোখ, হে → হ্যাঁ; `configs/bangla.yaml asr_variants`), and the page lists every repair
    under the readings; ambiguous ones are marked and carry lower confidence.
  - WER/CER per script line read aloud is shown and exported under `asr`.
- **Text to speech:** speak any line or turn, have health-worker lines and the next question
  spoken, with a Bangla voice picker; the microphone pauses while the computer talks.
  **Voice round-trip** lets the computer speak the caregiver lines into the microphone: an
  end-to-end speech test with no human.
- **Safeguards:**
  - The page binds to 127.0.0.1 only, and API keys never reach the browser.
  - Scoring requires a "no real patient information" confirmation.
  - Browser mode: Chrome and Edge send audio to their speech service unless "Recognize speech on
    this device" is on. Server engines: each utterance's audio goes to Groq or Google (Gemini API)
    and is cached in `cache/stt-*` for reproducibility. The offline engine sends and caches nothing.
  - Opened recordings stay in `runs/live-uploads/` (git-ignored) until "Delete this recording" or
    "Delete all uploaded recordings". The dialog says which engine sends audio off the computer.
- **Tests:** `python -m unittest discover -s tests` (server) and
  `node --test tests/js/*.test.mjs` (page logic).

## Early development diagnostics (2026-10-04, hand-written probes; not the study results)

Not study results: expectations are engineer-written (what the words say), not clinician gold,
and the speech is synthetic. Reports with CIs and every reading are in `runs/bench/<name>/` and
`runs/asr/<name>/`.

**Readers on the held-out probe v3** (37 cases, 50 stated findings: one finding = 0.02; frozen
before any change it could inform, `data/bench/FROZEN.sha256`; `runs/bench/heldout-probe-v3-text`,
`heldout-probe-v3-jev`):

| Reader | Acc. on stated findings, clean | with simulated ASR noise | False absent (never mentioned, read as denied) | Median per call |
|---|---|---|---|---|
| `jev` (plain) | **0.960** | **0.960** | 0.009 | 0.4 s |
| `jev-smart` | 0.900 | 0.860 | **0.000** | 0.4 s |
| `laya-smart` without rotation (`laya-smart-fast`) | 0.880 | 0.820 | 0.001 | 0.3 s |
| `laya-smart` | 0.860 | 0.780 | 0.001 | 0.7 s |
| `lexical` (no model) | 0.860 | 0.780 | 0.000 | 2 ms |
| `laya` (plain, zero-shot) | 0.240 | 0.420 | 0.439 | 7.4 s |

- Plain Jev reads stated findings best; the Bangla layer removes false "absent" readings but
  costs recall where the lexicon does not see a cue (paraphrase, English words in Latin script,
  dialect): the smart readers only ask the model about findings the lexicon or a question
  points to. Lexical misses: 7/50; Jev misses: 2/50.
- Option rotation buys nothing measurable here or on probe v2 and costs 2.5x time.
- Plain Laya is not usable zero-shot (44% false absent).

**Speech to text on synthetic Bangla speech** (Gemini TTS, development scripts, 28 lines;
`runs/asr/dev-scripts-groq`): Groq Whisper large-v3 WER 0.64 / CER 0.32 (turbo 0.73 / 0.41).
Most errors are spellings by sound: জ্বর -> জোর/জার, চোখ -> চোক, হ্যাঁ -> হে, বছর -> বছোর,
মাস -> মাশ, English words in Bangla script (ফিবার, কাফ, রানি নোজ). On one clip Gemini 3.5
Transcribe with vocabulary hints was exact where Whisper made 6 errors; a full Gemini comparison
waits for its daily quota (`experiments/heldout_asr_probe_v3.sh`).

**ASR repairs** (`asr_variants`, built from the development round trip only), lexical reader on
real Whisper transcripts of the development scripts (`runs/bench/dev-repair-scripts`; in-sample,
the held-out check is `heldout-probe-v3-asr`):

| Whisper large-v3 transcripts | Missed present, no repairs | with repairs | Macro-F1 |
|---|---|---|---|
| clean audio | 0.686 | 0.244 | 0.740 -> 0.933 |
| simulated phone channel | 0.616 | 0.372 | 0.629 -> 0.768 |
| turbo, clean | 0.663 | 0.314 | 0.704 -> 0.860 |

False absent stayed 0.000 with and without repairs, and on clean held-out text repairs change
nothing (no false rewrites on the trap cases).

**Laya speed** (4-core laptop CPU, uncached): `laya-smart` 5-7 s on the first caregiver turn and
17-33 s on an 8-turn call before today's changes (3 option orders x every asked finding, each
re-encoding the call; torch used 4 of 8 threads). Now: all threads, and the fast reader asks one
option order. Uncached through the live server: `laya-smart-fast` 5.3 s median per turn (p90
10.3 s), `laya-smart` 9.0 s (`experiments/latency_live.py`). An earlier figure of 1.7 s was measured on
short calls only and was wrong for whole calls.

**Every reader, side by side** (same cases, conditions and seed; accuracy, safety, calibration,
speed, cost; paired significance tests): `docs/MODEL_COMPARISON.md`, rebuilt by
`bash experiments/compare_readers.sh && python experiments/compare_readers.py`.

## Workflow, one command per step

| Step | Command |
|---|---|
| Synthetic labelled training calls | `python -m triage synth` |
| **Fine-tune Laya** (see `docs/finetune_laya.md`) | `python -m triage finetune --base convaiinnovations/laya --subfolder multilingual --out models/laya-ml-bn-v1` |
| Serve with the fine-tuned model | `python -m triage live --laya-checkpoint models/laya-ml-bn-v1` (mmBERT-small: `--bert-checkpoint DIR`) |
| Reader benchmark (probe, ASR noise) | `python -m triage bench --readers lexical laya-smart jev-smart --conditions clean asr-0.15` |
| Held-out reader benchmark (probe v3, frozen) | `python -m triage bench --set probe-v3 --readers lexical laya-smart "laya-smart:rotate=0"` |
| **ASR round trip** (TTS -> STT, WER, word confusions) | `python -m triage asr-roundtrip --set probe-v3 --voices gemini-2.5-flash-preview-tts:Kore` |
| Read real STT transcripts in the benchmark | `--conditions "asr-run:<round trip>:groq-whisper-v3:clean:off"` (also `:phone`, `:on`) |
| Ablations | reader options `rotate=0`, `gate=0`, `repair=0`, `focus=finding`, `w=0.5` |
| Smoke-test a backend | `python -m triage smoke laya` (or `jev --via openrouter`, `anthropic:claude-opus-5`, `openai:gpt-5.5-2026-04-23`) |
| Blank case card for clinicians | `python -m triage card-template > data/cards/CC-0001.json` |
| Validate cards and dialogues | `python -m triage validate-cards` |
| Split by card | `python -m triage split` |
| **Lock the test set** (before any tuning) | `python -m triage lock-test` |
| Generate dialogues | `python -m triage generate --provider openai --model gpt-5.5-2026-04-23 --seeds 0` |
| Transcribe a role-played call | `python -m triage transcribe --id RP-01 --hw hw.wav --cg cg.wav` |
| Labeling sheets for 2 clinicians | `python -m triage export-labels --out data/labeling/batch1` |
| κ + disagreement sheet | `python -m triage compare-labels A.csv B.csv --out data/labeling/batch1` |
| Gold labels after adjudication | `python -m triage build-gold A.csv B.csv disagreements.csv --out data/labeling/batch1` |
| RQ1 + RQ2 (dev) | `python -m triage run experiments/dev_replay.yaml` |
| Fit temperatures (calibration split) | `python -m triage calibrate dev_replay` |
| RQ1 recalibrated (dev) | `python -m triage run experiments/dev_recalibrated.yaml` |
| Ablations (dev) | `python -m triage run experiments/dev_ablations.yaml` |
| RQ3 interactive (dev) | `python -m triage run experiments/dev_interactive.yaml` |
| **Final test run (M8)** | `python -m triage run experiments/final_test.yaml` |

Each run writes `runs/<name>/`:
- `manifest.json`: config hashes, versions, seeds, and the test lock.
- `traces/`: every per-turn record.
- `metrics.json`
- `report.md` + `figures/`
- `under_triage/`: every under-triaged call, with its full trace.

Model calls are cached by input hash in `cache/` and logged to `logs/calls.jsonl`. With
`offline: true`, a run replays the cache and calls nothing.

## Production checklist

- `GET /api/health` for liveness/readiness; `Dockerfile` (CPU, non-root, health check; publish on
  `127.0.0.1` only); CI in `.github/workflows/ci.yml` (all tests, page logic, offline benchmark).
- Fine-tuned checkpoints are pinned by the sha256 of their weights (`training_manifest.json`);
  the adapter refuses mismatched weights. Every run and model records data/config hashes, seeds,
  versions and git commit.
- Tested environment: Python 3.12, `requirements-py312.lock`.

## Layout

| Path | Contents |
|---|---|
| `configs/` | `bangla.yaml` (Bangla cues, negation, hedges: engineer draft), `findings.yaml` (registry), `rules.yaml` (rules, loss matrix, thresholds), `rule_cases.yaml` (clinician test cases for every rule), `analysis.yaml` (analysis plan), `prompts.yaml`, `lexicon.yaml` (number words, units) |
| `data/schemas/` | Case card and dialogue JSON schemas |
| `data/bench/`, `data/synth/` | Reader probe sets (v3 frozen) and synthetic training calls |
| `models/` | Fine-tuned reader checkpoints with model card and training manifest |
| `src/triage/` | See the table below |
| `experiments/` | One YAML per experiment |
| `tests/` | `unittest`; `tests/fixtures.py` holds SYNTHETIC, non-clinical test rules |
| `docs/` | See the table below |

| Module in `src/triage/` | Role |
|---|---|
| `safety.py` | Hard-coded invariants |
| `config.py` | Config governance |
| `numbers.py` | Number parsing (rule 3) |
| `adapters.py` | Laya, Jev, oracle, checklist and LLM baseline readers |
| `bangla.py`, `smart.py` | Bangla language layer; smart readers (layer + Laya/Jev, or alone) |
| `synth.py`, `finetune.py` | Synthetic labelled calls; Laya fine-tuning, calibration, export |
| `bench.py` | Reader benchmark: probe sets, simulated or real (`asr-run`) ASR text, CIs, budget guard |
| `speech.py`, `roundtrip.py` | Hosted STT (Groq Whisper, Gemini Transcribe) and TTS; the ASR round-trip benchmark |
| `cache.py`, `llm.py` | Call cache/log and LLM calls |
| `state.py` | State manager |
| `engine.py` | Monte Carlo decision engine |
| `voi.py` | Question selection and stopping |
| `data.py` | Cards, splits, lock, generator, caregiver, labeling |
| `asr.py` | Transcription |
| `harness.py` | Replay and interactive modes |
| `live.py`, `live_static/` | Live test page server and browser app |
| `evaluate.py`, `experiment.py`, `report.py` | Metrics, runner and report |

| Document in `docs/` | Contents |
|---|---|
| `thesis_guide.md` | What can be claimed now, results so far, next experiments, chapter outline |
| `study_spec.md` | Full study specification |
| `PROJECT_EVALUATION.md` | Research critique and code review (concerns K0–K26) |
| `COMPLETION_PLAN.md` | Phased plan from prototype to paper |
| `PROJECT_BREAKDOWN.md` | Project overview |
| `MODEL_COMPARISON.md` | All readers side by side |
| `finetune_laya.md` | Laya fine-tuning runbook |
| `paper/paper.pdf`, `paper/paper.html` | **The paper** (two-column PDF and its HTML source) |
| `paper_draft.md` | Working notes for the paper, with the run file behind every number |
| `HANDOFF_PAPER.md` | Handoff for editing the paper |
| `issues/issue1_data_and_final_eval.md` | Decision log: data, model choice, test runs |
| `decisions.md` | Engineering decisions, for approval |
| `metrics.md` | Metric definitions |
| `preregistration.md` | Pre-registration draft |
| `data_card.md` | Data sources, splits, labels, privacy |
| `model_cards.md` | Every model used, with versions and known limits |
| `limitations_and_ethics.md` | Limitations and ethics notes |
| `consent_template.md` | Consent form for role-played calls |

## Governance

- **Clinical content.** Every config item has a `source` and a `status`. Only the PI sets
  `APPROVED`, and an approved item may not contain TODO. Dev runs may use pending content, and
  their reports say so; the final run requires everything approved.
- **Rule 6.** Dev runs cannot use the test split. Temperature fitting refuses to run before the
  test lock. The final run requires the lock to verify and the pre-registration to say
  `Status: REGISTERED`.
- **Rule 8.** Real dialogues reach a remote API only when marked de-identified.

## Safety invariants

The invariants live in `src/triage/safety.py` and are tested in `tests/test_safety.py` and
`tests/test_engine.py`:

1. Absence of rash never lowers P(ISOLATE) and never flips ISOLATE to no.
2. Any general danger sign or dengue warning/shock sign reported present forces URGENCY = GO_NOW.
3. ISOLATE and URGENCY are independent outputs.
4. A model never outputs a diagnosis, disposition or computed number.

Also, in interactive mode, a danger sign is always asked before the stopping rule may end the
call.
