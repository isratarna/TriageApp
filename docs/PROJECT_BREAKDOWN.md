# Project breakdown

**Real-Time Typed-Decision Triage for Fever-Rash Illness in Bangla: A System-1 AI Co-Pilot for
Measles–Dengue Differentiation During Bangladesh's 2026 Concurrent Outbreaks**

A research prototype and evaluation framework. It is decision support only, never an autonomous
diagnosis, and it is not for use with real patients.

This file is the one-page map of the project. The full specification is in `study_spec.md`.

---

## 1. Status at a glance

| Area | State |
|---|---|
| Code, milestones M1–M8 + language layer + speech (2026-10-04) | Built and tested: 174 Python tests and 17 JavaScript tests pass |
| Clinical content (rules, thresholds, Bangla wording, danger-sign tags) | Awaiting clinician review. **Engineer placeholders** in `rules.yaml` and 7 `safety_class` values (PI request, to test the live page); every item says so and final runs refuse them |
| Case cards, dialogues, gold labels | **None yet** |
| Study results | **None.** Nothing has been estimated or filled in. |
| Readers | Held-out probe v3, accuracy on stated findings: `jev` 0.960, `jev-smart` 0.900, `laya-smart-fast` 0.880, `laya-smart` 0.860, `lexical` 0.860, plain `laya` 0.240 (44% false absent). Jev key replaced 2026-10-04 and verified. |
| Speech to text | Browser, Groq Whisper large-v3/turbo, Gemini 3.5 Transcribe. Synthetic-speech round trip: Whisper WER 0.64 / CER 0.32 on the dev scripts, mostly sound-spellings, which the new `asr_variants` repairs (missed present 0.69 -> 0.24 on dev). Held-out speech test queued (`experiments/heldout_asr_probe_v3.sh`, waits for free-tier quota). |
| LLM baseline and dialogue generator | Built; not run, because there are no Anthropic or OpenAI keys |
| Live test page | Works end to end: server or browser STT, explicit Send / Auto-send / Cancel with timing, rules editor, decisions on placeholders, next question with its reasons. Per caregiver turn, uncached median: lexical 0.5 s, jev 1.0 s, jev-smart 1.3 s, laya-smart-fast 5.3 s, plain laya 17 s (`docs/MODEL_COMPARISON.md`). Decision card shows per-turn change and the expected loss behind each label. |
| Pre-registration | Draft |
| Git | Initialized: first commit `e0abc41`. Later work is uncommitted. |

---

## 2. What the system does

After every caregiver utterance on a Bangla phone call, the system outputs:

1. **ISOLATE**: suspected measles needing airborne isolation (yes/no + probability).
2. **URGENCY**: GO_NOW, FACILITY_24H or HOME_CARE_CALLBACK (+ probabilities).
3. **NEXT QUESTION**: the undiscussed finding most likely to change 1 or 2.
4. **ESCALATE TO CLINICIAN**: raised when reading uncertainty on a decision-critical finding persists.

**Core design: the model reads, code decides.** A typed-decision model only reports whether each
finding was said to be present, absent or not discussed. Code and clinician-approved rules turn
those readings into decisions.

```
speech ─► speech-to-text ─► reader (Jev / Laya) ─► findings table ─► rules + Monte Carlo ─► safety invariants ─► outputs 1–4
                              │                        (state.py)        (engine.py)          (safety.py)
                              └─ numbers parsed in code (numbers.py)                         NEXT QUESTION: voi.py
```

---

## 3. Research questions and how each is answered

| RQ | Question | Where it is measured |
|---|---|---|
| RQ1 | Are typed-decision readers accurate and calibrated on Bangla, Banglish, code-mixed and ASR text, and does recalibration fix them? | `dev_replay` → `calibrate` → `dev_recalibrated`. Accuracy, macro-F1, ECE (equal-width and adaptive), Brier, reliability diagrams. |
| RQ2 | Does "reader + rules" under-triage less than an LLM deciding end to end, or a keyword checklist, at matched escalation rates? | `dev_replay` / `final_test`. Under-triage (primary outcome), risk–coverage, McNemar + paired cluster bootstrap, Holm correction. |
| RQ3 | Does VOI questioning with a calibrated stop reach safe decisions with fewer questions than a fixed order? | `dev_interactive`. Questions to decision, time-to-flag, under-triage. |

---

## 4. Non-negotiable rules, and where code enforces them

| Rule | Enforcement |
|---|---|
| 1. No clinical content from memory | All rules, thresholds and wording live in `configs/` with `source` and `status`. The final run loads only APPROVED items, and an APPROVED item may not contain TODO (`config.py`). |
| 2. Safety invariants | `safety.py`, wrapping every engine: rash absence never lowers isolation; any danger sign reported present means GO_NOW; ISOLATE and URGENCY are independent; model output is validated so it can never carry a decision. |
| 3. No arithmetic by the model | `numbers.py` parses Bangla, Banglish and English numbers and units. The model only chooses a phrase. |
| 4. No invented API parameters | Every adapter cites the docs it follows. Model versions are pinned, and the served version is checked and logged on every call. |
| 5. No fabricated results | Failed calls are recorded and counted. Dev reports are stamped as diagnostics, and the page shows decisions as locked instead of inventing them. |
| 6. Test set locked before tuning | `lock-test` hashes the test cards and dialogues. Calibration refuses to run before the lock, dev runs refuse the test split, and the final run needs the lock plus a REGISTERED pre-registration. |
| 7. Reproducibility | Seeds; config hashes in every run manifest; every model call cached by input hash; `requirements.lock`; one command per experiment. |
| 8. No real identifiers | The card schema allows no extra fields. Real dialogues must be marked de-identified before any remote call, and the live page requires a no-patient-data confirmation. |

---

## 5. Repository map

### `configs/`: everything a clinician or the PI must review

| File | Contents | State |
|---|---|---|
| `findings.yaml` | 27 findings (23 present/absent/not discussed, 4 quantities) | Bangla wording, synonyms, relevance and safety class are TODO |
| `rules.yaml` | Rule format, loss matrix, base rates, thresholds, question order | Every rule and value is TODO |
| `rule_cases.yaml` | Clinician test cases, one or more per rule | Empty |
| `analysis.yaml` | Bootstrap, seed, Monte Carlo samples, splits, escalation rates, sample-size inputs | Engineering defaults proposed; sample-size inputs TODO |
| `bangla.yaml` | Bangla cue lexicon, negation, hedges, spelling folds, fusion weights | Engineer draft; needs a native speaker |
| `prompts.yaml` | Reader questions, LLM baseline, generator and caregiver prompts | Engineering; hashed per run |
| `lexicon.yaml` | Number and unit words | Engineer draft; needs a native speaker |
| `live_scripts.yaml` | 8 read-aloud scripts for the live page | Engineer draft; needs a native speaker |

### `src/triage/`

| Module | Role |
|---|---|
| `safety.py` | Hard-coded invariants, the `Decision` type, and model-output validation |
| `config.py` | Config loading and governance (source/status/TODO checks) |
| `numbers.py` | Number and unit parsing in code; compound ages ("2 years 3 months") |
| `adapters.py` | Readers: Laya (local, pinned revision), Jev (direct or OpenRouter), oracle, keyword checklist, LLM baseline |
| `bangla.py` | Bangla language layer: folding, clauses, cues, negation scope, hedges, yes/no answers |
| `smart.py` | Smart reader: gating, focused state, option rotation, fusion with a model |
| `bench.py` | Reader benchmark (`python -m triage bench`) |
| `cache.py`, `llm.py` | Call cache and log; Anthropic and OpenAI JSON calls |
| `state.py` | Rolling window + findings table; update rules U1–U5 and escalation rule E1 |
| `engine.py` | Monte Carlo over findings; labels by lowest expected loss; invariants applied |
| `voi.py` | Next question by VOI, fixed order or random order; stopping rule; danger signs always asked |
| `data.py` | Case cards, splits, test lock, dialogue generator, simulated caregiver, labeling, κ, gold |
| `asr.py` | faster-whisper transcription for role-played calls |
| `harness.py` | Replay mode and interactive mode, with per-turn traces |
| `evaluate.py`, `experiment.py`, `report.py` | Metrics and statistics, experiment runner, markdown report with figures |
| `live.py`, `live_static/` | Live test server (FastAPI, localhost only) and page (plain HTML/CSS/JavaScript) |

### Other folders

| Folder | Contents |
|---|---|
| `experiments/` | One YAML per experiment: `dev_replay`, `dev_recalibrated`, `dev_ablations`, `dev_interactive`, `dev_interactive_complete`, `final_test`, `final_interactive` |
| `data/schemas/` | Case card and dialogue JSON schemas. Cards, dialogues and gold labels will live here. |
| `tests/` | Python `unittest` suite and `tests/js` for page logic. `fixtures.py` holds SYNTHETIC, non-clinical rules. |
| `docs/` | Specification, decisions log, metrics, pre-registration, data and model cards, limitations and ethics, consent template, this file |
| `runs/`, `cache/`, `logs/` | Outputs, git-ignored |

---

## 6. Milestones

| # | Milestone | Delivered |
|---|---|---|
| M1 | Skeleton, pending configs, schemas, invariant tests | Configs with source/status, card schema, 4 invariants each tested (every guard was removed in turn to check its tests fail) |
| M2 | Adapters, logging, caching, smoke tests | Laya and Jev adapters written from their docs, call cache and log, `smoke` command (Laya and Jev verified live) |
| M3 | State, engine, uncertainty | Update rules U1–U5, E1; Monte Carlo with a tested independence assumption; decisions by expected loss |
| M4 | VOI and stopping | VOI, fixed and random selectors; stopping rule that never skips danger signs |
| M5 | Data tooling | Card template and validation, splits by card, test lock, generator, caregiver, labeling with κ and adjudication, ASR |
| M6 | Harnesses | Replay and interactive modes with full traces; failures recorded, never skipped |
| M7 | Evaluation and reports | All metrics in `metrics.md`, clustered CIs, paired tests with Holm, report with figures, error-analysis export |
| M8 | Pre-registration and final run | Draft pre-registration, final-run gates enforced in code, data and model cards, ethics notes, consent template |
| Extra | Live test page | Speech → real-time finding scores, scripts, simulation, export, security safeguards |

---

## 7. What has actually been run

| Run | Result | Caveat |
|---|---|---|
| Laya smoke test (one sentence) | Near-uniform readings; missed stated rash, fever and red eyes | Matches its README: near chance zero-shot |
| Jev smoke test via OpenRouter | Every finding correct; "তিন দিন" parsed as 3 days; 2.5 s, $0.000036 | One sentence |
| Informal probe, 6 sentences × 3 findings | Jev 17/18, Laya 8/18 | Engineer-written, not clinician-labeled. Jev's one miss was a confident misreading of vague wording. |
| README example through our loader | Laya correct and confident | Shows the integration is sound; the problem is the task |
| Live page, `measles-clear` script, real Jev | 22/25 match with the script; 0.8 s from speech to scores; no errors | Jev marked unasked breathing and dehydration findings absent after one denial |
| Live page with Laya | Works, about 6 s per utterance on CPU | Too slow for true real time (fixed 2026-10-04, below) |
| **2026-10-04** Reader benchmark, probe v2 (29 cases) | Stated-finding accuracy: lexical 0.867, laya-smart 0.889, laya-smart no rotation 0.911 (2.5x faster), plain laya 0.244 | v2 not fully held out for smart readers |
| **2026-10-04** Reader benchmark, held-out probe v3 (37 cases) | jev 0.960 (false absent 0.009), jev-smart 0.900 (0.000), laya-smart-fast 0.880, laya-smart 0.860, lexical 0.860, plain laya 0.240 (0.439) | Engineer-written, 50 stated findings; one finding = 0.02 |
| **2026-10-04** ASR round trip, dev scripts | Groq Whisper large-v3 WER 0.64 / CER 0.32, turbo 0.73 / 0.41; vocabulary prompt did not help and dropped text on long audio | Synthetic speech from one TTS vendor |
| **2026-10-04** ASR repairs, dev scripts (in-sample) | Lexical missed-present 0.686 -> 0.244 (clean), 0.616 -> 0.372 (phone); false absent 0 | Held-out check queued on probe v3 |
| **2026-10-04** Laya profiling | 27 questions x whole call (plain) or 3 rotations x asked findings (smart), 4 of 8 threads; now 8 threads + one rotation | CPU only, i5-1145G7 |

---

## 8. Decisions awaiting the PI

1. Make Jev the reference pipeline for RQ2/RQ3, keeping zero-shot Laya in RQ1 only.
2. Whether to add a pre-registered **fine-tuned Laya** arm, trained on the train split only.
3. The "danger signs are always asked" stopping-rule safeguard.
4. Interpreting the RQ2 checklist comparator as keyword matching feeding the same rules.
5. Model choices: `claude-opus-5` as baseline; `gpt-5.5-2026-04-23` as generator and caregiver.
6. Whether to add a "caregiver doesn't know" state alongside present / absent / not discussed.
7. OpenRouter data settings (`data_collection: deny`, `zdr`) before any real data is sent.
8. Pre-registration TODOs: primary escalation rate, non-inferiority margin, sample-size inputs.
9. **Placeholders** in `rules.yaml` / `findings.yaml`: replace with sourced values (Settings page
   or the files). The placeholder loss is now 3:1 (PI choice 2026-10-04): at 10:1 URGENCY stayed
   GO_NOW even after every danger sign was denied (P 0.25 -> 0.20, threshold 1/11). With no danger
   sign asked, P(GO_NOW) sits at about 0.25 (seven signs x about 4% doubt each), right at the 3:1
   threshold, so the page keeps asking for them.
10. **Correlated evidence.** The engine samples findings independently, so one clause's doubt
    ("কোনোটাই নেই" for seven signs) counts seven times. Accept, or model one error per clause.
11. **Smart vs plain reader.** The language layer removes false "absent" readings but loses recall
    on phrasings the lexicon lacks (held-out: jev 0.960 vs jev-smart 0.900). Options: let the model
    see every finding the health worker asked about plus a low-confidence sweep, or grow the
    lexicon from labelled data.
12. **Speech engine** for the study arm: Groq Whisper (cheap, sound-spellings, needs repairs) vs
    Gemini Transcribe (looked more accurate, 25 requests/day free) vs a fine-tuned Bangla model.
13. **Rotate the API keys** that were pasted in chat (Groq, Gemini, OpenRouter) after testing.

## 9. What is needed from clinicians

- Rules, loss matrix, base rates and thresholds in `rules.yaml`, with sources.
- Danger-sign and warning-sign tags, Bangla wording and colloquial synonyms in `findings.yaml`.
- Approved test cases in `rule_cases.yaml`.
- Case cards (`python -m triage card-template`).
- Two independent labelers for each dialogue batch, plus an adjudicator.
- Native-speaker review of `lexicon.yaml` and `live_scripts.yaml`.
- Ethics approval before role-play recordings or DocTalkBN use.

---

## 10. From here to results

```
clinicians fill configs + cards ─► validate-cards ─► split ─► lock-test
   ─► generate dialogues ─► export-labels ─► compare-labels ─► build-gold
   ─► run dev_replay ─► calibrate ─► run dev_recalibrated / dev_ablations / dev_interactive
   ─► finalize pre-registration (Status: REGISTERED) ─► run final_test + final_interactive
```

## 11. Commands

```
pip install -r requirements.lock && pip install -e ".[live,laya,llm,asr]"
python -m unittest discover -s tests          # 174 Python tests
node --test tests/js/*.test.mjs               # 17 page-logic tests
python -m triage asr-roundtrip --set scripts  # TTS -> STT round trip (keys in .env)
bash experiments/heldout_asr_probe_v3.sh      # held-out speech test, resumes after quota
python -m triage bench --readers lexical      # reader benchmark, offline
python -m triage smoke jev --via openrouter   # needs OPENROUTER_API_KEY
python -m triage live --open                  # live test page, http://127.0.0.1:8765
python -m triage run experiments/dev_replay.yaml
```

## 12. Known limitations

These are covered in full in `limitations_and_ethics.md`:
- Findings are assumed independent in the Monte Carlo.
- Unknown numbers count as a coin flip in rule conditions.
- Synthetic dialogues carry the generator model's biases.
- The number lexicon and scripts were drafted by a non-native speaker.
- There is no DocTalkBN loader, because its file format isn't documented.
- The TTS→ASR round trip uses one vendor's synthetic voices; real role-play recordings remain
  the real test. Free-tier quotas (TTS 10/day/model, Gemini Transcribe 25/day) limit its size.
- ASR repairs are a hand-curated table from one development round trip; an ambiguous one
  (গায়ে জোর নাই = no strength) can still flip fever to absent, at lower confidence
  (`asr-traps` script).
- The energy VAD on the page mis-cuts in loud rooms; a neural VAD would be more robust.
- McNemar ignores clustering; the cluster bootstrap is the primary inference.
- Browser speech recognition sends audio to the vendor unless on-device recognition is on.
