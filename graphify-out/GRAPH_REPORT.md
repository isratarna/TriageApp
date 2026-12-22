# Graph Report - TriageApp  (2026-12-23)

## Corpus Check
- 193 files · ~379,562 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 28 file(s) not represented in the graph (top: .jsonl 13, (none) 6, .lock 2)

## Summary
- 3253 nodes · 6384 edges · 205 communities (167 shown, 38 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 261 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `9e4316f8`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- value
- app.js
- table
- hw-core.js
- experiment.py
- sys
- random
- sys
- App
- bangla.py
- documents
- core.js
- __main__.py
- t24_recognisers.py
- lindvall/bench.py
- cues
- expect
- PositionBiased
- synth.py
- expect
- prompts.yaml
- expect
- pathlib
- numpy
- parse
- expect
- subprocess
- Decision
- transcript
- package.json
- select_model.py
- run
- asr_reference.py
- triage/bench.py
- clip_pipeline.py
- gen_pool.py
- require
- P
- ModelExtractor
- value
- wire
- re
- absent
- live.py
- bert_baseline.py
- synth/manifest.json
- english_data.py
- findings
- selector
- Bench
- create_app
- card
- json
- steps
- source
- interactive
- kaggle_baselines.py
- localasr.py
- present
- asr_tts.py
- interactive
- interactive
- findings
- finetune.py
- systems
- Engine
- read
- when
- App.jsx
- laya06_tables.py
- systems
- dev_recalibrated.yaml
- dev_replay.yaml
- systems
- Guards
- logEvent
- train_en/manifest.json
- Jev
- service
- FACILITY_24H
- train_bn/manifest.json
- report.py
- Laya
- Selector
- live
- real_remote.py
- variety
- parse
- LiveService
- compare_readers.py
- triage_study.py
- quantities
- en_asis.jsonl
- experiment.py
- when
- abdominal_pain
- bleeding
- breathing_difficulty
- chest_indrawing
- cold_hands_feet
- convulsions
- cough
- dehydration_signs
- diarrhoea
- eye_clouding
- fast_breathing
- fever
- lethargic_or_unconscious
- malnutrition
- measles_contact
- mouth_ulcers
- persistent_vomiting
- rash
- red_eyes
- reduced_urine
- runny_nose
- unable_to_drink_or_breastfeed
- vomits_everything
- most_disputed
- build
- smallest
- PaidReader
- reading
- lexicon
- source
- numbers_bn
- main
- Uploads
- numbers.py
- no
- parameters
- implies
- pattern
- sources
- Pages
- test_bert_baseline.py
- .ask
- Corpus
- modal_noisy.py
- urgency_rules
- guidelines/manifest.json
- speech.test.mjs
- FiredRules
- connectors
- rules
- heldout_asr_probe_v3.sh
- URG-PH-3
- MedicineGate
- Scheduler
- KeyList
- second_judge
- compare_readers.sh
- ISO-PH-1
- ISO-PH-2
- ISO-PH-3
- URG-PH-1
- URG-PH-10
- URG-PH-11
- URG-PH-12
- URG-PH-13
- URG-PH-14
- URG-PH-15
- URG-PH-16
- URG-PH-2
- URG-PH-7
- URG-PH-4
- URG-PH-5
- URG-PH-6
- speech.py
- URG-PH-8
- Level
- rule_cases.yaml
- by_judge_kept_of_judged
- split
- kaggle_push.sh
- Capture
- client
- fever-rash-triage
- Decisions
- Statistics
- Labeller
- fetch.py
- LockedReader
- renderMic
- BertReader
- ConfigError
- CallView.jsx
- calibration.py
- harness.py
- csv
- RoomCall
- Rooms
- evaluate.py
- build_review.py
- renderAll
- RegistryValidation
- Folding
- DemoCalls
- walk

## God Nodes (most connected - your core abstractions)
1. `value` - 81 edges
2. `load_registry()` - 57 edges
3. `LiveService` - 43 edges
4. `wire()` - 42 edges
5. `App()` - 34 edges
6. `service()` - 29 edges
7. `expect` - 28 edges
8. `SmartExtractor` - 28 edges
9. `client()` - 28 edges
10. `value` - 27 edges

## Surprising Connections (you probably didn't know these)
- `ci()` --indirect_call--> `rows()`  [INFERRED]
  src/triage/experiment.py → experiments/build_pool_v4.py
- `child()` --uses--> `BertReader`  [INFERRED]
  experiments/cpu_speed.py → src/triage/bert_baseline.py
- `run()` --uses--> `CostCap`  [INFERRED]
  experiments/english_data.py → src/triage/gen_pool.py
- `one()` --indirect_call--> `judge_chat()`  [INFERRED]
  experiments/english_data.py → src/triage/gen_pool.py
- `main()` --uses--> `BertReader`  [INFERRED]
  experiments/export_mobile.py → src/triage/bert_baseline.py

## Import Cycles
- 2-file cycle: `experiments/lindvall/bench.py -> experiments/lindvall/score.py -> experiments/lindvall/bench.py`
- 2-file cycle: `src/triage/localasr.py -> src/triage/speech.py -> src/triage/localasr.py`

## Communities (205 total, 38 thin omitted)

### Community 0 - "value"
Cohesion: 0.02
Nodes (81): value, aat, adai, arai, baro, bish, char, chhoy (+73 more)

### Community 1 - "app.js"
Cohesion: 0.10
Nodes (36): ApiError, AUDIO_GOES_TO, bar(), chip(), exportSession(), findingName(), h(), level (+28 more)

### Community 2 - "table"
Cohesion: 0.18
Nodes (5): table(), engine(), InvariantsOnEngineOutput, Labels, MonteCarlo

### Community 3 - "hw-core.js"
Cohesion: 0.08
Nodes (35): acceptReply(), applyReply(), because(), clock(), Cutter, DANGER, describeOverride(), groupCounts() (+27 more)

### Community 4 - "experiment.py"
Cohesion: 0.07
Nodes (29): assert_not_test(), build_gold(), cohen_kappa(), _columns(), compare_labels(), export_labels(), facts(), file_sha256() (+21 more)

### Community 5 - "sys"
Cohesion: 0.15
Nodes (10): ask(), label(), lines_of(), main(), one(), norm(), parse_srt(), pieces() (+2 more)

### Community 6 - "random"
Cohesion: 0.13
Nodes (11): child(), main(), peak_mb(), series(), main(), pct(), post(), copy_call() (+3 more)

### Community 7 - "sys"
Cohesion: 0.06
Nodes (10): rows(), make(), read(), main(), split_of(), from_llm(), local(), _ok() (+2 more)

### Community 8 - "App"
Cohesion: 0.17
Nodes (21): App(), addTurn(), clearCall(), endCall(), goHome(), leaveRoom(), livePreview(), loadDemo() (+13 more)

### Community 9 - "bangla.py"
Cohesion: 0.08
Nodes (25): main(), pairs(), words(), asked_findings(), _bare_answer(), clause_spans(), clauses(), Cue (+17 more)

### Community 10 - "documents"
Cohesion: 0.04
Nodes (47): edition, file, printed_offset, publisher, title, conflicts, now, question (+39 more)

### Community 11 - "core.js"
Cohesion: 0.11
Nodes (27): followPlayback(), argmax(), bestAlternative(), cer(), compare(), coverage(), diffReadings(), editDistance() (+19 more)

### Community 12 - "__main__.py"
Cohesion: 0.09
Nodes (29): load_model(), transcribe_call(), load_registry(), card_template(), validate_card(), asr_roundtrip(), bench(), bert_train_cmd() (+21 more)

### Community 13 - "t24_recognisers.py"
Cohesion: 0.14
Nodes (17): current(), export_current(), find(), hms(), indic_conformer(), indic_transcribe(), kernel(), load_audio() (+9 more)

### Community 14 - "lindvall/bench.py"
Cohesion: 0.14
Nodes (21): azure(), call(), done_ids(), jev_one(), jev_questions(), llm_schema(), load(), load_env() (+13 more)

### Community 15 - "cues"
Cohesion: 0.06
Nodes (39): asr_variants, ambiguous, guards, heard, id, means, seen, source (+31 more)

### Community 16 - "expect"
Cohesion: 0.05
Nodes (37): cases, expect, id, tags, turns, variant, abdominal_pain, age (+29 more)

### Community 17 - "PositionBiased"
Cohesion: 0.11
Nodes (10): transcript(), mark(), warm(), pool(), rotations(), SmartExtractor, Lexical, PositionBiased (+2 more)

### Community 18 - "synth.py"
Cohesion: 0.09
Nodes (17): bucket(), Call, _findings(), generate(), Grammar, _h(), _join(), overlap() (+9 more)

### Community 19 - "expect"
Cohesion: 0.06
Nodes (35): abdominal_pain, age, bleeding, breathing_difficulty, chest_indrawing, cold_hands_feet, convulsions, cough (+27 more)

### Community 20 - "prompts.yaml"
Cohesion: 0.06
Nodes (34): caregiver, ask, opening, system, absent, not_discussed, present, dialects (+26 more)

### Community 21 - "expect"
Cohesion: 0.06
Nodes (34): cases, expect, id, tags, turns, variant, abdominal_pain, age (+26 more)

### Community 22 - "pathlib"
Cohesion: 0.07
Nodes (7): main(), run_job(), snapshot(), Clauses, Distributions, CaseCardSchema, build_study()

### Community 23 - "numpy"
Cohesion: 0.18
Nodes (18): key(), azure_full(), row(), boot_index(), ci(), gold(), _last(), latency() (+10 more)

### Community 24 - "parse"
Cohesion: 0.09
Nodes (9): is_denial(), _phrases(), candidates(), parse(), phrases(), Quantities, Candidates, Parse (+1 more)

### Community 25 - "expect"
Cohesion: 0.06
Nodes (32): cases, expect, id, tags, turns, variant, abdominal_pain, age (+24 more)

### Community 26 - "subprocess"
Cohesion: 0.19
Nodes (5): job(), sh(), job(), sh(), opus()

### Community 27 - "Decision"
Cohesion: 0.11
Nodes (15): LLMTriage, apply_invariants(), Decision, _is_dist(), validate_extraction(), LLMBaseline, decide(), const() (+7 more)

### Community 28 - "transcript"
Cohesion: 0.16
Nodes (9): texts(), build(), embeddings(), kinds(), encode(), encode_numbers(), heard_labels(), _text() (+1 more)

### Community 29 - "package.json"
Cohesion: 0.11
Nodes (19): lucide-react, react, react-dom, vite, @vitejs/plugin-react, dependencies, lucide-react@^1.95.0, react@^19.3.1 (+11 more)

### Community 30 - "select_model.py"
Cohesion: 0.09
Nodes (18): auprc(), gates(), load(), main(), versus(), category(), cue_in(), load() (+10 more)

### Community 31 - "run"
Cohesion: 0.14
Nodes (11): one(), map_to_lines(), run(), stt(), text_id(), align(), error_rates(), _norm_words() (+3 more)

### Community 32 - "asr_reference.py"
Cohesion: 0.17
Nodes (9): dev_calls(), git(), post(), recognisers(), transcribe(), wer(), words(), edits() (+1 more)

### Community 33 - "triage/bench.py"
Cohesion: 0.09
Nodes (20): _acc(), apply_condition(), asr_noise(), Budget, BudgetExceeded, build_reader(), _ci(), engineering() (+12 more)

### Community 34 - "clip_pipeline.py"
Cohesion: 0.13
Nodes (11): build_dialogue(), clip_id(), download_full_audio(), extract_clip_wav(), fetch_yt_captions(), main(), parse_json3(), segments_to_turns() (+3 more)

### Community 35 - "gen_pool.py"
Cohesion: 0.10
Nodes (18): chat(), check(), DailyLimit, _exempt(), _judge_prompt(), judge_run(), one(), _post() (+10 more)

### Community 36 - "require"
Cohesion: 0.12
Nodes (3): require(), Pipeline, CallState

### Community 37 - "P"
Cohesion: 0.23
Nodes (3): TestDeid, Calibration, P()

### Community 38 - "ModelExtractor"
Cohesion: 0.11
Nodes (7): ModelExtractor, Questions, questions_for_call(), FakeBackend, ModelExtractorTests, TempCache, WindowLabels

### Community 39 - "value"
Cohesion: 0.08
Nodes (25): value, abdominal_pain, bleeding, breathing_difficulty, chest_indrawing, cold_hands_feet, convulsions, cough (+17 more)

### Community 40 - "wire"
Cohesion: 0.20
Nodes (24): applyI18n(), audioGoesTo(), bindSetting(), checkOnDevice(), compareReaders(), init(), loadRules(), loadStatus() (+16 more)

### Community 41 - "re"
Cohesion: 0.15
Nodes (13): page_text(), problems(), squash(), key(), lay(), main(), term_lists(), main() (+5 more)

### Community 42 - "absent"
Cohesion: 0.08
Nodes (24): absent, abdominal_pain, bleeding, breathing_difficulty, chest_indrawing, cold_hands_feet, convulsions, cough (+16 more)

### Community 43 - "live.py"
Cohesion: 0.08
Nodes (10): DeleteUploads, PieceRequest, RateLimiter, RoomCreate, RoomSend, RulesUpdate, serve(), tls_files() (+2 more)

### Community 44 - "bert_baseline.py"
Cohesion: 0.17
Nodes (11): _batch(), _evaluate(), _model(), __init__(), _normalizer(), _number_accuracy(), number_loss(), pick() (+3 more)

### Community 45 - "synth/manifest.json"
Cohesion: 0.09
Nodes (22): caregiver_text_overlap_test_train, counts, dev, test, train, absent, calls, labels (+14 more)

### Community 46 - "english_data.py"
Cohesion: 0.23
Nodes (16): bengali(), build(), check(), dialogues(), empties(), kept(), label(), make() (+8 more)

### Community 47 - "findings"
Cohesion: 0.10
Nodes (19): answers, no_bn, no_rom, yes_bn, yes_rom, distractors, bn, rom (+11 more)

### Community 48 - "selector"
Cohesion: 0.26
Nodes (3): Comparators, selector(), Voi

### Community 50 - "create_app"
Cohesion: 0.08
Nodes (3): create_app(), upload_stt(), piece()

### Community 51 - "card"
Cohesion: 0.12
Nodes (6): card(), Cards, Dialogues, Labeling, SplitsAndLock, TempData

### Community 52 - "json"
Cohesion: 0.07
Nodes (16): check_against_baseline(), run(), read_case(), Stop, Throttle, prompt(), _append(), cached_call() (+8 more)

### Community 53 - "steps"
Cohesion: 0.11
Nodes (18): jobs, test, name, on, pull_request, push, permissions, contents (+10 more)

### Community 54 - "source"
Cohesion: 0.11
Nodes (17): parameters, description, id, source, status, value, approved_by, edition (+9 more)

### Community 55 - "interactive"
Cohesion: 0.11
Nodes (17): model, provider, interactive, caregiver, max_questions, stop, strategies, systems (+9 more)

### Community 56 - "kaggle_baselines.py"
Cohesion: 0.18
Nodes (13): bert_fit(), bert_proba(), build_rules(), key(), load(), main(), main_noisy(), ms_per_item() (+5 more)

### Community 57 - "localasr.py"
Cohesion: 0.16
Nodes (9): state(), cuts(), decode(), join(), missing(), _need(), _path(), _recognizer() (+1 more)

### Community 58 - "present"
Cohesion: 0.12
Nodes (17): present, abdominal_pain, bleeding, breathing_difficulty, convulsions, cough, diarrhoea, fever (+9 more)

### Community 59 - "asr_tts.py"
Cohesion: 0.21
Nodes (9): build(), channel(), edits(), find(), lines(), sample(), voices(), words() (+1 more)

### Community 60 - "interactive"
Cohesion: 0.12
Nodes (16): model, provider, interactive, caregiver, max_questions, stop, strategies, systems (+8 more)

### Community 61 - "interactive"
Cohesion: 0.12
Nodes (16): model, provider, interactive, caregiver, max_questions, stop, strategies, systems (+8 more)

### Community 62 - "findings"
Cohesion: 0.12
Nodes (15): findings, answer_type, bn, decision_relevance, en, id, safety_class, source (+7 more)

### Community 63 - "finetune.py"
Cohesion: 0.21
Nodes (14): _batches(), build_items(), collate(), evaluate_items(), export(), fit_temperature(), model_card(), pretrained_base() (+6 more)

### Community 64 - "systems"
Cohesion: 0.12
Nodes (15): via, calibration_from, mode, name, reference, splits, systems, backend (+7 more)

### Community 65 - "Engine"
Cohesion: 0.12
Nodes (4): Engine, forced(), closure(), ConfigGuards

### Community 67 - "when"
Cohesion: 0.13
Nodes (15): when, abdominal_pain, age, bleeding, breathing_difficulty, chest_indrawing, cold_hands_feet, convulsions (+7 more)

### Community 68 - "App.jsx"
Cohesion: 0.23
Nodes (8): fetchStatus(), Header(), NO_SCORE, postJson(), runScore(), sleep(), StartView(), Library()

### Community 69 - "laya06_tables.py"
Cohesion: 0.22
Nodes (7): conf(), diff(), limit(), load(), main(), averaged(), main()

### Community 70 - "systems"
Cohesion: 0.13
Nodes (14): via, mode, name, reference, splits, systems, backend, examples (+6 more)

### Community 71 - "dev_recalibrated.yaml"
Cohesion: 0.13
Nodes (14): via, calibration_from, mode, name, offline, reference, splits, systems (+6 more)

### Community 72 - "dev_replay.yaml"
Cohesion: 0.13
Nodes (14): via, mode, name, offline, reference, splits, systems, backend (+6 more)

### Community 73 - "systems"
Cohesion: 0.13
Nodes (14): via, mode, name, reference, splits, systems, backend, gate (+6 more)

### Community 75 - "logEvent"
Cohesion: 0.24
Nodes (19): addServerTranscript(), addTyped(), callTime(), enterLine(), heardForLine(), logEvent(), needAttest(), nextLine() (+11 more)

### Community 76 - "train_en/manifest.json"
Cohesion: 0.14
Nodes (13): both_agree_on_all_23, dialogues, dropped_over_1024_tokens, kept, kept_by_labels, labelled, gptoss120, llama33 (+5 more)

### Community 78 - "service"
Cohesion: 0.33
Nodes (5): FakeReader, Scoring, service(), SmartReaders, turns()

### Community 79 - "FACILITY_24H"
Cohesion: 0.15
Nodes (13): FACILITY_24H, GO_NOW, HOME_CARE_CALLBACK, FACILITY_24H, GO_NOW, HOME_CARE_CALLBACK, FACILITY_24H, GO_NOW (+5 more)

### Community 80 - "train_bn/manifest.json"
Cohesion: 0.15
Nodes (12): attempts, generator, judged, kept, known_limits, labels, never, passed_generator_checks (+4 more)

### Community 81 - "report.py"
Cohesion: 0.31
Nodes (9): _axes(), ci(), fmt(), _legend(), _line(), reliability_figure(), risk_coverage_figure(), table() (+1 more)

### Community 83 - "Selector"
Cohesion: 0.20
Nodes (3): _answer(), Selector, Groups

### Community 84 - "live"
Cohesion: 0.17
Nodes (4): live(), RulesEditor, SpeechToText, fake()

### Community 85 - "real_remote.py"
Cohesion: 0.18
Nodes (10): main(), label(), safe(), main(), ask(), one(), one(), schema() (+2 more)

### Community 86 - "variety"
Cohesion: 0.18
Nodes (11): variety, Bangla with many English words mixed in (code-mixed), in Bengali script, Banglish: Bangla written in Latin letters with informal, inconsistent spelling, colloquial Bangla as spoken in Kolkata / West Bengal, in Bengali script, standard colloquial Bangla as spoken in Bangladesh, in Bengali script, the Barishal regional dialect of Bangla, in Bengali script, the Chittagonian regional dialect of Bangla, in Bengali script, the Mymensingh regional dialect of Bangla, in Bengali script (+3 more)

### Community 87 - "parse"
Cohesion: 0.19
Nodes (7): CardOracle, _one_hot(), OracleExtractor, _span(), load_gold(), make(), Oracles

### Community 88 - "LiveService"
Cohesion: 0.10
Nodes (4): fired_rules(), LiveService, add_turn(), ScoreRequest

### Community 89 - "compare_readers.py"
Cohesion: 0.43
Nodes (4): f3(), main(), ms(), stated()

### Community 90 - "triage_study.py"
Cohesion: 0.26
Nodes (11): certain(), check(), classifier(), dev_calls(), engine(), f1(), lines(), llm() (+3 more)

### Community 91 - "quantities"
Cohesion: 0.20
Nodes (10): ask_bn, bn, ask_bn, bn, ask_bn, bn, quantities, age (+2 more)

### Community 92 - "en_asis.jsonl"
Cohesion: 0.22
Nodes (10): mts, by_source, calls, sha256, by_source, calls, sha256, files (+2 more)

### Community 93 - "experiment.py"
Cohesion: 0.23
Nodes (8): _unfilled(), age_band(), _by_system(), calibrate(), now(), pending_items(), subgroups(), versions()

### Community 94 - "when"
Cohesion: 0.22
Nodes (9): isolate_rules, id, status, when, cough, fever, rash, red_eyes (+1 more)

### Community 95 - "abdominal_pain"
Cohesion: 0.22
Nodes (9): ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent, rom_present (+1 more)

### Community 96 - "bleeding"
Cohesion: 0.22
Nodes (9): ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent, rom_present (+1 more)

### Community 97 - "breathing_difficulty"
Cohesion: 0.22
Nodes (9): ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent, rom_present (+1 more)

### Community 98 - "chest_indrawing"
Cohesion: 0.22
Nodes (9): ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent, rom_present (+1 more)

### Community 99 - "cold_hands_feet"
Cohesion: 0.22
Nodes (9): ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent, rom_present (+1 more)

### Community 100 - "convulsions"
Cohesion: 0.22
Nodes (9): ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent, rom_present (+1 more)

### Community 101 - "cough"
Cohesion: 0.22
Nodes (9): ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent, rom_present (+1 more)

### Community 102 - "dehydration_signs"
Cohesion: 0.22
Nodes (9): ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent, rom_present (+1 more)

### Community 103 - "diarrhoea"
Cohesion: 0.22
Nodes (9): ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent, rom_present (+1 more)

### Community 104 - "eye_clouding"
Cohesion: 0.22
Nodes (9): ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent, rom_present (+1 more)

### Community 105 - "fast_breathing"
Cohesion: 0.22
Nodes (9): ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent, rom_present (+1 more)

### Community 106 - "fever"
Cohesion: 0.22
Nodes (9): ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent, rom_present (+1 more)

### Community 107 - "lethargic_or_unconscious"
Cohesion: 0.22
Nodes (9): lethargic_or_unconscious, ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent (+1 more)

### Community 108 - "malnutrition"
Cohesion: 0.22
Nodes (9): malnutrition, ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent (+1 more)

### Community 109 - "measles_contact"
Cohesion: 0.22
Nodes (9): measles_contact, ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent (+1 more)

### Community 110 - "mouth_ulcers"
Cohesion: 0.22
Nodes (9): mouth_ulcers, ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent (+1 more)

### Community 111 - "persistent_vomiting"
Cohesion: 0.22
Nodes (9): persistent_vomiting, ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent (+1 more)

### Community 112 - "rash"
Cohesion: 0.22
Nodes (9): rash, ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent (+1 more)

### Community 113 - "red_eyes"
Cohesion: 0.22
Nodes (9): red_eyes, ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent (+1 more)

### Community 114 - "reduced_urine"
Cohesion: 0.22
Nodes (9): reduced_urine, ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent (+1 more)

### Community 115 - "runny_nose"
Cohesion: 0.22
Nodes (9): runny_nose, ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent (+1 more)

### Community 116 - "unable_to_drink_or_breastfeed"
Cohesion: 0.22
Nodes (9): unable_to_drink_or_breastfeed, ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent (+1 more)

### Community 117 - "vomits_everything"
Cohesion: 0.22
Nodes (9): vomits_everything, ask_bn, ask_rom, bn_absent, bn_present, cm_absent, cm_present, rom_absent (+1 more)

### Community 118 - "most_disputed"
Cohesion: 0.22
Nodes (9): abdominal_pain, breathing_difficulty, eye_clouding, lethargic_or_unconscious, persistent_vomiting, red_eyes, unable_to_drink_or_breastfeed, vomits_everything (+1 more)

### Community 119 - "build"
Cohesion: 0.22
Nodes (3): export(), full_mask(), OneCall

### Community 120 - "smallest"
Cohesion: 0.22
Nodes (3): smallest(), ExportMobile, __init__()

### Community 122 - "reading"
Cohesion: 0.26
Nodes (4): reading(), Escalation, state(), UpdateRules

### Community 123 - "lexicon"
Cohesion: 0.25
Nodes (7): lexicon, id, source, status, author, reviewed_by, version

### Community 124 - "source"
Cohesion: 0.43
Nodes (8): source, document, edition, pdf_page, printed_page, publisher, quote, source

### Community 125 - "numbers_bn"
Cohesion: 0.25
Nodes (8): numbers_bn, এক, চার, ছয়, তিন, দুই, পাঁচ, সাত

### Community 126 - "main"
Cohesion: 0.16
Nodes (8): cases(), main(), check(), OnnxReader, read(), score(), to_ort(), compare()

### Community 128 - "numbers.py"
Cohesion: 0.15
Nodes (10): words(), _is_number(), load_config(), load_scripts(), lexicon(), located(), norm(), _number() (+2 more)

### Community 129 - "no"
Cohesion: 0.29
Nodes (7): no, yes, no, yes, isolate, no, yes

### Community 130 - "parameters"
Cohesion: 0.29
Nodes (7): parameters, description, id, source, status, not clinical, placeholder

### Community 131 - "implies"
Cohesion: 0.29
Nodes (7): vomits_everything, implies, persistent_vomiting, vomits_everything, absent, persistent_vomiting, present

### Community 132 - "pattern"
Cohesion: 0.29
Nodes (7): pattern, correction, hedge, negation, numbers, plain, sibling_distractor

### Community 133 - "sources"
Cohesion: 0.29
Nodes (7): commit, licence, commit, licence, sources, aci-bench, MTS-Dialog

### Community 136 - "test_bert_baseline.py"
Cohesion: 0.13
Nodes (6): number_targets(), CharTok, MaxLen, Numbers, __init__(), Tok

### Community 140 - "urgency_rules"
Cohesion: 0.33
Nodes (5): urgency_rules, id, status, then, version

### Community 141 - "guidelines/manifest.json"
Cohesion: 0.33
Nodes (5): by_hand, failed, files, not_visited, user_agent

### Community 142 - "speech.test.mjs"
Cohesion: 0.13
Nodes (7): Voice, pickVoice(), ttsChunks(), NEW, makeT(), TEXT, TIPS

### Community 144 - "connectors"
Cohesion: 0.40
Nodes (5): connectors, bn, contrast_bn, contrast_rom, rom

### Community 145 - "rules"
Cohesion: 0.40
Nodes (5): rules, URG-PH-9, doc, page, quotes

### Community 146 - "heldout_asr_probe_v3.sh"
Cohesion: 0.50
Nodes (4): PYTHONIOENCODING, PYTHONUNBUFFERED, retry(), heldout_asr_probe_v3.sh script

### Community 147 - "URG-PH-3"
Cohesion: 0.50
Nodes (4): URG-PH-3, doc, page, quotes

### Community 151 - "second_judge"
Cohesion: 0.50
Nodes (4): second_judge, judge, kept, read

### Community 152 - "compare_readers.sh"
Cohesion: 0.50
Nodes (3): PYTHONIOENCODING, PYTHONUNBUFFERED, compare_readers.sh script

### Community 153 - "ISO-PH-1"
Cohesion: 0.50
Nodes (4): doc, page, quotes, ISO-PH-1

### Community 154 - "ISO-PH-2"
Cohesion: 0.50
Nodes (4): doc, page, quotes, ISO-PH-2

### Community 155 - "ISO-PH-3"
Cohesion: 0.50
Nodes (4): doc, page, quotes, ISO-PH-3

### Community 156 - "URG-PH-1"
Cohesion: 0.50
Nodes (4): URG-PH-1, doc, page, quotes

### Community 157 - "URG-PH-10"
Cohesion: 0.50
Nodes (4): URG-PH-10, doc, page, quotes

### Community 158 - "URG-PH-11"
Cohesion: 0.50
Nodes (4): URG-PH-11, doc, page, quotes

### Community 159 - "URG-PH-12"
Cohesion: 0.50
Nodes (4): URG-PH-12, doc, page, quotes

### Community 160 - "URG-PH-13"
Cohesion: 0.50
Nodes (4): URG-PH-13, doc, page, quotes

### Community 161 - "URG-PH-14"
Cohesion: 0.50
Nodes (4): URG-PH-14, doc, page, quotes

### Community 162 - "URG-PH-15"
Cohesion: 0.50
Nodes (4): URG-PH-15, doc, page, quotes

### Community 163 - "URG-PH-16"
Cohesion: 0.50
Nodes (4): URG-PH-16, doc, page, quotes

### Community 164 - "URG-PH-2"
Cohesion: 0.50
Nodes (4): URG-PH-2, doc, page, quotes

### Community 165 - "URG-PH-7"
Cohesion: 0.50
Nodes (4): URG-PH-7, doc, page, quotes

### Community 166 - "URG-PH-4"
Cohesion: 0.50
Nodes (4): URG-PH-4, doc, page, quotes

### Community 167 - "URG-PH-5"
Cohesion: 0.50
Nodes (4): URG-PH-5, doc, page, quotes

### Community 168 - "URG-PH-6"
Cohesion: 0.50
Nodes (4): URG-PH-6, doc, page, quotes

### Community 169 - "speech.py"
Cohesion: 0.12
Nodes (16): call_model(), groq_chat(), openrouter_chat(), fn(), clip(), _http(), _key(), _keys() (+8 more)

### Community 170 - "URG-PH-8"
Cohesion: 0.50
Nodes (4): URG-PH-8, doc, page, quotes

### Community 173 - "by_judge_kept_of_judged"
Cohesion: 0.67
Nodes (3): by_judge_kept_of_judged, gemini-3.5-flash-lite, llama33

### Community 174 - "split"
Cohesion: 0.67
Nodes (3): split, dev, train

### Community 177 - "client"
Cohesion: 0.19
Nodes (4): client(), Decisions, http_error(), Privacy

### Community 183 - "fetch.py"
Cohesion: 0.12
Nodes (8): check(), clean(), crawl(), Fetcher, redirect_request(), Links, Refused, site()

### Community 186 - "renderMic"
Cohesion: 0.20
Nodes (4): renderMic(), ServerSpeech, Speech, restartDelay()

### Community 188 - "BertReader"
Cohesion: 0.43
Nodes (4): BertReader, sha256_file(), mark(), warm()

### Community 191 - "ConfigError"
Cohesion: 0.08
Nodes (11): ChecklistExtractor, ConfigError, load_params(), load_rules(), Study, analysis(), Checklist, ClinicalRuleCases (+3 more)

### Community 192 - "CallView.jsx"
Cohesion: 0.21
Nodes (16): AskTile(), CallView(), Conversation(), EditRow(), Elapsed(), Findings(), IsoTile(), LEVEL_ICON (+8 more)

### Community 194 - "harness.py"
Cohesion: 0.07
Nodes (14): CacheMiss, assert_shareable(), _calls(), interactive(), feed(), LLMSystem, recalibrate(), replay() (+6 more)

### Community 197 - "RoomCall"
Cohesion: 0.23
Nodes (5): post(), RoomBar(), RoomCall, RoomSetup(), sleep()

### Community 201 - "evaluate.py"
Cohesion: 0.06
Nodes (30): block(), gold_state(), apply_temperature(), arrays(), brier(), cluster_ci(), confusion(), ece() (+22 more)

### Community 204 - "renderAll"
Cohesion: 0.14
Nodes (23): askQuestion(), clearForOpen(), closeRecording(), currentSpeaker(), deleteRecordings(), fmtClock(), onEditClose(), openError() (+15 more)

## Knowledge Gaps
- **5 isolated node(s):** `PYTHONIOENCODING`, `PYTHONUNBUFFERED`, `PYTHONIOENCODING`, `PYTHONUNBUFFERED`, `fever-rash-triage`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 1598 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **38 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `load_registry()` connect `__main__.py` to `numbers.py`, `random`, `sys`, `test_bert_baseline.py`, `.ask`, `Pages`, `PositionBiased`, `pathlib`, `Decision`, `triage/bench.py`, `gen_pool.py`, `live.py`, `bert_baseline.py`, `english_data.py`, `json`, `finetune.py`, `ConfigError`, `RegistryValidation`, `service`, `real_remote.py`, `triage_study.py`, `experiment.py`, `PaidReader`, `main`?**
  _High betweenness centrality (0.022) - this node is a cross-community bridge._
- **What connects `PYTHONIOENCODING`, `PYTHONUNBUFFERED`, `PYTHONIOENCODING` to the rest of the system?**
  _5 weakly-connected nodes found - possible missing edges._
- **Should `value` be split into smaller, more focused modules?**
  _Cohesion score 0.024691358024691357 - nodes in this community are weakly interconnected._
- **Why does `Selector` connect `Selector` to `Engine`, `harness.py`, `require`, `live.py`, `selector`, `json`, `LiveService`, `experiment.py`, `ConfigError`?**
  _High betweenness centrality (0.009) - this node is a cross-community bridge._
- **Should `app.js` be split into smaller, more focused modules?**
  _Cohesion score 0.09815078236130868 - nodes in this community are weakly interconnected._
- **Why does `Decision` connect `Decision` to `Engine`, `harness.py`, `engine.py`, `json`?**
  _High betweenness centrality (0.008) - this node is a cross-community bridge._
- **Should `hw-core.js` be split into smaller, more focused modules?**
  _Cohesion score 0.08305647840531562 - nodes in this community are weakly interconnected._