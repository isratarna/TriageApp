# Design decisions log

Engineering decisions that are not clinical content. Each is proposed at its milestone and
needs PI approval. Clinical content lives only in `configs/` with source + status.

## M1

1. **The rule format is monotone** (`configs/rules.yaml`). A rule can only set ISOLATE to yes
   or raise URGENCY. URGENCY is the highest level among the rules that fire, or
   `default_urgency` if none fire. No rule can lower an output, so the safety guards only
   have to watch for evidence that stops a rule from firing. OR is written as separate
   rules. Numeric conditions are deferred to M3.

2. **Invariant 1 uses the strong reading.** When rash is reported absent, or the reader puts
   any probability on "absent", the engine is re-run with that probability moved to
   not_discussed. P(ISOLATE) and ISOLATE are the maximum of the two runs. So absence of
   rash can never lower P(ISOLATE), to zero or at all, and can never flip ISOLATE to no.
   For isolation, it counts as if rash had never been asked about. The weaker
   alternative, "P(ISOLATE) > 0 whenever rash is absent", allows arbitrarily small
   values and was not used.

3. **Invariant 2 forces the label, not the probabilities.** If a finding whose `safety_class`
   is a danger sign, dengue warning sign or dengue shock sign has committed state
   `present`, URGENCY = GO_NOW. P(URGENCY) is reported as computed, so calibration
   metrics stay honest, and the override is recorded in `Decision.overrides`. The
   state manager (M3) owns the threshold at which a finding is committed as "present".

4. **Invariant 3 is structural.** `Decision` has separate ISOLATE and URGENCY fields and
   nothing couples them. Each guard edits only its own output.

5. **Invariant 4 is enforced where model output is parsed.** `validate_extraction` accepts
   only registered finding ids. A choice3 answer must be a probability distribution over
   present / absent / not_discussed. A quantity answer must be `{"span": str | null}`, and
   a number from the model is rejected (rule 3). Invalid output is rejected, never
   repaired. The end-to-end LLM baseline (RQ2 comparator) is outside this path by design.

6. **`safety_class` was added to the findings registry.** It is not in spec §A. It lets
   invariant 2 be driven by clinician tags in config instead of a finding list hard-coded
   by the engineer. A test runs invariant 2 over every tagged finding in the real
   registry. It is skipped until clinicians tag some.

7. **Unfilled marker.** `TODO` (anywhere in a string) or null means the value is not filled
   in. This is allowed only while an item is PENDING. An APPROVED item containing it fails
   to load, and experiments load with `require_approved=True`.

## M2: adapters, logging, caching

8. **One question format for both readers.** Laya's README says its HTTP payload is identical to
   Jev's. Questions are built once from `configs/prompts.yaml`, whose hash is logged with each run.
9. **Pinning.**
   - `laya.load` has no revision parameter, so the checkpoint commit is downloaded with
     `snapshot_download(revision=...)` and loaded from that local path.
   - Jev is pinned to `jev-1.13.0` rather than an alias, and a response from any other version
     is rejected.
   - LLMs use fixed ids: `claude-opus-5` for the baseline and `gpt-5.5-2026-04-23` for the
     environment. No refusal fallback is enabled.
10. **Quantities: code proposes, the model chooses.** Neither Laya nor Jev can generate text,
    so neither can return a span.
    - Code finds number phrases (`numbers.candidates`), and the model picks one through a
      Choice question with a "none" option. This is the pattern in Jev's docs.
    - Code parses the chosen phrase into the finding's unit (rule 3).
    - Compound ages ("2 years 3 months") are summed.
    - A bare number is ambiguous for age, so it counts as unknown.
11. **Cache = reproducibility.** Neither LLM API takes a seed, so every call is cached by the
    sha256 of its full request, and reruns replay it.
    - `offline: true` refuses to call any model.
    - Failed calls are logged but never cached.
    - Laya's one-off load time is logged separately and excluded from latency.

## M3: state manager and engine

12. **Update rules U1–U5 and escalation rule E1.** Documented in `state.py`, one test each:
    - Latest explicit statement wins.
    - Silence never erases a recorded state.
    - A GO_NOW-class finding can be committed as present at a lower threshold.
    - A retracted danger sign escalates.
13. **Uncertainty propagation.** For each finding, q = P(present) + P(not_discussed) ×
    base_rate. Findings are sampled independently (a stated and tested assumption). Common
    random numbers keep decisions deterministic.
14. **Labels by expected loss.** ISOLATE and URGENCY minimize expected loss under the clinician
    loss matrix, with ties going to the safer option. This replaces the separate threshold
    parameters from M1, so the loss matrix drives both the decisions and VOI.

## M4: VOI and stopping

15. **VOI uses the same machinery.** Its predictive probabilities and loss match the engine's,
    and the invariants are included. For unknown quantities, each interval between rule
    thresholds is treated as equally likely.
16. **Danger signs are always asked.** The stopping rule never ends a call while a GO_NOW-class
    finding is still open; a low base rate could otherwise skip danger signs. **Needs PI
    approval.**
17. **Fixed and random order use the same stopping rule as VOI**, so ordering is the only
    difference. `dev_interactive_complete.yaml` adds the fixed checklist asked to completion.

## M5: data

18. **Card and dialogue schemas** allow no extra fields.
    - A dialogue made from a card records the card's hash; a card changed afterwards is flagged
      by `validate-cards`.
    - Splits are by card, stratified by diagnosis category.
    - The lock hashes the split file and all test cards and dialogues. Gold labels are hashed
      in the final manifest, because labeling may finish after the lock.
19. **Realism is driven by difficulty tags.**
    - Every dialogue is vague and colloquial.
    - Late disclosure, missing information, contradictions and dialect appear only when the
      card is tagged, so subgroup analysis by tag stays meaningful.
20. **The generator and caregiver never see** the diagnosis, the true ISOLATE or the true
    URGENCY.
21. **Labels are per utterance and local** ("what this utterance says"). Cumulative gold is
    derived with the same latest-statement rule as the state manager, so gold and system share
    one definition.

## M6–M7: harness, evaluation

22. **Failed turns are recorded and counted.** A failed final call means "not flagged".
    Pending configuration, offline cache misses and privacy-gate violations stop the run
    instead.
23. **Comparisons at matched escalation rates.** Each system's least-confident calls are
    escalated at the same rates. The primary inference is the cluster-bootstrap CI of the
    paired difference; McNemar is reported but ignores clustering. Holm adjusts across
    systems × rates.
24. **Adaptive ECE** takes its bin edges from confidence quantiles, so tied confidences always
    share a bin. A first version split ties by row order; a test caught it.
25. **The checklist comparator** is interpreted as keyword matching on clinician synonyms,
    feeding the same rules. **Needs PI confirmation.**

## Jev through OpenRouter (after M8)

27. **Jev has two routes.**
    - Direct: `jev-1.13.0`.
    - OpenRouter: model `typesafe/jev-1.13`, served build `typesafe/jev-1.13-20260917`, with
      `provider: {only: [typesafe], allow_fallbacks: false}`.
    - The experiments use OpenRouter, the route with a working key.
    - The route is part of the cached version string, so the two routes never share cache entries.
    - Cost is taken from OpenRouter's `usage.cost`.

## Live test page (after M8; spec had "no UI beyond a simple demo", changed by the PI)

28. **Stateless scoring.** The browser sends the whole call on each request, and the server
    re-reads only the newest window; earlier calls are cache hits. Decisions (when the rules
    exist) replay the call through the same `Pipeline` as the experiments, so the page and the
    study cannot disagree.
29. **Decisions stay locked while the rules are TODO.** No placeholder rules were written. The
    page shows readings and numbers only, with the exact reason, and unlocks by itself once
    `configs/` changes.
30. **Safeguards.**
    - Loopback bind, host allow-list, same-origin POSTs, JSON-only bodies with a size cap,
      strict schemas, a rate limit, and a CSP allowing only this origin.
    - A "no real patient information" attestation on every request (rule 8).
    - Speech text is cached like any model call.
31. **Script expectations are engineer-written** and state only what each line says; they are
    not gold labels.

## M8

26. **Final-run gates** (enforced in code):
    - every config item APPROVED;
    - the test lock verifies;
    - `docs/preregistration.md` says `Status: REGISTERED`, and its hash is recorded;
    - exactly the test split is used;
    - a final run is never overwritten.

## Bangla language layer, smart readers, benchmark (after M8)

32. **A linguistic layer in code, not clinical content.** `configs/bangla.yaml` holds cue words,
    negation and hedge words, yes/no answers and spelling folds. They say what words mean, not
    what to do. They still carry source/status and stay PENDING until a native speaker and the
    PI review them; the final run refuses the smart readers while any item is PENDING.
33. **Negation is clause-scoped and verb-final.** A negator counts within 3 words after a cue,
    before the next cue and before `কোনো` (which starts a new negated noun phrase). Negated
    verbs (`ওঠেনি`, `হয়নি`) count, with an exception list (`পানি`, `খিঁচুনি`). Collective denial
    (`কাশি সর্দি কিছুই নাই`) denies the bare cues just before it. English negators count before
    the cue. Hedge phrases are matched first, and their own `না` is not a negation.
34. **Latest statement wins** in the lexical reading, matching state-manager rule U2.
35. **Gating.** A finding with no lexical evidence and not asked about by the health worker is
    not discussed without a model call. This removes the "one denial makes unasked findings
    absent" failure seen with plain Jev. Asked findings always reach the model.
36. **Option rotation** (Laya README "Option order") is used for 3-option questions: 3 rotations
    in one request, probabilities averaged per option. Opaque keys A/B/C (README: avoid
    boolean-like keys). Rotation triples question rows; it can be turned off per run.
37. **Geometric pooling** of model and lexical distributions, weight per backend in
    `bangla.yaml` (`laya` 0.35, `jev` 0.65: engineer defaults to be refit with `bench --fit` on
    training data only). A finding asked but without lexical evidence uses the model alone.
38. **Probe sets are versioned and never edited.** v1 became a dev set after its first run;
    v2 is held out. See `docs/thesis_guide.md` for the honesty notes.
39. **Browser STT changes** (live page only, not the study pipeline): 3 alternatives, the one
    matching the current script line is chosen; a danda is added at each pause so the Bangla
    layer gets clause boundaries; turns are NFC-normalized on the server.
40. **TTS** uses the browser's installed voices only; the microphone is paused while it speaks
    (unless in voice round-trip mode, which deliberately records it).

## Fine-tuning Laya (after the language layer)

41. **Labels by construction.** Training data are generated (`synth.py`) from a grammar that
    decides the truth first and then writes words for it; no label comes from the lexicon or a
    model, so the lexical reader can be evaluated on the same data without circularity.
42. **Held-out phrasings.** About 30% of every phrase list (findings, questions, answers,
    openers, connectors, distractors) is reserved for the test split by a text hash. Exact
    caregiver-line overlap between test and train is about 3% (recorded in the manifest).
43. **Train in the formats used at inference.** Items are built through the same code the
    readers use (`Questions` for the plain reader, `SmartExtractor.plan` / `_choice_question`
    for the smart reader), with option order randomized so no position can be learned.
    Window gold follows `evaluate.reading_rows`: the latest statement inside the window.
44. **Loss and selection follow Laya's own recipe** (cross-entropy plus the RLCD
    policy-gradient term with `laya.common.proper_reward`), keep the best dev-NLL epoch, then fit
    one choice temperature on dev and drop `temperature_by_options` (Laya README: inherited
    buckets would mask the new fit).
45. **Checkpoints are pinned by weights sha256** in `training_manifest.json`; the adapter
    verifies it before loading. The cache key includes it, so a retrained model never replays
    an older model's cached answers.
46. **The cloud session could not download any pretrained weights** (Hugging Face, Google
    Cloud Storage and fbaipublicfiles were blocked by the environment's network policy). The
    pipeline was therefore validated with `--base tiny`: Laya's DecisionModel on a small BERT
    encoder trained from scratch. Findings while tuning it: learning rate >= 1e-3 collapsed to
    uniform predictions (dev NLL = ln 3); 3e-4 learns after a few epochs. This model is a
    pipeline check and a lower bound, never "fine-tuned Laya"; the real fine-tune runs with
    `--base convaiinnovations/laya --subfolder multilingual` where the weights can be downloaded
    (`docs/finetune_laya.md`).

## Speech, ASR repairs, speed and next question (2026-10-04, PI request)

47. **Placeholder clinical content, by explicit PI request.** `configs/rules.yaml` (rules, loss
    matrix, base rates, thresholds, question order, a danger-sign question group) and seven
    `safety_class` values in `configs/findings.yaml` were filled with engineer placeholders so the
    live page's decisions can be tested. Every item says `placeholder: not from a guideline` and
    stays `PENDING_CLINICIAN_REVIEW`; final runs still refuse them. Both files are editable from
    the page (Settings), which validates before writing.
48. **Server speech-to-text** (`speech.py`, `/api/stt`): Groq Whisper large-v3 / large-v3-turbo
    and Gemini 3.5 Transcribe, parameters from their docs (cited in the module). The page cuts
    utterances with an energy VAD (`core.js Vad`) at 16 kHz and the browser's own recognizer is
    off in that mode. The chosen engine's text is the turn; a comparison engine's text is only an
    alternative, never picked by similarity to the script (that would bias the per-line WER).
49. **ASR round trip as the speech benchmark** (`roundtrip.py`): Gemini TTS speaks each caregiver
    line; clips go to each STT engine (clean, and a simulated 8 kHz phone channel), with and
    without vocabulary hints. Batched TTS (free tier: 10 requests/day/model) is cut at pauses
    only when every piece's duration fits its line (otherwise a short line shifts all later
    clips); otherwise the block transcript is mapped back to lines by word alignment. Gemini
    Transcribe gets whole blocks (25 requests/day). Caveat: one TTS vendor, studio voices.
50. **ASR repairs are an explicit, versioned table** (`bangla.yaml asr_variants`), not a broad
    sound-alike fold: a fold would merge ঘা (sore) with গা (body), জোর (force) with জ্বর.
    Entries come from the word alignment of the DEVELOPMENT round trip (scripts set) plus the
    PI's report (ছয় মাস -> ছয় মার্চ); each has context guards and a count. Ambiguous rewrites
    (জোর, মার্চ, নে/নিই) match exact words only and their evidence gets kind `asr_variant` with
    its own confidence. Plain `laya`/`jev` get no repairs (baselines stay pure); `repair=0` is an
    ablation option in `bench`.
51. **English said in Bangla script** (ফিভার, কফ, রানি নোজ, পেইন) is a cue synonym, not a
    repair: it is how code-mixed speech is written.
52. **Lexical confidences refit on development data** (synth-dev and the scripts round trip):
    per-kind accuracy, rounded down. The old values were engineer guesses; `linked_answer` was
    0.82 and is 0.95 on data, which matters because each residual feeds the decision engine.
53. **Laya speed.** All logical cores for torch (1.3-1.9x on the dev laptop); a `laya-smart-fast`
    live reader without option rotation (probe v2: same accuracy, 2.5x faster). `focus=finding`
    (smart-v2: one focused state per finding, cache-friendly in a live call) is a bench option
    only until held-out data supports it.
54. **Next question.** Live-only question groups (`question_groups`) because myopic VOI gives
    zero value to each of several danger signs that only matter together; ties follow the
    clinician `question_order`; VOI simulates answers at the reader's confidence
    (`voi_answer_confidence`) instead of assuming perfect reading. Experiments are unchanged
    unless they opt in.
55. **Known modelling issue, for the PI** (not changed): the engine samples findings
    independently, so the residual doubt of one clause ("কোনোটাই নেই" for seven danger signs) is
    counted seven times. With the placeholder 10:1 loss this keeps URGENCY at GO_NOW even after a
    clear denial (P(GO_NOW) 0.23 -> 0.19); at 3:1 it is FACILITY_24H before and after. A
    correlated-evidence model (one error draw per clause) is the principled fix.
56. **Explicit control on the page**: Send to reader, auto-send toggle, cancel, a live request
    timer and a server timing breakdown (reader vs decisions), because a slow local model looked
    like a hang. The page opens at 127.0.0.1 (Windows tried IPv6 first for "localhost": 0.2-2 s
    per new connection).
57. **Placeholder loss 10:1 -> 3:1** (PI choice, 2026-10-04, for testing; still a placeholder,
    PENDING_CLINICIAN_REVIEW). Under 10:1 GO_NOW wins whenever P(GO_NOW) > 1/11, and P(GO_NOW)
    never fell below about 0.20 (decision 55), so URGENCY never changed during a call. Every
    under-triage cost was divided by the same factor (isolate miss 10 -> 3; GO_NOW decided as
    FACILITY_24H 10 -> 3, as HOME 20 -> 6; FACILITY_24H decided as HOME 10 -> 3); over-triage costs
    are unchanged. Checked on the live server: `danger-screen` GO_NOW -> FACILITY_24H after the
    denial; `danger-signs` GO_NOW at 0.94-1.00. The live decision card now shows per-turn change,
    the expected loss of every option and a turn-by-turn table.
58. **Reader comparison** (`docs/MODEL_COMPARISON.md`): all six readers on the same three sets and
    uncached through the live server. `jev` is most accurate on every set, but the top four are not
    separated on the held-out set (exact McNemar, p >= 0.13 on 50 stated findings). The earlier
    "1.7 s per turn" for `laya-smart-fast` was measured on short calls; whole calls give 5.3 s median.
59. **`finetune --seed` (P1.20, needed for P5.1's three seeds).** The seed varies only training
    randomness (batch order, dropout, RLCD noise); training and dev items are still built with the
    fixed data seed 20261001, so seed-to-seed spread measures training variance, not data variance.
    The manifest records `seed` and `data_seed`. Default unchanged. P5.1 runs on a free Kaggle T4
    with `experiments/kaggle_p51_finetune.py` (soft cross-entropy, `--rl-weight 0`, as plan §2A).
60. **`finetune --amp`** (opt-in; default fp32 unchanged). Autocast bf16 on Ampere or newer GPUs,
    fp16 with a gradient scaler on a T4; loss and RLCD term stay fp32. Reason: Laya's own notebook
    (fp16, 2x T4) needs 4-5 h for about 30k questions, so our 32k-item fp32 run on one T4 risked
    Kaggle's 12 h limit. NVIDIA's BERT tables show mixed precision about 1.7-1.8x faster at matched
    accuracy; bf16 needs no loss scaling. The capability check avoids `is_bf16_supported()`, which can
    report emulated bf16 on a T4. The P5.1 runner trains one seed per visible GPU.
61. **Kaggle from the command line** (`experiments/kaggle_push.sh`): the committed repo goes up as a
    private Kaggle dataset and a private script kernel runs P5.1 on 2x T4. A dataset instead of a
    GitHub token because a CLI push detaches Kaggle Secrets (Kaggle CLI docs, kernels.md and
    kernels_metadata.md, read 2026-12-09).

## API routing for model calls (PI rule, 14 Dec 2026)

- **Every LLM call goes through the PI's Azure credit** (Azure for Students, $100). That covers generation,
  judging, labelling, reader baselines and latency timing. The spend cap already in code still applies
  (`runs/gen/cost.json`, $70, set by the PI on 13 Dec 2026); only the PI raises it.
- **OpenRouter is used for Jev only** (`typesafe/jev-1.13`, pinned build). No other model goes through OpenRouter.
- A model needed on Azure but not deployed there is a request to the PI: the PI deploys it in the portal, and
  nothing falls back to OpenRouter.
- Self-hosted models (Laya, open models on Kaggle) are not API calls and are not affected.
- Deployments on the Azure AI Services resource as of 14 Dec 2026: `llama33` (Llama 3.3 70B) and `gptoss120`
  (gpt-oss-120b). The Azure OpenAI resource (`aoai-nw-4970`) no longer resolves, so GPT models need a new deployment.
- Before this rule, the Lindvall latency timing had sent 200 GPT-4.1 mini calls and 147 Llama 3.3 70B calls through
  OpenRouter (cost in `runs/lindvall/cost.json`). Those are kept as `runs/lindvall/timing-openrouter-*.jsonl`
  for reference and not used in the paper.
- **Generator moved to member C's Azure resource (T17, 15-16 Dec 2026).** Same model, gpt-4.1-mini 2025-04-14,
  deployment `mini`, Azure AI Services, Japan East, Global Standard. The label judge is gpt-oss-120b (model version 1,
  deployment `gptoss120`) on the same resource. C's spend has its own `runs/gen/cost.json` with a $50 cap.
  Check with 5 round-3 specifications (seed 1600, `runs/gen/c1-t17-smoke/`): 2 passed the code checks, 3 were
  rejected; the judge kept 1 of the 2. This shows the pipeline runs; 5 calls say nothing about the acceptance rate.
- **Prices used in the ledger** (USD per 1M tokens in / out; Azure retail prices API, "global" meters, read 16 Dec 2026):
  gpt-4.1-mini 0.40 / 1.60, gpt-oss-120b 0.15 / 0.60, Phi-4 0.125 / 0.50. Llama 3.3 70B is listed at 0.71 (0.888 in some
  regions); the code keeps 0.94, so the ledger overstates Llama a little.
- **Phi-4 in place of the four T4c models (issue #16, option A, agreed with the PI, 16 Dec 2026).** GPT-6 Luna, GPT-6.1 Sol,
  DeepSeek V4.1 Flash and GPT-4.1 have no quota on C's Azure for Students subscription; Microsoft refused the DeepSeek quota
  request, and Llama 4 Scout is not sold to this billing country. Claude and Gemini would break the Azure-only rule above.
  So T4c runs Phi-4 (deployment `phi4`, model version 7) beside the earlier gpt-oss-120b. Phi-4-reasoning was deployed and
  dropped: 4 of 4 test requests ran to 4,000 tokens without an answer. Consequence: T4c does not show how Jev compares with
  the newest commercial models, and the paper must say so.

## Models from here on (PI decision, 15 Dec 2026)

- **New Laya.** Upgrade from laya 0.3.11 to 0.5/0.6 for its features: 8,192-token multilingual context,
  `predict_long` windows, `abstain` / `unbound` / `route`. Plan: T21 fix 3 in docs/PLAN_V2.md.
- **Plain mmBERT, built to do Laya's job, as the main model.** Laya cannot answer a finding it was not trained on
  (T20: 0.236 vs 0.866), so its question format gives no advantage over plain mmBERT, which is the same encoder.
  Plan: T22.
- **Not tested:** other typed-decision models (Clef, Clef-flash, Kev, THX-01). Hosted APIs are out for privacy.

## Final model: mmBERT-small (PI decision, 16 Dec 2026, made after seeing the T22 results)

- **Decision.** The final model is plain `jhu-clsp/mmBERT-small` with a 23 x 3 head (T22 recipe, 1,024 tokens), plus a
  head that picks the answer phrase for the 4 number findings (issue #11). Laya r3n becomes a baseline.
- **Against the rule fixed before the run** (issue #8: switch only if dev-B beats Laya r3n with the paired CI above 0).
  mmBERT-small did not meet it: +0.013 [-0.021, +0.047] (vote), +0.013 [-0.020, +0.044] (Opus). Reported as a
  post-result decision in the paper.
- **Reasons.** Accuracy is level and mmBERT-small is ahead on every dev set (never significantly); it reads a call in
  21-22 ms against ~400 ms for Laya on a T4; it is ~140M parameters, so a phone / low-end CPU build is realistic
  (issue #12). Laya gave no usable edge: T20 (no transfer to untrained findings), T21 (longer input and
  `predict_long` do not help; abstain/route need a different model, Vega).
- **Conditions.** Number answers at least as good as Laya r3n's on generated dev and probe sets (else a hybrid: Laya
  answers the 4 number questions); calibration reported on dev (issue #11).
- **Way of working (same day).** Teammates take the recommended option themselves, log it here, and merge their own
  pull requests when tests pass; they stop only for person-only tasks, budget overruns, the final test read and
  privacy rules (`docs/TEAM_PLAN.md`).
- **T15 conflicts (PR #24).** Where an official guideline is more urgent than our rule, the guideline's level is used.
  Status name for guideline-derived rules: `PI_APPROVED` (not clinician-reviewed).

### Number answers: rules fixed before the first run (member B, 16 Dec 2026, issue #11)

- **Pass rule.** #11 allows one wrong answer fewer than Laya r3n per set, summed over seeds. Laya has 2 seeds and
  mmBERT-small 3, so answers are compared per 2 seeds: mmBERT's mean per seed x 2 must reach Laya's sum minus 1. Laya r3n (reader
  `laya-ft`, `runs/kaggle-laya-r3n/runs/bench/r3n-s*--gen-dev|probe/quantities.json`): gen-dev 22 + 21 = 43 of 46, probe
  5 + 4 = 9 of 12. So mmBERT needs a mean of at least **21.0 of 23** on gen-dev and **4.0 of 6** on probe. Both must hold.
- **Options.** A finding's options are the caregiver's number phrases whose value fits its unit, plus "none".
- **What teaches "none".** Only the template calls, whose labels list every stated number. LLM-written calls often say an age or
  duration that is not in their labels, so an unlabelled finding there is left out, not trained as "none". A labelled number that
  the parser cannot find is left out too.
- **Joint loss.** 23 x 3 loss (unchanged) + 0.3 x number loss. The epoch is still chosen by the 23 x 3 dev loss.
- **One run for steps 1 and 5.** C8 (#27) has no judged arm yet, so the step 1 run is also the final recipe without new data
  (job `experiments/kaggle_jobs/t11_mmbs_num.json`). If C8 passes an arm, step 5 is run again with it.

### Result and choice (member B, 16 Dec 2026)

- **First checkpoint, replaced the same day (see the end of this list):** Kaggle kernel `bojackhorsemanonna/t11-mmbs-num`, runs `mmbsnum-s0`, `-s1`, `-s2`. Tables report the three averaged.
  Where one file is needed (live page, phone): **`mmbsnum-s2`**, the best of the three on the generated dev calls (macro-F1 0.959; s0
  0.957, s1 0.949; 23 of 23 numbers). Real dev calls were not used to pick it.
- **The number rule passes** (22.7 of 23 and 5.0 of 6 per seed), so the model answers the numbers itself and the hybrid with Laya is not
  needed.
- **Accepted risk:** the 23 findings may score slightly lower with the number head (dev-B -0.024 [-0.062, +0.006] vote, -0.038
  [-0.080, -0.004] Opus; single runs 0.798 against 0.799 vote, 0.780 against 0.796 Opus). Kept because the rule fixed before the run
  judges the numbers only, and the rules need the age. The alternative is two models: T22's for the findings, this one for the numbers.
- **Not the last word:** if #27 passes a data arm, the recipe is trained again with it and these names change.
- **Run with C's data, rule fixed before it starts (16 Dec 2026):** job `experiments/kaggle_jobs/t11_mmbs_final.json`, the same recipe plus
  `data/train_en/en_bn.jsonl`, runs `mmbsfin-s0/1/2`. It replaces `mmbsnum` only if all three hold, seeds averaged, vote key: the
  number rule above passes; dev-B macro-F1 is at least `mmbsnum`'s 0.799; dev-A is at most 0.01 under its 0.678. Otherwise
  `mmbsnum` stays. The one file for the page and the phone is again the seed with the best gen-dev macro-F1.
- **Result: all three hold, so the final model is Kaggle kernel `bojackhorsemanonna/t11-mmbs-final`, runs `mmbsfin-s0/1/2`.** Numbers 22.7 of
  23 and 5.0 of 6 per seed; dev-B 0.824 against 0.799; dev-A 0.683 against 0.678. Where one file is needed: **`mmbsfin-s1`** (gen-dev
  macro-F1 0.956; s0 0.949, s2 0.930). The gain is not proven (`docs/benchmarks.md` T11). This is the recipe #12, #13 and #14 use.

## Triage rules: the PI's picks (T15, PR #24, 16 Dec 2026)

Rule used for all 8: where official guidelines disagree, take the more urgent level (over-triage is the safer error, and there is
no clinician). Every quote is in `docs/guideline_sources.md` 3.2. Rules are `PI_APPROVED`, never `APPROVED`.

| Rule | Sign | Before | Now |
|---|---|---|---|
| URG-PH-5 | Chest indrawing | GO_NOW | GO_NOW |
| URG-PH-8 | Fast breathing | FACILITY_24H | GO_NOW |
| URG-PH-9 | Persistent vomiting | FACILITY_24H | GO_NOW |
| URG-PH-10 | Abdominal pain (sources: only severe pain; we do not record severity) | FACILITY_24H | GO_NOW |
| URG-PH-11 | Dehydration signs | FACILITY_24H | GO_NOW |
| URG-PH-12 | Reduced urine | FACILITY_24H | GO_NOW |
| URG-PH-13 | Fever with rash | FACILITY_24H | GO_NOW |
| URG-PH-14, -15 | Fever under 6 months | FACILITY_24H | under 3 months GO_NOW; 3 to 6 months FACILITY_24H, NICE's level for that age |

- **Breathing difficulty (member B, same day): new rule URG-PH-16, GO_NOW.** Member C found that no rule used it and that all 4 dev
  emergencies the rules missed have it (#22). DGHS measles 2026 p24 and dengue 2025 p48 both say return immediately. It was
  not among the PI's picks; the PI accepted it the same day (next section), so it is `PI_APPROVED`.
- **Not changed:** `base_rates` and `loss_matrix` (why the rules never answer "home care", #22). They are in no guideline.
- **Expected side effect:** more calls marked GO_NOW. Member C's rerun (#22) measures it.

## What nobody mentioned does not raise the urgency (PI, 16 Dec 2026)

Three answers to the questions left open by #22:

1. **Symptoms nobody mentioned do not count towards URGENCY.** The page shows them as "Not asked yet". Before this, each kept a
   2% to 10% chance of being present, and on the sourced rules those chances alone made every dev call an emergency.
2. **No other rule for now. We might need one later.** Only URG-PH-15 (fever, 3 to 6 months) still gives "see a doctor in 24 h",
   so most calls that Opus marks "see a doctor" get "home care": under-triage is 0.787 on dev-B and 0.838 on dev-A with Opus's
   own findings (`runs/t6/decided.md`, `docs/benchmarks.md` T6). A further rule at the middle level would need an official
   source, as all the others have. **Until then, "home care" from the rules is not safe to act on.**
3. **URG-PH-16 (breathing difficulty, GO_NOW) stays**, now `PI_APPROVED`.

How it was built (member C's choices):

- **An unknown age is treated the same way:** a rule on age does not fire until the age is known (before: with probability 0.5).
  Otherwise every fever call without an age would be GO_NOW. The cost: a young baby with fever whose age was not said gets "home
  care" until the age is asked. With only fever known, the age is the next question the system asks.
- **`base_rates` still count for ISOLATE and for choosing the next question.** The PI's answer was about urgency, and at 0 no
  question would look worth asking.

## Live page: danger signs are asked first (member B, 16 Dec 2026)

After the change above, the page's first question after a bare greeting was stomach pain: its placeholder base rate (10%) is higher
than that of a danger sign (2%). The page now asks the open members of `question_groups` (the seven danger signs) first, one at a
time, until the urgency is GO_NOW; after that the question with the highest value is asked, as before. Only the order of the
questions on the live page changes, not a rule, a level or any experiment. Cost: up to seven questions before the others in a
calm call. The PI agreed the same day (answer relayed by member B).

## Live page trial: one researcher, not two or three (member B, 16 Dec 2026)

Issue #13 asks for 2-3 researchers. Only one was available to member B. That person's five points are in
`docs/workbench_trial.md`; nobody new has tried the page since it was changed. Issue #34 (a researcher with member C) was dropped by member B on 17 Dec.

## T24 reference transcripts: Azure Speech, not an LLM (member C, 16 Dec 2026)

- **Decision.** The reference for the recogniser's error rate on the 240 dev calls is Azure Speech fast transcription
  (`bn-BD` / `bn-IN`), on member C's own paid Azure resource. Issue #17 asked for an LLM transcript.
- **Reason.** Azure's LLM speech is not offered in the regions open to the student subscription, and gate G1b allows no
  other service. Fast transcription supports Bangla there, at $0.36 per audio hour ($1.23 in total).
- **Consequence.** The reference is a machine transcript from a speech recogniser. The rates are reported as disagreement
  with it, never as true error rates.
- **Word splitting.** Error rates from now on count whole Bangla words (`words` in `experiments/asr_reference.py`). T2's
  `\w+` cut words at vowel signs, so its 0.557 is too low; recompute it only at the final test read (issue #14).

## T11 training data, round 4: accepted at the size the filter left (member C, 16 Dec 2026)

Issue #20. Counts and file hashes: `data/train_bn/manifest_v4.json`; run folders `runs/gen/pool-v4-{denial,hardneg,long}`.

| Set | Attempts | Passed the code checks | Both judges agree | In the file |
|---|---|---|---|---|
| Denial twins | 1,000 | 827 | 417 | 417 |
| Hard negatives | 1,400 | 755 | 122 | 122 |
| Long calls (1,000 to 3,000 tokens) | 600 | 136 | 38 | 32 |

- **The filter was not loosened** (both judges must state all 23 findings as specified), so labels are as strict as in rounds 1-3.
- **No second round was generated.** The attempts are those fixed before generation. 32 long calls are few: an arm that adds only
  them can hardly show an effect. More can be made with `gen-pool --round long` and a new seed (about 5 kept per 100 attempts).
- **Hard negatives lean towards what the judges find easy:** of the four kinds, "an old illness, now cured" has 4 calls left.
- **For training:** a call longer than 1,024 tokens loses its start, so labels stated only there must be dropped (`statements`
  gives the turn).

## T5 English training data: what was kept (member C, 16 Dec 2026)

Issue #21. Files: `data/train_en/en_asis.jsonl` and `en_bn.jsonl` (the same 196 dialogues in English and in machine-translated
Bangla); counts and hashes in `data/train_en/manifest.json`; run folder `runs/t5`; script `experiments/english_data.py`.

| Step | Dialogues left |
|---|---|
| MTS-Dialog (commit 3ff0801) and ACI-Bench (commit b909b2b), without repeats | 1,842 |
| Read by both gpt-oss-120b and Llama 3.3 70B (all with a finding, plus a sample without) | 542 |
| Both state all 23 findings identically | 321 |
| Dialogues without any finding capped at a fifth | 278 |
| Translated into Bangla (gpt-oss-120b) | 274 |
| At most 1,024 mmBERT tokens in both languages | 196, of which 146 have a finding |

- **Licences.** Both datasets are CC BY 4.0, read on 16 Dec 2026 in their READMEs (github.com/abachaa/MTS-Dialog and
  github.com/wyim/aci-bench). The paper must cite both.
- **Fareez et al. is left out.** The Lindvall benchmark uses 264 of its 272 interviews.
- **Long dialogues are dropped, not cut.** Training keeps the last 1,024 tokens, and these labels do not say which turn they come
  from. This removes every ACI-Bench visit that was left, so both arms are MTS-Dialog only.
- **Translation quality.** Nobody has checked the translations; member C's Claude read a few dialogues. The symptoms came through,
  but the Bangla is stiffer than real calls, and some lines are wrong (a child is asked questions meant for the parent, "stung"
  becomes an odd word).
- **The set is small** (196 dialogues, against 1,626 generated calls), so a small or no effect is the likely result.

## T5 winner: the translated arm (member C, 16 Dec 2026)

By the rules fixed in #27, `data/train_en/en_bn.jsonl` passes every gate on dev-B and goes into the combined run; `en_asis.jsonl`
fails on invented presents (16, limit 15.4) and is dropped. Numbers and how far to trust them: `docs/benchmarks.md` T5.

## C8: data for the final model (member C, 16 Dec 2026)

**Arms for the final model: `data/train_en/en_bn.jsonl` only.**

- It is the one file of six that passes the gates fixed in #27 (`docs/benchmarks.md` C8): dev-B 0.836 against 0.807,
  +0.029 [-0.002, +0.065].
- **Not used:** `pool_asrtts`, `pool_v4_denial`, `pool_v4_hardneg`, `pool_v4_long` and `en_asis`. The files stay in the repo.
- **No combined run:** with one passing arm it would be the same run again.
- **What B4 has to check:** the arms were trained without the number head, which #11 added on the same day. The final recipe is
  therefore the T22 data plus `en_bn` with the number head, and that combination has not been trained yet. The gain is within
  what retraining alone can give, so it may not repeat.

## T12: the file for phones and slow CPUs (issue #12, member B, 16 Dec 2026)

**Ship the 172 MB file** (fp32 encoder, trimmed int8 token table, from `mmbsfin-s1`), not the 133 MB int8 file.

- On the laptop the rule of #12 picks the 133 MB file. On Kaggle's CPU, which has no VNNI instructions, the same file drops 0.027 on
  dev-B and keeps 98.6% of states, so it fails there. The 172 MB file passes on both, with identical scores.
- **Chosen after seeing the result:** "lossless" now means on every CPU measured. The rule did not say on which CPU. This is the stricter
  reading, and older CPUs are what the file is for. Cost: 39 MB. Tables: `docs/benchmarks.md` T12.

## T24 recogniser: Indic-Transcribe, without speaker labels (member C, 16 Dec 2026)

Issue #18, by the rule written before any run: the highest dev-B macro-F1 of mmBERT-small on the recogniser's text (vote key).
Numbers: `docs/benchmarks.md` T24 recognisers.

- **Winner:** `bodhan-ai/indic-transcribe-core`, 0.792 against 0.767 for the current recogniser (+0.025 [-0.012, +0.068]).
- **Speaker labels are not kept:** +0.012 [+0.000, +0.028]; the lower limit is 0, not above it.
- **The current recogniser stays in the app and on phones** (65 MB against 4.9 GB) until somebody decides otherwise. The winner is for
  the final test read.
- **Open for the final test read (#14):** the winner's text of the test calls does not exist yet. Gate G1b covers dev audio only,
  so the PI has to say where the test audio may be transcribed. It should be the calls' own clips: the saved text used in T2 covers
  more than the call.
- **Reader used:** the C8 control, not the final model. The choice was not repeated with the final model.

## Web app: "Not sure yet" instead of "Go now" on doubt alone (project owner, 27 Dec 2026)

Jev read all 1,006 real calls after every caregiver line. In 106 of them the page showed "Go now" with no danger sign recorded: small
probabilities on several signs added up. Many were false ("জি?"), some were real warnings ("মুখে কোনো খাবার নিচ্ছে না").

- **The page now shows "Not sure yet" and the sign most in doubt, and asks about that sign next.** Once it was asked about and is still in
  doubt, "Go now" shows. A recorded danger sign or a met rule still shows "Go now" at once.
- **Cost:** a real emergency that Jev only half heard turns red one answer later.
- Only the page changes. The engine, the rules, the loss matrix and every experiment are as before; `urgency` in the API stays `GO_NOW`.
- **Same day, also page only:** no level before a symptom is mentioned; a recorded sign is dropped when a later reading of the whole call is
  at least 95% sure it was never mentioned (an engineer's value, not clinical).

## Web app: real calls online, numbers, echoed questions (project owner, 27 Dec 2026)

- **The cleaned real calls go online**, behind the password: names and places cut out (`cut_identity.py`), 24 kbit/s mono
  (`web_calls.py`), committed to the private repository in `data/calls_web`. Before this they stayed on one machine.
- **A number is offered to the reader only for the question it belongs to** (`LiveExtractor` in live.py), by the words around it or the
  health worker's question before it. "20 দিন" of fever had become an age of 0.7 months, and fever under 3 months is "Go now".
  Checked on the 3,774 saved Jev replies to the real calls: 3,074 of 3,188 numbers picked are still offered; the 114 refused are
  mostly dates, temperatures, medicine strengths, hospital stays and weeks of pregnancy.
- **A number the latest reading of the whole call no longer finds is dropped**, so no rule uses a number the page does not show.
- **The page's own question under the caregiver's name counts as the health worker's**: the other laptop's microphone hears it too.
- Web app only: the experiments' readers are as before, except that both now know the number words 13 to 25 that were missing.
