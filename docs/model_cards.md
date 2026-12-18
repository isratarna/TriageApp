# Model cards

This card covers every model the study uses. Versions are pinned in code, and the version that
actually answered each call is logged in `logs/calls.jsonl` and in each run's traces.

## Laya multilingual (reader under evaluation, local)

| | |
|---|---|
| Package / checkpoint | `laya==0.3.11`; `convaiinnovations/laya`, subfolder `multilingual`, revision `aa8c91ca088ec597df95a0d1c76b3063cb2ae5e8` (pinned by `huggingface_hub.snapshot_download`) |
| Type | Non-autoregressive typed-decision model (mmBERT-base encoder, 322M parameters); returns probabilities, never text |
| License | Apache-2.0 |
| Context | 1024 tokens with head_max_len 256, about 768 for the state. A list state is truncated from the left; truncation is logged per call. |
| Cost / hardware | Local, $0. CPU by default. |

**Known limits, per its README (0.3.11):**
- The base checkpoints are "near chance on typed-decisions zero-shot".
- The multilingual checkpoint "ships with no fitted temperatures".
- Boolean-like labels in `choice` questions can be followed instead of the descriptions.
- `noul` can follow its labels.
- The multilingual checkpoint has a position bias on `score` questions (not used here).

**Smoke observation (one synthetic sentence; not a result):** "আমার বাচ্চার তিন দিন ধরে জ্বর,
আজকে গায়ে লাল লাল দানা উঠেছে, চোখও লাল।" gave:

| Finding | P(present) | Note |
|---|---|---|
| rash | 0.23 | stated in the sentence |
| fever | 0.29 | stated in the sentence |
| red eyes | 0.27 | stated in the sentence |
| cough | 0.34 | never mentioned |

"তিন দিন" was chosen as the phrase for fever days. This is consistent with the README's zero-shot
warning and motivates RQ1.

## TypeSafe Jev (reader under evaluation, hosted)

| | |
|---|---|
| Version | Pinned; never the moving alias `jev-latest`. A response from any other build is rejected. |
| Route used by the experiments | OpenRouter: `POST https://openrouter.ai/api/v1/systemone`, key in `OPENROUTER_API_KEY`, model `typesafe/jev-1.13`, served build `typesafe/jev-1.13-20260917`, with `provider: {only: [typesafe], allow_fallbacks: false}` (openrouter.ai/docs "Submit a System One request", "Jev SDK for TypeScript and Python") |
| Direct route (also supported) | `POST https://api.typesafe.ai/v1/systemone`, key in `TYPESAFE_API_KEY`, model `jev-1.13.0` (docs.typesafe.ai "API reference", "Models") |
| Context | 64k tokens per request per TypeSafe; OpenRouter lists 32k |
| Cost | $0.042 per million input tokens; output free. OpenRouter reports the cost of each call in `usage.cost`, which is what gets logged. |

**Known limits** (docs.typesafe.ai "Models", "Jev 1.13 jaggedness"):
- English is the primary training language; other languages are handled less well.
- It reads literally.
- It does no reliable arithmetic, counting or date comparison. This is why numbers are parsed in code.
- Adversarial content in the state can move answers.
- There are no structural invariants between separate questions.

**Status here:** runs through OpenRouter; the served build was `typesafe/jev-1.13-20260917`.

**Smoke test** (the same sentence as Laya's; not a result):
- rash, red eyes and fever: present 1.0; cough: not_discussed 1.0; fever-days phrase: "তিন দিন".
- One call: 2.5 s, $0.000036.
- Jev often returns hard 0/1 probabilities, which matters for calibration (RQ1) and for Monte Carlo.

**Informal probe** (6 engineer-written sentences × 3 findings; not clinician-labeled; not a
result):

| | Score | Notes |
|---|---|---|
| Jev | 17/18 | Its one miss was confident: the vague "gaye kichu ekta uthse mone hoy" ("something seems to have come up on the body") was read as rash not_discussed at 0.98. Confident misses do not trigger escalation. |
| Laya | 8/18 | All readings close to uniform |

The probe covered Bangla negation, Banglish, code-mixing, self-correction, "not discussed" and
vague wording.

## Claude Opus 5 (LLM end-to-end baseline, RQ2 comparator a)

| | |
|---|---|
| Id | `claude-opus-5`, Anthropic Messages API, `anthropic==1.5.0`, JSON-schema output |
| Settings | Adaptive thinking (default). No temperature and no seed exist on this model, so reruns replay cached outputs. No fallback model is configured, since a fallback would change the pinned model. |
| Cost | $5 / $25 per million input/output tokens |

**Status here:** not run; no Anthropic credentials in this environment. The safety invariants are
deliberately not applied to this baseline.

## GPT-5.5 snapshot (simulation environment, not evaluated)

| | |
|---|---|
| Id | `gpt-5.5-2026-04-23`, a dated snapshot chosen for pinning; OpenAI Responses API, `openai==3.14.0`, strict JSON schema |
| Role | Generates synthetic dialogues and plays the simulated caregiver. It is a different family from every evaluated system (spec DATA 2). |
| Cost | Price not recorded: it is not in the SDK, so add it to `llm.PRICES` |

**Status here:** not run; no OpenAI credentials in this environment. PI to confirm the choice
of model.

## faster-whisper medium (ASR for role-played calls)

| | |
|---|---|
| Version | `faster-whisper==1.2.1`, `Systran/faster-whisper-medium@08e178d48790749d25932bbc082711ddcfdfbc4f` |
| Settings | language `bn`, beam 5, temperature 0 (deterministic) |
| Limits | Bangla ASR accuracy on phone audio has not been measured here. Output is real data, so it goes through the de-identification gate. |

## Smart readers and the Bangla language layer (code, not a model)

| | |
|---|---|
| Names | `lexical` (layer alone), `laya-smart`, `jev-smart` |
| What it is | `src/triage/bangla.py` + `configs/bangla.yaml` (engineer draft, PENDING review) around a typed-decision backend (`src/triage/smart.py`) |
| Output | The same validated present/absent/not-discussed distributions and quantity spans as every reader (invariant 4), plus the evidence (cue, polarity, clause as spoken) |
| Cost / speed | Lexical: ~2–4 ms per read, $0. Smart: one model call per read on a short focused state; 3 rotated rows per asked finding |

**Known limits.**
- Coverage is the lexicon: an unknown paraphrase reads as not discussed (lexical) or falls to the
  model only if the health worker asked about it.
- Written by a non-native speaker; regional varieties are thin.
- A child's own measles diagnosis said aloud ("ওর হাম হয়েছে") matches the measles-contact cue.
- Fusion weights are defaults, not fitted.

**Benchmark (engineer-written probe; not a study result):** held-out `probe_v2`, lexical alone:
accuracy on stated findings 0.867 clean, 0.778 at 15% simulated ASR noise; no false absences.
Details and caveats: `docs/thesis_guide.md`.

## laya-tiny-bn-v1 (pipeline check, trained from scratch in the cloud session)

| | |
|---|---|
| Path | `models/laya-tiny-bn-v1` (MODEL_CARD.md and training_manifest.json inside) |
| Architecture | Laya DecisionModel (1 head layer) on a 3-layer, 192-wide BERT-style encoder, BPE tokenizer trained on the synthetic train split; 2.3M parameters; random initialization |
| Data | `data/synth` train split only (grammar sha256 in the manifest); dev for selection, temperature (1.02) and fusion weight (0.4) |
| Weights sha256 | `fedb54f41b4ff6fa46fb7e93bc0329e0a5d712d586a1e2c0447a85a115145cb0` |
| Use | Pipeline validation and a lower bound. **Not** fine-tuned Laya; do not report it as such. |

Held-out results and their reading: `docs/thesis_guide.md` §2b.
