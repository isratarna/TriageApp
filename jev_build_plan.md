# Build Plan: Real-Time Bangla Fever–Rash Triage System with Jev

| | |
|---|---|
| **Document** | Implementation plan |
| **System** | Real-time triage co-pilot for Bangla health calls (measles–dengue) |
| **Reading model** | TypeSafe Jev (`jev-1.13`), hosted |
| **Code base** | `realtime-triage`, commit `471d253` (branch `b/final-test-2`, folder `wt-t11`) |
| **Date** | 19 December 2026 |

---

## 1. Objective

Build a web application that helps a health worker during a phone call with a child's caregiver. While the call goes on, the system:

1. reads the conversation and records, for 23 symptoms, whether each is **present**, **absent** or **not discussed**, and extracts 4 numbers (age, days of fever, vaccine doses, breaths per minute);
2. applies guideline rules to decide **isolation** (suspected measles: yes/no) and **urgency** (`GO_NOW`, `FACILITY_24H`, `HOME_CARE_CALLBACK`);
3. shows the rule and guideline page behind each decision;
4. suggests the next question, with danger signs first.

**Jev reads; code decides.** Jev only answers typed questions about what the caregiver said. All decisions come from fixed rules and safety checks in the backend.

---

## 2. System architecture

```
┌──────────────────────────┐
│ Browser (frontend)       │  call screen, microphone, results
└────────────┬─────────────┘
             │ HTTPS, same origin, JSON / WAV
┌────────────▼─────────────┐
│ Backend (FastAPI)        │  python -m triage live
│                          │
│  1. Speech to text       │──► offline recogniser (local)  or  Groq / Gemini (online)
│  2. Reader "jev"         │──► Jev API (OpenRouter or TypeSafe)
│  3. Number parsing       │    src/triage/numbers.py
│  4. Rules engine         │    src/triage/engine.py + configs/rules.yaml
│  5. Safety invariants    │    src/triage/safety.py
│  6. Next question        │    src/triage/voi.py
│  7. Cache                │    cache/jev/  (request + response per Jev call)
└──────────────────────────┘
```

| Layer | Technology | Status |
|---|---|---|
| Frontend | HTML, CSS, JavaScript (or a framework built to static files) | To build (spec: `webapp_spec.md`) |
| Backend | Python, FastAPI, Uvicorn | Exists; changes in section 5 |
| Reading model | Jev `jev-1.13` through OpenRouter or TypeSafe | Exists (`src/triage/adapters.py`, class `Jev`) |
| Rules | YAML, 19 rules with guideline quotes | Exists (`configs/rules.yaml`) |
| Speech to text | Offline Conformer-CTC (sherpa-onnx) or Groq Whisper / Gemini | Exists (`src/triage/speech.py`, `localasr.py`) |

---

## 3. Jev integration

### 3.1 Routes

The backend supports two routes to the same model. It uses OpenRouter when `OPENROUTER_API_KEY` is set, otherwise TypeSafe.

| | OpenRouter (default) | TypeSafe direct |
|---|---|---|
| Endpoint | `POST https://openrouter.ai/api/v1/systemone` | `POST https://api.typesafe.ai/v1/systemone` |
| Key | `OPENROUTER_API_KEY` | `TYPESAFE_API_KEY` |
| Model sent | `typesafe/jev-1.13` | `jev-1.13.0` |
| Build accepted | `typesafe/jev-1.13-20260917` | `jev-1.13.0` |
| Extra | `provider: {only: ["typesafe"], allow_fallbacks: false}` | none |

**Version pinning:** a response from any other build is rejected. A model update must be a deliberate change in `adapters.py`, followed by the acceptance checks in section 10.

### 3.2 Request

One request reads the whole conversation so far and answers all findings at once:

```json
{
  "model": "typesafe/jev-1.13",
  "state": ["HW: বলুন, কী সমস্যা?", "CG: আমার বাচ্চার তিন দিন ধরে জ্বর ..."],
  "questions": {
    "fever": {
      "type": "choice",
      "instructions": "In this phone call between a health worker (HW) and a child's caregiver (CG), what has the caregiver said about the child having: Fever?",
      "criteria": {
        "present": "The caregiver says the child has Fever",
        "absent": "The caregiver says the child does not have Fever",
        "not_discussed": "Fever has not been talked about yet"
      }
    },
    "fever_days": {
      "type": "choice",
      "instructions": "Which phrase gives the child's How many days the child has had fever?",
      "criteria": {"A": "“তিন দিন”", "none": "none of these phrases gives it"}
    }
  },
  "provider": {"only": ["typesafe"], "allow_fallbacks": false}
}
```

- Question wording comes from `configs/prompts.yaml` (`extraction`) and the finding names in `configs/findings.yaml`.
- **Numbers:** code first finds every number phrase in the text (`numbers.candidates`). Jev only picks which phrase answers. Code then converts it to the unit. Jev does no arithmetic. If the text has no number phrase, no number question is sent.

### 3.3 Response

```json
{
  "model": "typesafe/jev-1.13-20260917",
  "answers": {
    "fever": {"type": "choice", "probabilities": {"present": 0.98, "absent": 0.01, "not_discussed": 0.01}},
    "fever_days": {"type": "choice", "choice": "A"}
  },
  "usage": {"input_tokens": 2140, "output_tokens": 0, "cost": 0.00009}
}
```

(The values show the shape only; the fields are the ones `adapters.py` reads.)

The backend:
- renormalises the probabilities;
- checks that every answer is a valid distribution over the three states, and rejects anything else (`safety.validate_extraction`);
- maps the chosen phrase back to its text and parses it.

### 3.4 Errors and retries

| Case | Behaviour |
|---|---|
| HTTP 429 or 529 | Retry up to 5 times, waiting `retry-after` or 1, 2, 4, 8, 16 s |
| HTTP 401 or 403 | Reader marked "key rejected" in `/api/status`; requests return 502 |
| Other HTTP error, timeout (120 s) | Request returns 502 with the reason; the frontend keeps the call and shows the error |
| Wrong model build | Rejected, returns 502 |

---

## 4. Processing flow per caregiver turn

1. The health worker records or types a turn. Speech is transcribed by `/api/stt` and the text can be corrected before sending.
2. The frontend sends all turns to `POST /api/score` with `reader: "jev"`.
3. The backend calls Jev once with the full conversation.
4. The decision step replays the call turn by turn. Earlier turns are answered from the disk cache (`cache/jev/`), so in normal use **each new caregiver turn costs about one Jev request**.
5. The rules engine, the safety invariants and the next-question step run locally, in milliseconds.
6. The response returns findings, numbers, isolation, urgency, overrides, next question and a per-turn timeline (fields: `webapp_spec.md`, section 6.4).

---

## 5. Backend work

### 5.1 Configuration (no code change)

| Item | Setting |
|---|---|
| API key | `OPENROUTER_API_KEY=...` in `.env` at the repository root (`wt-t11/.env`). Values in `.env` override the machine's environment. Never commit it |
| Local models | Start with `--no-laya` and without `--bert-checkpoint`, so no local model loads and no GPU or large RAM is needed |
| Rate limit | `--rate 60` (requests per minute, whole server) |
| Speech | `LOCAL_ASR_DIR` for the offline recogniser, or `GROQ_API_KEY` / `GEMINI_API_KEY` |

Start command (Windows, PowerShell):

```powershell
cd "E:\Projects\Realtime Triage\wt-t11"
$env:PYTHONPATH = "src"
$env:LOCAL_ASR_DIR = "E:/Projects/asr"
& "E:\Projects\Realtime Triage\realtime-triage\.venv312\Scripts\python.exe" -m triage live --no-laya --port 8765
```

Check: `GET /api/status` shows `readers.jev.status = "ready"` with detail `typesafe/jev-1.13-20260917 via openrouter`.

### 5.2 Code changes

| # | Change | Where | Why |
|---|---|---|---|
| B1 | Return the rules that fired (`fired: [{id, then, source}]`), matched against committed findings and parsed numbers; an unknown number counts as not fired | `LiveService.decisions()` in `src/triage/live.py` | The screen must name the rule and page behind each decision |
| B2 | Serve the new frontend as the main page | `create_app()` static mount | One origin for page and API |
| B3 | Show only the `jev` reader to users; keep others for internal comparison | `/api/status` or frontend | One clear reading model |
| B4 | **Cache policy:** the cache stores every request (the conversation text) and response as plain JSON in `cache/jev/`. Decide: keep it for the length of a call only and delete it after, or encrypt it with a retention limit. Don't remove it outright, because the replay in step 4 relies on it to avoid paying again for earlier turns | `src/triage/cache.py` | Call text on disk is personal data |
| B5 | **Consent and data agreement** in place of the current `no_patient_data` flag: the caller's words are sent to OpenRouter and TypeSafe. Record consent per call, and have a data processing agreement with the provider | `ScoreRequest`, `data.assert_shareable`, frontend start screen | Conversation text leaves the organisation |
| B6 | **Spending limit:** a daily cost cap, using `cost_usd` from each call record; stop Jev calls and show a clear message when it is reached. Also set a limit in the OpenRouter dashboard | `live.py` | Protects against runaway cost |
| B7 | **Logs without call text:** check that `logs/` and error messages don't contain transcripts | `cache.py` (`LOG_PATH`), `live.py` | Same reason as B4 |
| B8 | Per-user rate limits and login, **only if the system is hosted for several users** | `live.py` | The current limiter is one bucket for the whole server |

Each change gets a unit test in `tests/`. B1 has to pass the reference call in section 10.

---

## 6. Frontend work

Full specification: **`webapp_spec.md`**. With Jev, the one difference is the request body:

```json
{"reader": "jev", "turns": [...], "window": null, "seq": 7, ...}
```

Main screens:
1. **Start:** consent for the call, system status (Jev ready, speech ready), language EN/বাংলা.
2. **Call screen:**
   - the conversation, with microphone and text input;
   - isolation and urgency, with the rule and page behind each;
   - the 23 findings and 4 numbers;
   - the next question;
   - the timeline.
3. **End of call:** summary, copy as text, clear.

Display requirements:
- "not discussed" never looks like "absent";
- colour is never the only signal;
- `HOME_CARE_CALLBACK` is never shown as "safe";
- replies are ordered by `seq`;
- no turns are lost on error.

---

## 7. Speech to text

| Engine | Where it runs | Note |
|---|---|---|
| `local-conformer` | On the backend machine, offline | Audio stays on the server. Needs `LOCAL_ASR_DIR` and sherpa-onnx |
| `groq-whisper-v3`, `-turbo` | Groq (online) | Audio goes to Groq |
| `gemini-transcribe` | Google (online) | Audio goes to Google; low free quota |

**Recommendation:** use `local-conformer`, so only the text goes to Jev and the audio never leaves the server.

The transcribed text is editable before it is sent for reading. This matters: speech recognition errors are the main cause of missed symptoms (section 9).

---

## 8. Decision logic (existing, unchanged)

- **Findings:** 23 three-state findings and 4 numbers (`configs/findings.yaml`). The list is in `webapp_spec.md`, section 4.
- **Rules:** 3 isolation rules and 16 urgency rules, each with publisher, document, edition, page and a verbatim quote:
  - DGHS Measles 2026
  - DGHS Dengue 2025
  - WHO/UNICEF 2011
  - NICE NG143

  Urgency is the highest level among the rules that fire; the default is `HOME_CARE_CALLBACK`.
- **Safety invariants**, hard-coded and not configurable:
  1. rash reported absent never lowers isolation;
  2. any danger sign present forces `GO_NOW`;
  3. isolation and urgency are independent.
- **Next question:** danger signs are asked first, then the question most likely to change a decision.

---

## 9. Expected performance and cost

Measured on 110 real Bangla test calls (`docs/benchmarks.md`):

| Measure | Jev |
|---|---|
| Macro-F1, clean transcripts | **0.906** [0.855, 0.941] (best of all readers tested) |
| Macro-F1, 15% of words garbled (simulated speech errors) | 0.844 [0.780, 0.893] |
| Macro-F1 on real recogniser output | Not measured: that text is not de-identified, so it was not sent to hosted models |
| Time per request | 368 ms median, 820 ms at p90 (network included) |
| Cost | $0.157 per 1,000 requests ($0.042 per million input tokens, output free) |

**Cost estimate:** one request per caregiver turn. A call with 10 caregiver turns ≈ 10 requests ≈ $0.0016. 1,000 such calls a day ≈ $1.6 a day. The cost grows with call length, because each request carries the whole conversation.

**Triage quality** (development calls, rules applied to Jev's findings, against Claude Opus labels):

| Measure | Value |
|---|---|
| Emergency recall | 0.625 |
| Over-triage | 0.412 |
| Under-triage | 0.037 |

The system rarely sends a sick child too low, but sends many calls to a higher level than needed.

---

## 10. Verification and acceptance

**Reference call** (one caregiver turn):

> আমার বাচ্চার তিন দিন ধরে জ্বর, গায়ে লাল দানা উঠেছে, কাশিও আছে। খিঁচুনি হয়নি।

Expected:
- fever, rash, cough present; convulsions absent; others not discussed;
- days of fever 3;
- isolate yes (ISO-PH-1);
- urgency `GO_NOW` (URG-PH-13);
- next question: remaining danger signs.

This output was confirmed on the local model. **Run it once on Jev and record the result as the Jev baseline.**

Checks:
1. `/api/status` reports Jev ready with the pinned build.
2. A wrong or missing key shows a clear message; no crash.
3. A single danger sign (e.g. convulsions) gives `GO_NOW`, naming URG-PH-1.
4. A reply with a lower `seq` is ignored by the frontend.
5. The Jev request rate stays at about one per caregiver turn (count requests against `cache/jev/`).
6. Network loss to Jev: an error shows, and the call is kept.
7. The spending cap stops calls and says why (B6).
8. No transcript text appears in logs (B7); cached call text follows the policy in B4.
9. Existing test suites still pass: `python -m unittest discover -s tests -v` and `node --test tests/js/*.test.mjs`.
10. A native speaker reviews the Bangla interface text.

---

## 11. Deployment

| Stage | Setup |
|---|---|
| **1. Single workstation** | Backend on the health worker's computer at `127.0.0.1`; frontend served by the same backend. Needs internet only for Jev. No GPU |
| **2. Shared server** (optional) | Adds: HTTPS, login, the domain added to the host and origin allow-list in `create_app()`, `POST /api/rules` and upload endpoints removed or restricted, per-user limits (B8). Audio is uploaded to the server; with `local-conformer` it goes no further |

Hardware for stage 1: any recent laptop with Chrome or Edge. Jev runs remotely, so the machine only runs the offline speech recogniser, the rules and the web server.

---

## 12. Work plan

| Phase | Work | Output |
|---|---|---|
| 0. Access | OpenRouter (or TypeSafe) account, API key, spending limit in the dashboard, data agreement started | Key in `.env`; `/api/status` shows Jev ready |
| 1. Baseline | Run the reference call and a few demo calls (`/api/scripts`) on Jev; record findings, decisions, time and cost | Jev baseline note |
| 2. Backend | Changes B1–B7, each with a test | Merged backend changes |
| 3. Frontend | Screens per `webapp_spec.md`, with `reader: "jev"` | Working call screen |
| 4. Speech | Offline recogniser connected; edit-before-send | Spoken turns scored end to end |
| 5. Verification | Section 10 checks | Signed-off checklist |
| 6. Go-live gates | Section 13 | Release decision |

---

## 13. Go-live requirements

Before the system is used on real calls:

1. **Clinical review:** a clinician reviews and approves the 19 rules and the danger-sign list. Today the rules are approved by the project lead (`PI_APPROVED`), and the danger-sign list (`safety_class` in `findings.yaml`) is still marked as a placeholder.
2. **Data protection:**
   - caller consent;
   - a data processing agreement with OpenRouter and TypeSafe;
   - cache and log policy applied (B4, B7).
3. **Over-triage accepted:** the service accepts the over-triage rate in section 9, or the rules are tuned and measured again.
4. **Speech quality:** the error rate on real recogniser text is measured on de-identified calls with Jev.

---

## 14. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Jev API unavailable or slow | No new readings during a call | Show the error, keep the call. Optional fallback reader: `bert` (local mmBERT-small, 0.858 macro-F1, offline) |
| Model build changes at the provider | Pinned build rejected; reading stops | Planned upgrade: change the pin, rerun section 10 |
| Conversation text sent to a third party | Privacy and legal exposure | Consent, data agreement, cache and log policy (B4–B7) |
| Speech recognition errors | Missed symptoms | Offline recogniser, editable text, health worker checks the transcript |
| Over-triage | More referrals than needed | Monitor; tune rules after clinical review |
| `HOME_CARE_CALLBACK` read as "safe" | Under-care | Wording and grey colour in the UI; never shown as safe |
| Cost growth on long calls | Higher bills | Daily cap (B6), dashboard limit, optional `window` (last N turns) |
| API key leak | Misuse and cost | `.env` not committed, key kept only on the server, rotate if exposed |

---

## 15. References in the code base

| Topic | File |
|---|---|
| Jev client | `src/triage/adapters.py` (`Jev`, `ModelExtractor`, `Questions`) |
| Server and API | `src/triage/live.py` |
| Question wording | `configs/prompts.yaml` |
| Findings | `configs/findings.yaml` |
| Rules | `configs/rules.yaml` |
| Decision engine | `src/triage/engine.py` |
| Safety invariants | `src/triage/safety.py` |
| Cache | `src/triage/cache.py` |
| Measured results | `docs/benchmarks.md` |
| Frontend specification | `webapp_spec.md` |
