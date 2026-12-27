# Webapp spec: real-time Bangla fever–rash triage co-pilot (frontend)

What the webapp must show and do, and the API it talks to.
The backend is given and is not part of this spec: the webapp only calls it.
API shapes come from the repository `realtime-triage` at commit **471d253** (branch `b/final-test-2`).
Written 19 Dec 2026.

> **Research prototype. Not for use with real patients.** The answer key behind every accuracy number comes from LLMs, not clinicians, and no clinician has reviewed the rules. The webapp must show this on every screen.

---

## 1. Purpose and users

**User:** a health worker (HW) taking a phone call from a caregiver (CG) about a child with fever, rash or both, in Bangladesh, in Bangla.

**The job:** while the call goes on, the webapp shows:

1. which of 23 symptoms the caller has mentioned as **present**, **absent** or **not discussed**, plus 4 numbers (age, days of fever, vaccine doses, breaths per minute);
2. two separate decisions:
   - **Isolate?** (suspected measles): yes or no
   - **How urgent?** `GO_NOW` · `FACILITY_24H` · `HOME_CARE_CALLBACK`
3. **which rule and guideline page** caused each decision;
4. **what to ask next**: danger signs first, then the most useful question.

**What the webapp must never do:** diagnose, give treatment advice, change a decision it got from the API, or show "not discussed" as "no".

**It is a demo app with four modes** (section 7.6), all feeding the same call screen:

1. **Real calls:** play a recorded call from our dataset; its transcript appears line by line in time with the audio, on the HW or CG side, and the system reads it live.
2. **Type:** type turns live, as HW or CG.
3. **Speak:** speak turns live into the microphone, as HW or CG.
4. **Two-person call:** two people call each other through the website (one HW, one CG) and the system reads the conversation as it happens.

In the dataset, the TV/radio show **host plays the health worker** and the **caller plays the caregiver**.

---

## 2. Flow

```
Real call   ──► audio plays; each transcript line is added at its time, with its saved speaker label ──► new turn
Microphone  ──► 16 kHz WAV ──► POST /api/stt (Gemini or Groq) ──► Bangla text ──► new turn (HW/CG, can edit)
Typed text  ─────────────────────────────────────────────────────────────────────► new turn
Two-person  ──► each laptop sends its own speech to /api/stt, tagged with its own role ──► shared turn list

All turns ──► POST /api/score (reader "jev") ──► symptoms, numbers, decisions, next question ──► redraw
```

- The webapp keeps the call as a list of turns **in memory**. Each turn is `{speaker: "HW" | "CG", text, t}`.
- After **every caregiver turn**, and after any edit, it sends the whole call to `/api/score` and redraws.
- A score reply usually comes back in under a second (Jev: 368 ms median, 820 ms at p90, network included). Speech-to-text takes longer.

---

## 3. Existing frontend you can reuse

The current researcher page lives in `realtime-triage/src/triage/live_static/` (use the `wt-t11` folder for the final version):

| File                              | Use                                                                                           |
| --------------------------------- | --------------------------------------------------------------------------------------------- |
| `core.js`                         | Pure page logic with 17 Node tests (`tests/js/`). Reuse it                                    |
| `i18n.js`                         | English and Bangla interface text. Reuse the Bangla; new Bangla needs a native-speaker check  |
| `capture-worklet.js`              | Microphone capture as an AudioWorklet, giving 16 kHz PCM                                      |
| `app.js`, `index.html`, `app.css` | The old crowded workbench. Read it for examples; build the new screen fresh                   |

**Suggested approach:** build a new, simpler health-worker screen as plain HTML, CSS and JS. If you use React, Vue or Svelte, build to static files (section 8).

---

## 4. Data the webapp displays

### 4.1 The 23 three-state findings

Each comes back with probabilities `{present, absent, not_discussed}` and a committed state.

| id                              | English                                                |
| ------------------------------- | ------------------------------------------------------ |
| `fever`                         | Fever                                                  |
| `rash`                          | Rash                                                   |
| `cough`                         | Cough                                                  |
| `runny_nose`                    | Runny nose                                             |
| `red_eyes`                      | Red eyes                                               |
| `measles_contact`               | Contact with a person who has measles                  |
| `breathing_difficulty`          | Difficulty breathing                                   |
| `fast_breathing`                | Fast breathing, as described by the caregiver          |
| `chest_indrawing`               | Chest indrawing                                        |
| `unable_to_drink_or_breastfeed` | Unable to drink or breastfeed                          |
| `vomits_everything`             | Vomits everything                                      |
| `convulsions`                   | Convulsions                                            |
| `lethargic_or_unconscious`      | Lethargic or unconscious                               |
| `mouth_ulcers`                  | Mouth ulcers                                           |
| `eye_clouding`                  | Clouding of the eye                                    |
| `diarrhoea`                     | Diarrhoea                                              |
| `dehydration_signs`             | Signs of dehydration                                   |
| `abdominal_pain`                | Abdominal pain                                         |
| `persistent_vomiting`           | Persistent vomiting                                    |
| `bleeding`                      | Bleeding from gums or nose, or blood in stool or vomit |
| `reduced_urine`                 | Reduced urine output                                   |
| `cold_hands_feet`               | Cold hands and feet                                    |
| `malnutrition`                  | Malnutrition                                           |

Bangla labels come from `/api/status` (`label_bn`), so don't hard-code them.

### 4.2 The 4 numbers

| id                 | Meaning                                         | Unit               |
| ------------------ | ----------------------------------------------- | ------------------ |
| `age`              | Child's age                                     | months             |
| `fever_days`       | Days of fever                                   | days               |
| `mr_vaccine_doses` | Measles-rubella vaccine doses                   | doses              |
| `respiratory_rate` | Breaths in one minute, counted by the caregiver | breaths_per_minute |

Each comes back as `{span, value, unit}`, where `span` is the words the number was read from.

- `span: null`: **not stated**. Show "not stated".
- Key missing: **not read**. Show nothing, or "not read".

### 4.3 Display rules (must keep)

- **Three different looks** for present, absent and not discussed, each with a text label. "Not discussed" must never look like "absent".
- Show the probability on hover or in a detail view, not as the main signal.
- Group findings: **danger signs** first (convulsions, lethargic, unable to drink, vomits everything, chest indrawing, bleeding, cold hands/feet), then measles signs (fever, rash, cough, runny nose, red eyes, measles contact), then the rest.

---

## 5. Rules: what the webapp shows about them

The webapp does not decide anything. It shows **which rule caused the decision** and its guideline page. The rules come from `GET /api/rules` (section 6.6). This table is for reference and for the tests.

All 19 have status `PI_APPROVED`, meaning approved by the project lead. **No clinician has approved them.** Say so in the UI.

### Isolation (3)

| id       | When                      | Source                   |
| -------- | ------------------------- | ------------------------ |
| ISO-PH-1 | fever + rash + cough      | DGHS Measles 2026, p. 12 |
| ISO-PH-2 | fever + rash + runny nose | DGHS Measles 2026, p. 12 |
| ISO-PH-3 | fever + rash + red eyes   | DGHS Measles 2026, p. 12 |

### Urgency (16)

| id        | When                          | Then         | Source                   |
| --------- | ----------------------------- | ------------ | ------------------------ |
| URG-PH-1  | convulsions                   | GO_NOW       | DGHS Measles 2026, p. 24 |
| URG-PH-2  | lethargic or unconscious      | GO_NOW       | DGHS Measles 2026, p. 24 |
| URG-PH-3  | unable to drink or breastfeed | GO_NOW       | DGHS Measles 2026, p. 24 |
| URG-PH-4  | vomits everything             | GO_NOW       | DGHS Measles 2026, p. 24 |
| URG-PH-5  | chest indrawing               | GO_NOW       | WHO/UNICEF 2011, p. 41   |
| URG-PH-6  | bleeding                      | GO_NOW       | DGHS Dengue 2025, p. 75  |
| URG-PH-7  | cold hands and feet           | GO_NOW       | DGHS Dengue 2025, p. 75  |
| URG-PH-8  | fast breathing                | GO_NOW       | DGHS Dengue 2025, p. 48  |
| URG-PH-9  | persistent vomiting           | GO_NOW       | DGHS Dengue 2025, p. 28  |
| URG-PH-10 | abdominal pain                | GO_NOW       | DGHS Dengue 2025, p. 75  |
| URG-PH-11 | dehydration signs             | GO_NOW       | DGHS Measles 2026, p. 24 |
| URG-PH-12 | reduced urine                 | GO_NOW       | DGHS Dengue 2025, p. 75  |
| URG-PH-13 | fever + rash                  | GO_NOW       | DGHS Measles 2026, p. 20 |
| URG-PH-14 | fever + age < 3 months        | GO_NOW       | NICE NG143, p. 8         |
| URG-PH-15 | fever + age < 6 months        | FACILITY_24H | NICE NG143, p. 8         |
| URG-PH-16 | difficulty breathing          | GO_NOW       | DGHS Measles 2026, p. 24 |

### Working out "because" in the webapp

The `/api/score` reply gives the decision but **not the list of rules behind it**. The webapp works it out:

1. On load, fetch `GET /api/rules`. It returns `{"text": "<raw YAML>"}`. Parse it with a YAML library bundled into the page (e.g. `js-yaml`; no CDN). Use `isolate_rules` and `urgency_rules`.
2. Each rule has `id`, `when`, `then` (urgency only) and `source` (`publisher`, `document`, `edition`, `printed_page`, `pdf_page`, `quote`).
3. A rule **fired** when every condition in `when` holds:
   - `fever: present` (or `absent`): `decision.findings.fever` equals it;
   - `age: {"<": 3}` (ops `<`, `<=`, `>`, `>=`): `quantities.age.value` exists and passes. **An unknown number means not fired.**
4. Show fired isolation rules under **Isolate?** Under **Urgency**, show the fired rules whose `then` equals the shown urgency.
5. Tapping a rule shows its `quote`, document and page.

Keep this matching in one plain function with a test (section 10).

**The list can be empty even when urgency is above the default.** The decision also uses probabilities and built-in safety checks, so an uncertain finding or a safety check can raise it. In that case:

- if `decision.overrides` is not empty, show it, e.g. `go_now:convulsions` as "Danger sign present: convulsions (safety check)";
- if `decision.unsure_about` is set, show "No danger sign is clear yet. In doubt: …";
- otherwise show "Raised because a finding is uncertain", naming `decision.doubts` for urgency (the unrecorded signs the reader doubted most) and the top items of `decision.voi` for isolate (which also counts what nobody mentioned).

### `HOME_CARE_CALLBACK` is not "safe"

The project's notes say the home-care level is not safe to act on. **Never show `HOME_CARE_CALLBACK` as "safe" or "no action needed".** Suggested wording: "No rule fired. This does not mean the child is safe." Show it in grey, not green.

**Not sourced yet:** the danger-sign list (section 4.3) and the "danger signs" question group are still marked as placeholders in the project config.

---

## 6. API the webapp calls

Base URL: same origin as the page, e.g. `http://127.0.0.1:8600` (or `https://<Wi-Fi address>:8600` in a two-person call). The webapp uses GET, POST and one WebSocket (6.9).

### 6.1 Every POST must

| Rule                                                                                                          | If not                 |
| ------------------------------------------------------------------------------------------------------------- | ---------------------- |
| Come from the same origin (`127.0.0.1`, `localhost`, or the server laptop's Wi-Fi address in a two-person call; same port) | 403 |
| Send the right `Content-Type`: `application/json`, or `audio/wav` for `/api/stt`                              | 415                    |
| Send `Content-Length` (`fetch` does this)                                                                     | 411                    |
| Stay under the size limits: JSON 256 KB, one utterance WAV 10 MB                                              | 413                    |
| Stay under the rate limit (60 per minute by default)                                                          | 429 with `Retry-After` |

The server's security policy allows only `script-src 'self'` and `connect-src 'self'`. **No CDN scripts, web fonts or calls to other sites from the page.** Bundle everything.

### 6.2 `GET /api/health`

Is the server up? `200` = yes.

### 6.3 `GET /api/status`

Call it on load.

```json
{
  "readers": { "jev": {"status": "ready|unavailable|error", "detail": "typesafe/jev-1.13-20260917 via openrouter"} },
  "findings": [ {"id": "fever", "en": "Fever", "bn": null, "label_bn": "...", "question_bn": "...", "answer_type": "choice3", "unit": null} ],
  "stt": { "gemini-transcribe": "ready | unavailable: <why>", "groq-whisper-v3": "ready | unavailable: <why>" },
  "stt_auto": { "order": ["gemini-transcribe", "groq-whisper-v3"], "active": "gemini-transcribe" },
  "lan_url": null,
  "decisions": {"available": true, "reason": null},
  "limits": {"max_turns": 200, "max_text": 4000, "per_minute": 60}
}
```

- Use `label_bn` and `question_bn` for the Bangla UI. They are drafts, so a native speaker still checks them.
- If `readers.jev.status` is not `ready`, show its `detail` and block scoring. A rejected or missing key shows here.
- Respect `limits`: at most 200 turns of at most 2,000 characters each.

### 6.4 `POST /api/score` (the main call)

Request:

```json
{
  "reader": "jev",
  "turns": [
    { "speaker": "HW", "text": "বলুন, কী সমস্যা?", "t": 0.0 },
    { "speaker": "CG", "text": "আমার বাচ্চার তিন দিন ধরে জ্বর ...", "t": 4.2 }
  ],
  "window": null,
  "seq": 7
}
```

- `reader`: always `"jev"`.
- `turns`: 1 to 200; `text` 1 to 2,000 characters; `t` is seconds into the call (optional).
- `window`: `null` = the whole call.
- `seq`: increase it on every request. **Ignore any reply whose `seq` is lower than the one on screen**, because replies can arrive out of order.
- Send no other keys: unknown keys are rejected.

Response:

```json
{
  "seq": 7, "reader": "jev", "window": [0, 1],
  "readings":   { "fever": {"present": 0.97, "absent": 0.01, "not_discussed": 0.02}, "...": {} },
  "quantities": { "fever_days": {"span": "তিন দিন", "value": 3, "unit": "days"}, "age": {"span": null, "value": null, "unit": "months"} },
  "decision": {
    "available": true, "heard": true,
    "isolate": true,  "p_isolate": 0.98,
    "urgency": "GO_NOW", "p_urgency": {"GO_NOW": 0.95, "FACILITY_24H": 0.03, "HOME_CARE_CALLBACK": 0.02},
    "overrides": [],
    "escalate": [],
    "findings": { "fever": "present", "convulsions": "absent", "bleeding": "not_discussed", "...": "..." },
    "next_question": "danger_signs",
    "next_question_reason": "danger signs are asked first, one at a time, until the call is urgent",
    "next_question_members": ["lethargic_or_unconscious", "unable_to_drink_or_breastfeed", "..."],
    "voi": [ {"finding": "danger_signs", "voi": 0.41, "p_change": 0.30, "members": ["..."]} ],
    "timeline": [ {"turn": 1, "urgency": "GO_NOW", "isolate": true, "next_question": "danger_signs", "heard": true} ]
  },
  "evidence": { "convulsions": [ {"polarity": "absent", "cue": "...", "said": "খিঁচুনি হয়নি", "turn": 1} ] },
  "server_ms": 160.2
}
```

(The numbers show the shape only; they are not real output. The reply has a few more fields the webapp can ignore.)

How to use it:

- `decision.available: false` comes with `reason`. Show the reason; still show the findings.
- `decision.heard: false` (also on each `timeline` entry): no symptom has been talked about yet, only a greeting or a "yes". Show no urgency and no isolate, neither "Go now" nor "Home care", and do not count it as a rise. "Ask next" still works.
- **Chips:** colour from `decision.findings` (committed state). Use `readings` only for the probabilities.
- **Ask next:** `next_question` is a group (`danger_signs`) or a finding id. Ask the first item of `next_question_members` (or `next_question` itself if it is a finding). Its Bangla text is `question_bn` from `/api/status`. If `next_question` is `null`, show `next_question_reason`.
- A recorded sign is dropped when a later reading of the whole call is at least 95% sure it was never mentioned.
- When only doubt raised the urgency to `GO_NOW` (no rule met, no danger sign recorded), `next_question` is the sign the reader doubted most, and `unsure_about` names it (also on each `timeline` entry). Show "Not sure yet" and that sign, not "Go now", and do not count it as a rise. Once that sign was asked about and is still in doubt, `unsure_about` is `null` and "Go now" shows. `urgency` itself stays `GO_NOW` throughout.
- When the HW turn is exactly the suggested question, the server won't suggest it again. So an "I asked it" button should add the question text unchanged as an HW turn.
- `evidence` may be empty. When it isn't, show "said: …, turn N" next to the finding.
- `timeline`: urgency and isolate after each caregiver turn, for a small history strip.
- Errors: 502 = reading failed (the body says why); 429 = rate-limited.

### 6.5 `POST /api/stt?engine=auto`

- Body: one utterance as 16 kHz mono WAV. Header: `Content-Type: audio/wav`.
- Response: `{"results": [{"engine": "...", "text": "..."}], "server_ms": 812.0}`, or `{"engine": "...", "error": "..."}` inside `results` on failure.
- **`engine=auto`: the server picks (decided 22 Dec 2026).** **Gemini** (`gemini-transcribe`) first, **Groq Whisper v3** (`groq-whisper-v3`) as the backup. Both are online, on free keys.
  - Why Gemini first: on real calls Groq was 2–4 times faster (0.6–1.0 s against 1.6–2.4 s) but lost symptom words, e.g. জ্বর heard as "জোজ".
  - If Gemini fails, runs out of keys or takes more than 8 s, the same audio goes to Groq. Gemini then rests for 60 s, so the next turns don't wait on it again.
  - Each `*_API_KEY` line in `.env` may hold several keys separated by commas. A rejected or rate-limited key gives way to the next one.
  - The reply's `results[0].engine` names the engine that answered; `skipped` lists any that failed first. `/api/status` → `stt_auto.active` names the engine that goes first now. Show it next to the mic ("Speech: Gemini").
- Put the text in the input box. The user picks the speaker (HW or CG) and can edit it before it is added. In the two-person call, the speaker is the laptop's own role.
- Speak mode shows words in the box while the user talks: the browser's own recognizer (Web Speech API, `bn-BD`; Chrome and Edge, online) gives a rough preview, and this endpoint's text replaces it at stop. Without that recognizer the box fills only at stop. The box is read-only while recording.
- The mic stays on for the whole call; it stops only when pressed (or after 4 min with no Add, the server's audio limit). Add (or Enter) while it listens makes the box's words this speaker's turn at once, switches the speaker and keeps listening. That turn's audio alone goes to this endpoint, and its text replaces the preview in the turn, which is then read. A turn edited or deleted before the reply keeps the person's version.
- Before showing the mic, check that at least one engine says `ready`.
- The offline `local-conformer` is not used.

### 6.6 `GET /api/rules`

Returns `{"text": "<raw YAML of the rules>"}`. Used only for section 5. **The webapp never writes rules.**

### 6.7 `GET /api/scripts`

Demo calls, for a "Play demo call" button.

### 6.8 Real-call library

- `GET /api/calls`: every demo call, as `{id, region, category, summary, duration_sec, score, child, reason}`, already ranked (best first within each region and category).
- `GET /api/calls/{id}`: one call's lines, `[{start, end, speaker: "HW" | "CG", text}]`, times in seconds from the start of the clip.
- `GET /api/calls/{id}/audio`: the clip (mp3).
- The server reads these only from `data/real/calls`, written by `scripts/cut_identity.py`: copies of the dataset's calls with every caller's name and place cut out of the audio and the transcript. It never reads the originals (`DEMO_CALLS_DIR`), and a call that has not been checked is left out.

### 6.9 Two-person call rooms

Rooms live in server memory and use plain HTTP: each browser asks for new events every 0.5 s. This needs no extra package and is fast enough for two people.

- `POST /api/room` with `{role}` creates a room and returns `{code, token, role, creator}`. The code has 4 digits; the token (32 hex characters) is the secret for every later request.
- `POST /api/room/{code}/join` with `{role}` returns the same shape. A role can be taken only once (409 if taken).
- `POST /api/room/{code}/send` with `{token, kind, data | text}`. `kind` is `signal` (WebRTC offer, answer and ICE candidates, so the two browsers send audio straight to each other), `turn` (a transcribed turn; its speaker is always the sender's role) or `leave`.
- `GET /api/room/{code}/events?token&after=n` returns `{role, creator, roles, events, n}`: every event after number `n`, in order, so both laptops see the same turns in the same order.
- At most 20 rooms; a room is dropped after 3 hours without use. A wrong token gets 422 or 404.
- `/api/status` → `lan_url` is the address laptop B opens (`https://<Wi-Fi address>:8600/`) when the server runs with `--lan`, else `null`.
- Each laptop scores the shared turns itself. The second, identical Jev request is answered from the server's cache, so it costs nothing extra.

---

## 7. Screens and behaviour

### 7.1 Start screen

- Research-only banner (on every screen).
- Status: "Jev ready" or the `detail` text; "Speech: Gemini" (or Groq, or "off" with the reason).
- Language switch EN / বাংলা (top right).
- Four buttons, one per mode: **Real calls** · **Type** · **Speak** · **Two-person call**.
- No consent checkbox (plan changed, 22 Dec 2026).

### 7.2 Call screen

Laptop layout, 3 columns. Collapse to one column under ~900 px.

| Left: the call                          | Middle: decisions                                             | Right: findings                                |
| --------------------------------------- | ------------------------------------------------------------- | ---------------------------------------------- |
| Turns, HW and CG in different styles    | **Isolate?** big yes/no                                       | Danger signs first                             |
| Mic button, HW/CG speaker toggle        | **Urgency** big label in its colour                           | 23 chips: present / absent / not discussed     |
| Text box to type a turn                 | "Because: URG-PH-1 · DGHS Measles 2026 p. 24" (tap for quote) | 4 numbers, with the words they came from       |
| Edit or delete a turn (rescore after)   | Safety-check overrides, if any                                |                                                |
|                                         | **Ask next:** the Bangla question and the reason              |                                                |
|                                         | Timeline: urgency after each turn                             |                                                |

Behaviour:

- Score after each CG turn and after any edit. Show a small "reading…" state and keep the old result on screen until the new one arrives.
- Drop stale replies by `seq`.
- On 429, wait `Retry-After` seconds, then retry once.
- On 502 or a network error, show the error and keep the call. **Never lose the turns.**
- When urgency rises, make it obvious with colour **and** text.
- "Ask next" has an "I asked it" button that adds the question as an HW turn.

### 7.3 End of call

- Summary: isolate, urgency, rules with pages, findings present and absent, numbers, danger signs still not discussed.
- "Copy as text". Nothing is saved or sent anywhere by default.
- "Clear call" wipes the turns from memory.

### 7.4 Accessibility (do not cut)

- Colour is never the only signal: every state and urgency level also has a text label.
- Keyboard: Enter sends a typed turn; one key starts and stops the mic; Tab order follows the layout.
- WCAG AA contrast. Bundle a Bangla font locally, e.g. Noto Sans Bengali.
- `aria-live="polite"` on the decision panel, so a screen reader announces urgency changes.

### 7.5 Colours (match the poster)

Dark teal base with one orange accent. Urgency: `GO_NOW` red, `FACILITY_24H` amber, `HOME_CARE_CALLBACK` grey.

### 7.6 The four modes

All four modes use the call screen in 7.2. Only the left column changes.

#### Mode 1: Real calls (demo library)

**The calls.** The 1,061 real calls in the dataset repo `bengali-patient-calls-dataset` (`calls/` folder: `index.csv`, `audio/*.mp3`, `srt/*.srt`), grouped exactly as the repo groups them:

| Region | Dengue | Measles | Seasonal fever | Other fever |
| --- | --- | --- | --- | --- |
| Bangladesh | 63 | 10 | 501 | 229 |
| Kolkata | 24 | 0 | 169 | 65 |

Calls whose video was taken down have no audio. They are left out of the library.

**Speaker labels and ranking: made once, saved, not redone in the demo.** A script (`scripts/label_demo_calls.py`) reads every call in full with Gemini (free key) and writes `calls/demo_labels.jsonl` in the dataset repo, one row per call:

```json
{"id": "26Qgedo4_mM_04", "lines": [{"start": 1.0, "end": 2.0, "speaker": "CG", "text": "হ্যালো আসসালামু আলাইকুম।"}],
 "score": 7, "child": false, "reason": "host asks age and follow-ups; caller answers", "model": "gemini-...", "made": "2026-12-23"}
```

- **Speakers:** each line is labelled `HW` (the show's host) or `CG` (the caller). One subtitle line can hold both speakers, e.g. "আচ্ছা। তিন দিন ধরে অনেক জ্বর… আপনার বয়স কত?". The script then splits it into sentences, and each part gets a share of the line's time in proportion to its length.
- **The text must not change.** The script checks that the labelled lines joined together equal the original transcript, and redoes any call that fails.
- **Score, 0–10, from reading the whole call:**
  1. **Back-and-forth matters most.** The host asks real questions ("আপনার বয়স কত?", "কতদিন ধরে জ্বর?", "কাশি আছে?") and the caller answers them.
  2. Symptoms are clearly described.
  3. A child as the patient is a bonus, not a rule: an adult call with good back-and-forth beats a child call with none.
  4. Very short, unclear or one-way calls go to the bottom.
- Several calls go in one Gemini request, so all 1,061 fit the free quota in a day or two. If the quota runs out, the script stops and the next run carries on from the last saved row.

**Screen.**
- Pick region and disease group, then a call from the ranked list. Each row shows the summary, length, score, child or adult, and the one-line reason.
- Player: play, pause and seek (keyboard: space plays and pauses).
- While the audio plays, each line appears when its time comes, on the HW or CG side. Each CG line triggers scoring once it has been said in full, never before.
- Seeking rebuilds the turns up to that point and scores them again. Seeking back clears the old result at once: it belongs to a later moment.
- The transcript comes from the dataset, not from speech-to-text, so a real call costs no Gemini or Groq quota. Each CG line costs one Jev request.

#### Mode 2: Type

- A text box and an HW/CG toggle. Enter adds the turn. This is today's `hw.html` behaviour.

#### Mode 3: Speak

- A mic button and an HW/CG toggle. Speech goes to `/api/stt?engine=auto` (6.5). The text lands in the box to check and edit, then is added.
- Optional "auto-add": each pause of about 0.8 s ends a turn, and the turn is added without editing.

#### Mode 4: Two-person call (same Wi-Fi now, internet later)

- **Laptop A** runs the server and opens the call screen. **Laptop B** opens `https://<A's Wi-Fi address>:8600` on the same Wi-Fi.
- A creates a room and gets a 4-digit code. B joins with the code. Each picks a role, HW or CG.
- The two browsers send audio straight to each other (WebRTC), so they hear each other like a phone call.
- Each laptop transcribes **only its own microphone**, cut at pauses, so every turn's speaker is known from the role, with no guessing.
- Turns are shared through the room (6.9). Both laptops show the same call screen and the same live result.
- **HTTPS is required:** Chrome allows the mic on another computer's address only over HTTPS. The server uses a self-signed certificate made once; laptop B accepts the browser warning once.
- Use headphones, or sit in separate rooms. Otherwise each mic also picks up the other person and turns appear twice.
- Start it with `python -m triage live --no-laya --port 8600 --lan`. The server prints both addresses. Windows may ask once to let Python through the firewall: allow it on private networks.
- **Later (not now): over the internet.** This needs a public address with a real certificate, logins, and a TURN relay server for networks that block direct connections.

---

## 8. Building the frontend

- **Plain HTML/JS is enough.** If you use a framework, `npm run build` to static files, which are then served from the same origin as the API.
- **Dev server (Vite and similar):** the API refuses cross-origin POSTs. Proxy `/api` to `http://127.0.0.1:8600` and set the proxied `Origin` header to `http://127.0.0.1:8600`, or every POST gets 403.
- **Microphone:** Chrome or Edge. `127.0.0.1` and `localhost` count as secure, so no HTTPS is needed on the server laptop itself. The second laptop in a two-person call needs HTTPS (7.6). Use `capture-worklet.js` to get 16 kHz PCM, then wrap it as a WAV (`RIFF` header) before sending.
- No external requests from the page: no analytics, CDNs or web fonts.
- Keep the logic in plain functions with `node --test` tests, like `core.js`:
  - state → look
  - seq handling
  - grouping
  - rule matching (section 5)
  - summary text

---

## 9. Out of scope (first version)

User accounts, saving calls, analytics, a mobile app, editing rules, other illnesses, other languages, any clinical claim, and two-person calls over the internet (later).

---

## 10. Acceptance checks

**End-to-end, using the poster's invented call** (run it once on Jev and record the result as the Jev baseline):

Input, one CG turn:

> আমার বাচ্চার তিন দিন ধরে জ্বর, গায়ে লাল দানা উঠেছে, কাশিও আছে। খিঁচুনি হয়নি।

Expected on screen:

- fever, rash, cough: **present**; convulsions: **absent**; the other 19: **not discussed**
- days of fever: **3**
- isolate: **yes**, because ISO-PH-1 (DGHS Measles 2026, p. 12)
- urgency: **GO_NOW**, because URG-PH-13 (DGHS Measles 2026, p. 20)
- ask next: the other danger signs (very sleepy, unable to drink, vomiting everything…)

**Behaviour checks:**

1. "Not discussed" and "absent" look different and each has a text label.
2. A reply with a lower `seq` than the one on screen is ignored.
3. If the server goes down mid-call, an error shows and the turns are kept.
4. "convulsions present" alone shows `GO_NOW` with URG-PH-1 named.
5. A call where no rule fires shows `HOME_CARE_CALLBACK` in grey, with the "does not mean safe" text.
6. Every decision names its rule and page, or the override, or "raised because a finding is uncertain". Tapping a rule shows the quote.
7. Rule matching treats an unknown age as not fired (URG-PH-14 and URG-PH-15 stay off when age is not stated).
8. The page makes no request to any other host (check the browser's network tab).
9. A whole call can be run with the keyboard only.
10. A native speaker has checked the Bangla interface text.

**Mode checks:**

11. **Real calls:** every group lists its calls best first. A played call shows each line on the right side (HW or CG) within about 1 s of its audio, and the result updates after each CG line. Seeking back and forth gives the same result as playing straight through to that point.
12. **Labels file:** for every call, the labelled lines joined together equal the original transcript.
13. **Type and Speak:** each adds turns with the chosen speaker. Speak shows which engine was used.
14. **Speech fallback:** with Gemini failing or slower than 8 s, the turn is still transcribed by Groq, and the screen says which engine answered.
15. **Two-person call:** two laptops on the same Wi-Fi join one room, hear each other, and both see every turn on the right side. The result updates after each CG turn.

---

## 11. Numbers for an "about" page

Jev (`typesafe/jev-1.13`), measured on 110 real Bangla test calls (`docs/benchmarks.md`):

| Measure                                              | Value                                           |
| ---------------------------------------------------- | ----------------------------------------------- |
| Macro-F1, clean transcripts                          | **0.906** [0.855, 0.941]                        |
| Macro-F1, 15% of words garbled (simulated speech errors) | 0.844 [0.780, 0.893]                        |
| Macro-F1 on real speech-recogniser text              | Not measured                                    |
| Time per request                                     | 368 ms median, 820 ms at p90 (network included) |
| Cost                                                 | about $0.0016 for a call with 10 caregiver turns |

Limits to show next to them:

- The answer key is from LLMs, not clinicians.
- Only 20 test answers are "absent".
- No clinician has reviewed the rules.
- The call text is sent to an outside service (OpenRouter / TypeSafe).
- Accuracy on real speech-recogniser text has not been measured.
