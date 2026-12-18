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

---

## 2. Flow

```
Microphone ──► 16 kHz WAV ──► POST /api/stt ──► Bangla text ──► new turn (user picks HW/CG, can edit)
Typed text ─────────────────────────────────────────────────► new turn

All turns ──► POST /api/score ──► symptoms, numbers, decisions, next question ──► redraw
```

- The webapp keeps the call as a list of turns **in memory**. Each turn is `{speaker: "HW" | "CG", text, t}`.
- After **every caregiver turn**, and after any edit, it sends the whole call to `/api/score` and redraws.
- A score reply usually comes back in well under a second. Speech-to-text takes longer.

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
- otherwise show "Raised because a finding is uncertain", naming the top items of `decision.voi`.

### `HOME_CARE_CALLBACK` is not "safe"

The project's notes say the home-care level is not safe to act on. **Never show `HOME_CARE_CALLBACK` as "safe" or "no action needed".** Suggested wording: "No rule fired. This does not mean the child is safe." Show it in grey, not green.

**Not sourced yet:** the danger-sign list (section 4.3) and the "danger signs" question group are still marked as placeholders in the project config.

---

## 6. API the webapp calls

Base URL: same origin as the page, e.g. `http://127.0.0.1:8765`. The webapp uses GET and POST only.

### 6.1 Every POST must

| Rule                                                                                                          | If not                 |
| ------------------------------------------------------------------------------------------------------------- | ---------------------- |
| Come from the same origin (`127.0.0.1` or `localhost`, same port)                                             | 403                    |
| Send the right `Content-Type`: `application/json`, or `audio/wav` for `/api/stt`                              | 415                    |
| Send `Content-Length` (`fetch` does this)                                                                     | 411                    |
| Stay under the size limits: JSON 256 KB, one utterance WAV 10 MB                                              | 413                    |
| **Carry the attestation:** `"no_patient_data": true` in JSON, or header `x-no-patient-data: true` for audio   | 400 or 422             |
| Stay under the rate limit (60 per minute by default)                                                          | 429 with `Retry-After` |

The server's security policy allows only `script-src 'self'` and `connect-src 'self'`. **No CDN scripts, web fonts or calls to other sites from the page.** Bundle everything.

### 6.2 `GET /api/health`

Is the server up? `200` = yes.

### 6.3 `GET /api/status`

Call it on load. While `readers.bert.status` is `loading`, poll it every few seconds.

```json
{
  "readers": { "bert": {"status": "ready|loading|unavailable|error", "detail": "..."}, "...": {} },
  "findings": [ {"id": "fever", "en": "Fever", "bn": null, "label_bn": "...", "question_bn": "...", "answer_type": "choice3", "unit": null} ],
  "stt": { "local-conformer": "ready | unavailable: <why>", "...": "..." },
  "decisions": {"available": true, "reason": null},
  "limits": {"max_turns": 200, "max_text": 2000, "per_minute": 60}
}
```

- Use `label_bn` and `question_bn` for the Bangla UI. They are drafts, so a native speaker still checks them.
- If `readers.bert.status` is not `ready`, show its `detail` and block scoring.
- Respect `limits`: at most 200 turns of at most 2,000 characters each.

### 6.4 `POST /api/score` (the main call)

Request:

```json
{
  "reader": "bert",
  "turns": [
    { "speaker": "HW", "text": "বলুন, কী সমস্যা?", "t": 0.0 },
    { "speaker": "CG", "text": "আমার বাচ্চার তিন দিন ধরে জ্বর ...", "t": 4.2 }
  ],
  "window": null,
  "no_patient_data": true,
  "seq": 7
}
```

- `reader`: always `"bert"` (the final model). Other values exist for researchers; don't offer them to health workers.
- `turns`: 1 to 200; `text` 1 to 2,000 characters; `t` is seconds into the call (optional).
- `window`: `null` = the whole call.
- `seq`: increase it on every request. **Ignore any reply whose `seq` is lower than the one on screen**, because replies can arrive out of order.
- Send no other keys: unknown keys are rejected.

Response:

```json
{
  "seq": 7, "reader": "bert", "window": [0, 1],
  "readings":   { "fever": {"present": 0.97, "absent": 0.01, "not_discussed": 0.02}, "...": {} },
  "quantities": { "fever_days": {"span": "তিন দিন", "value": 3, "unit": "days"}, "age": {"span": null, "value": null, "unit": "months"} },
  "decision": {
    "available": true,
    "isolate": true,  "p_isolate": 0.98,
    "urgency": "GO_NOW", "p_urgency": {"GO_NOW": 0.95, "FACILITY_24H": 0.03, "HOME_CARE_CALLBACK": 0.02},
    "overrides": [],
    "escalate": [],
    "findings": { "fever": "present", "convulsions": "absent", "bleeding": "not_discussed", "...": "..." },
    "next_question": "danger_signs",
    "next_question_reason": "danger signs are asked first, one at a time, until the call is urgent",
    "next_question_members": ["lethargic_or_unconscious", "unable_to_drink_or_breastfeed", "..."],
    "voi": [ {"finding": "danger_signs", "voi": 0.41, "p_change": 0.30, "members": ["..."]} ],
    "timeline": [ {"turn": 1, "urgency": "GO_NOW", "isolate": true, "next_question": "danger_signs"} ]
  },
  "evidence": { "convulsions": [ {"polarity": "absent", "cue": "...", "said": "খিঁচুনি হয়নি", "turn": 1} ] },
  "server_ms": 160.2
}
```

(The numbers show the shape only; they are not real output. The reply has a few more fields the webapp can ignore.)

How to use it:

- `decision.available: false` comes with `reason`. Show the reason; still show the findings.
- **Chips:** colour from `decision.findings` (committed state). Use `readings` only for the probabilities.
- **Ask next:** `next_question` is a group (`danger_signs`) or a finding id. Ask the first item of `next_question_members` (or `next_question` itself if it is a finding). Its Bangla text is `question_bn` from `/api/status`. If `next_question` is `null`, show `next_question_reason`.
- When the HW turn is exactly the suggested question, the server won't suggest it again. So an "I asked it" button should add the question text unchanged as an HW turn.
- `evidence` may be empty. When it isn't, show "said: …, turn N" next to the finding.
- `timeline`: urgency and isolate after each caregiver turn, for a small history strip.
- Errors: 502 = reading failed (the body says why); 429 = rate-limited.

### 6.5 `POST /api/stt?engine=local-conformer`

- Body: one utterance as 16 kHz mono WAV. Headers: `Content-Type: audio/wav`, `x-no-patient-data: true`.
- Response: `{"results": [{"engine": "...", "text": "..."}], "server_ms": 812.0}`, or `{"engine": "...", "error": "..."}` inside `results` on failure.
- Put the text in the input box. The user picks the speaker (HW or CG) and can edit it before it is added.
- Use `local-conformer` (offline). The other engines (`groq-whisper-v3`, `groq-whisper-v3-turbo`, `gemini-transcribe`) **send the caller's voice to an outside company**. If you offer them at all, label them "online, not private".
- Before showing the mic, check `/api/status` → `stt["local-conformer"]` says `ready`.

### 6.6 `GET /api/rules`

Returns `{"text": "<raw YAML of the rules>"}`. Used only for section 5. **The webapp never writes rules.**

### 6.7 `GET /api/scripts`

Demo calls, for a "Play demo call" button.

---

## 7. Screens and behaviour

### 7.1 Start screen

- Research-only banner (on every screen).
- Checkbox: "This session contains no real patient information." **Nothing can be sent until it is ticked.**
- Model status: "Model ready" or the `detail` text.
- Language switch EN / বাংলা (top right).
- Buttons: Start call · Play demo call.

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

---

## 8. Building the frontend

- **Plain HTML/JS is enough.** If you use a framework, `npm run build` to static files, which are then served from the same origin as the API.
- **Dev server (Vite and similar):** the API refuses cross-origin POSTs. Proxy `/api` to `http://127.0.0.1:8765` and set the proxied `Origin` header to `http://127.0.0.1:8765`, or every POST gets 403.
- **Microphone:** Chrome or Edge. `127.0.0.1` and `localhost` count as secure, so no HTTPS is needed locally. Use `capture-worklet.js` to get 16 kHz PCM, then wrap it as a WAV (`RIFF` header) before sending.
- No external requests from the page: no analytics, CDNs or web fonts.
- Keep the logic in plain functions with `node --test` tests, like `core.js`:
  - state → look
  - seq handling
  - grouping
  - rule matching (section 5)
  - summary text

---

## 9. Out of scope (first version)

User accounts, saving calls, analytics, a mobile app, editing rules, other illnesses, other languages, and any clinical claim.

---

## 10. Acceptance checks

**End-to-end, using the poster's invented call** (real output of the final model, 17 Dec):

Input, one CG turn:

> আমার বাচ্চার তিন দিন ধরে জ্বর, গায়ে লাল দানা উঠেছে, কাশিও আছে। খিঁচুনি হয়নি।

Expected on screen:

- fever, rash, cough: **present**; convulsions: **absent**; the other 19: **not discussed**
- days of fever: **3**
- isolate: **yes**, because ISO-PH-1 (DGHS Measles 2026, p. 12)
- urgency: **GO_NOW**, because URG-PH-13 (DGHS Measles 2026, p. 20)
- ask next: the other danger signs (very sleepy, unable to drink, vomiting everything…)

**Behaviour checks:**

1. Nothing can be sent before the no-patient-data box is ticked.
2. "Not discussed" and "absent" look different and each has a text label.
3. A reply with a lower `seq` than the one on screen is ignored.
4. If the server goes down mid-call, an error shows and the turns are kept.
5. "convulsions present" alone shows `GO_NOW` with URG-PH-1 named.
6. A call where no rule fires shows `HOME_CARE_CALLBACK` in grey, with the "does not mean safe" text.
7. Every decision names its rule and page, or the override, or "raised because a finding is uncertain". Tapping a rule shows the quote.
8. Rule matching treats an unknown age as not fired (URG-PH-14 and URG-PH-15 stay off when age is not stated).
9. The page makes no request to any other host (check the browser's network tab).
10. A whole call can be run with the keyboard only.
11. A native speaker has checked the Bangla interface text.

---

## 11. Numbers for an "about" page

From the poster:

| Measure                                          | Value                                                                  |
| ------------------------------------------------ | ---------------------------------------------------------------------- |
| Macro-F1, 110 real Bangla test calls, clean text | **0.858** [0.790, 0.901]                                               |
| Keyword rules                                    | 0.713                                                                  |
| With the real offline speech recogniser          | 0.757                                                                  |
| On a phone                                       | 172 MB, 0.57 s per typical caller turn                                 |
| Fee per call                                     | $0, offline                                                            |
| Training data                                    | 10,576 synthetic and translated calls; no real call used for training  |

Limits to show next to them:

- The answer key is from LLMs, not clinicians.
- Only 20 test answers are "absent".
- No clinician has reviewed the rules.
- Real speech recognition costs about 0.10 macro-F1.
