# Fever–rash triage: a call co-pilot for health workers

A web app that helps a health worker during a phone call about a child with fever or rash, in Bangla. While the
health worker (HW) and the caregiver (CG) talk, the app writes down the conversation. It then shows which
symptoms and danger signs have come up, what to do (go to a facility now, within 24 hours, or care at home with a
follow-up call), and which question to ask next.

**Research prototype. Not for use with real patients. No clinician has reviewed the rules yet.**

## What you can do with it

1. **Real calls.** Play recorded call-in calls from the
   [Bengali patient calls dataset](https://github.com/Aalvee-Aarham/bengali-patient-calls-dataset). The calls are
   grouped by region (Bangladesh, Kolkata) and illness (dengue, measles, seasonal fever, other fever) and ranked
   best first. Calls with a good back-and-forth (the host asks age, how many days of fever, and so on) come first.
   As the audio plays, each line appears on the HW or CG side and the result updates.
2. **Type.** Type the conversation yourself, as the health worker or the caregiver.
3. **Speak.** Talk into the microphone as either side. Each pause ends a turn.
4. **Two-person call.** One laptop calls another through the app, one person as HW and one as CG. Both people hear
   each other, and both screens show the same conversation and result. This works on the same Wi-Fi for now.

## How it decides

- A reading model reads the conversation and reports, for each of 23 findings (fever, rash, cough, danger signs,
  dengue warning signs and others), whether the caregiver said it is **present**, **absent** or **not discussed**.
- Four numbers (age, days of fever, vaccine doses, breathing rate) are worked out by code from the words said, not
  by the model.
- Fixed rules in `configs/rules.yaml` make every decision. Any danger sign reported present means "go now", whatever
  else was said. The screen names the rule and guideline page behind each decision.
- The next question is the one that would change the decision most. Danger signs are always asked about first.

## Run it

Needs Python 3.11 or newer.

```
python -m venv .venv
.venv\Scripts\activate                    # Windows; elsewhere: source .venv/bin/activate
pip install -r requirements.lock
pip install -e ".[live,dev]"
```

Ask the team for the `.env` file and put it in the project folder. It is never committed. It holds:

- the API keys for speech-to-text and for the reading model;
- `DEMO_CALLS_DIR`: the `calls` folder of the dataset repository, read by the two real-call scripts;
- optionally `TRIAGE_DAILY_CAP_USD`: the most the reading model may cost in a day (default 1 USD).

For the real-call mode, make the cleaned calls once (needs ffmpeg). The app never plays the originals, because callers
say their name and home town in them:

```
python scripts/cut_identity.py
```

Start the app and open http://127.0.0.1:8600 in Chrome or Edge:

```
python -m triage live --port 8600
```

### Two-person call on two laptops

Laptop A starts the server with `--lan`:

```
python -m triage live --port 8600 --lan
```

It prints an `https://` address for laptop B. Laptop B must be on the same Wi-Fi.

- The browser warns about the certificate once. Accept it: the app makes its own certificate, and the microphone
  only works over HTTPS.
- If Windows asks, allow Python on private networks.
- On laptop A, create a room and read out the 4-digit code. On laptop B, join with that code and pick the other role.
- Wear headphones, so each microphone hears only its own speaker.

## Put it online (Render, free)

`render.yaml` describes the service and `Dockerfile` builds it. In the [Render dashboard](https://dashboard.render.com),
choose **New > Blueprint**, pick this repository and fill in the three API keys. Render makes up the password: copy
`TRIAGE_PASSWORD` from the service's **Environment** page. The browser asks for it once; any user name works.

- The free service sleeps after 15 quiet minutes. The next visit takes about a minute to open.
- "Real calls" plays small copies of the cleaned calls from `data/calls_web`. After `cut_identity.py` has cut more,
  run `python scripts/web_calls.py` and commit that folder. The originals never go online.
- Every restart, including waking from sleep, forgets the day's spending, so `TRIAGE_DAILY_CAP_USD` is not a firm limit
  there. Set a credit limit on the OpenRouter key itself.
- A two-person call still needs both laptops on one Wi-Fi.

## Project layout

| Path | What it is |
|---|---|
| `src/triage/live.py` | The web server: page, API, real-call library, call rooms, spending cap |
| `src/triage/speech.py` | Speech-to-text, with an automatic backup when the main service is slow or fails |
| `web/` | The page (React). Its build in `src/triage/live_static/hw/` is committed, so running the app needs no Node |
| `src/triage/live_static/hw-core.js`, `hw-text.js` | Page logic and all page text (English and Bangla) |
| `configs/` | Findings, decision rules, Bangla word lists, practice scripts |
| `scripts/label_demo_calls.py` | Labels each line of the real calls as HW or CG and ranks the calls. Writes `demo_labels.jsonl` in the dataset's `calls` folder |
| `scripts/cut_identity.py` | Cuts callers' names and places out of the real calls, audio and transcript, using the reviewed list in `data/call_cuts.json`. Writes `data/real/calls` (git-ignored) |
| `scripts/web_calls.py` | Makes the small copies of the cleaned calls that the online app plays (`data/calls_web`) |
| `webapp_spec.md` | Full description of the screens and the API |
| `tests/` | Python and JavaScript tests |

Other folders (`experiments/`, `research_notes/`, `docs/`, `data/`) hold earlier research work and are not needed to
run the app.

## Tests

```
python -m unittest discover -s tests
node --test tests/js/core.test.mjs tests/js/hw.test.mjs tests/js/speech.test.mjs
```

The tests need no network and cost nothing.

## Changing the page

```
cd web
npm install
npm run dev      # live reload; forwards /api to the server on port 8600
npm run build    # writes src/triage/live_static/hw/; commit it
```

## Limits

- The rules, findings and Bangla word lists are drafts. All are pending review by a clinician.
- Speech-to-text and the reading model are online services, so the conversation text leaves the computer. Use
  recorded or role-played calls only.
- The two-person call works on one Wi-Fi network. Over the internet it would also need a relay server.
