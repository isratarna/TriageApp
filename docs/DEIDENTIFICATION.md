# De-identification protocol for the real call-in transcripts

**Status:** in force since 2026-12-11. **Owner:** the PI. **Code:** `src/triage/deid.py` (tests: `tests/test_deid.py`),
`experiments/prepare_real.py` (local steps), `experiments/real_remote.py` (remote steps).

## 1. Why

The evaluation set is 354 phone-in segments from public Bangladeshi and Indian Bengali TV and radio health
shows. They were broadcast publicly, but callers often say their name, the patient's name and where they live.
They describe a sick family member, which is health information. We treat every transcript as personal health
data. A caller must not be identifiable from anything this project stores, sends or publishes.

## 2. Principles

1. **The raw source stays where it is.** The original transcripts and audio stay in the separate dataset
   repository on the PI's machine. This repository receives only de-identified text, in `data/real/`.
   That folder is excluded from git (`.gitignore`). PI decision 2026-12-12 (the calls come from public YouTube channels): its de-identified calls may be benched on Kaggle from the PI's account, in a private dataset (`experiments/kaggle_push.sh`, job files with `"real": true`).
2. **Local first.** Layers 1–4 below run on the PI's machine. No text is sent anywhere before they have run.
3. **Paid services only.** De-identified text may go to one remote service: Azure OpenAI, paid from the PI's
   Azure for Students credit. It never goes to a free tier, including the project's free Gemini key, and never
   to any other provider.
4. **Models point, code replaces.** A model may say which strings look like identifiers. Code checks that each
   string occurs verbatim, and replaces it on the PI's machine. No model ever rewrites a transcript.
5. **Evidence is protected.** No layer may replace a word of the symptom lexicon (`configs/bangla.yaml`
   cues), a time or duration word, or a word containing a digit outside a phone number. De-identification
   therefore cannot remove what the readers are scored on.
6. **Nothing removed is stored.** The project keeps only counts per layer and type. The removed strings
   themselves are never written to a file.
7. **Deterministic.** The local layers give byte-identical output on every run (checked by hash, 2026-12-11).
   Remote answers are cached with their request, so a rerun replays them.

## 3. What is removed

| Identifier | Examples | Placeholder |
|---|---|---|
| Any person's name: caller, patient, relative, host, doctor | names, surnames, nicknames | `[নাম]` |
| Any place smaller than a country | district, town, area, road, village, hospital or clinic | `[স্থান]` |
| Phone numbers | runs of 8 or more digits | `[ফোন]` |
| Any other detail that identifies a person | flagged by the name-finder | `[পরিচয়]` |

These are kept: country or region (BD or Kolkata, as metadata), channel (used only for the split, never sent
anywhere), age, sex, relation to the patient, symptoms, durations and the disease category.

## 4. Layers

| # | Layer | Where | What it does | Replacements (354 calls, 2026-12-11) |
|---|---|---|---|---|
| 1 | Fields | local | Drops the caller-name, caller-location, link, video id and title, upload-date and timestamp fields | all records |
| 2 | Metadata | local | Replaces the Bangla-script words of the record's own name and location fields, at every mention | 315 person, 203 place |
| 3 | Rules | local | Replaces self-introductions where they occur: "আমার নাম X", "<place> থেকে <name> বলছি", "আমি <name> বলছি"; digit runs | 100 person, 204 place, 1 phone |
| 4 | Spread | local | Names from the two precise rules are replaced at every mention in the call, such as the host repeating the caller's name | 28 person |
| 5 | Name-finder | Azure, paid | gpt-4.1-mini lists identifiers left in the layer-4 text; each one is checked to occur verbatim and to contain no protected word, then replaced locally | 65 person, 88 place, 7 other |
| 6 | Human | local | The PI checks every hand-labelled test call; the labelling sheet has a column for identifiers left over | pending |

**Rules review.** On 2026-12-11 we listed the 70 words that layers 2–4 removed most often. Nearly all were names
and places. Six ordinary words had been caught: কথা, বলুন, হুম, উত্তর, পূর্ব, ফ্রি. They were added to the
never-replace list before the remote steps ran.

## 5. After de-identification: turn splitting

Readers need doctor (HW) and caller (CG) turns, but most transcripts do not mark speakers. gpt-4.1-mini on Azure
places turn boundaries and speaker tags on the fully de-identified text. Code then checks the result: joined
together, the turns must equal the input once whitespace and `>>` marks are removed. If the text changed in any
way, the call is excluded and listed.

- On 2026-12-11, 344 of 354 calls passed this check; 10 were excluded.
- By split: dev-A 119, dev-B 115, test 110.

Speaker tags are not checked automatically. The PI corrects them on the hand-labelled test calls.

## 6. Where each artifact lives

| Artifact | Location | In git | On Kaggle | Sent to Azure |
|---|---|---|---|---|
| Original transcripts, audio, metadata | dataset repository, PI's machine | that repository only | no | no |
| De-identified calls, turns, labels | `data/real/` | no | no | de-identified text only |
| Remote requests and answers (cache, logs) | `cache/`, `logs/` | no | no | n/a |
| Counts per layer, the code, this protocol | this repository | yes | yes | no |

## 7. Residual risk

- **Inflected or misspelt places and names.** For example, an area name with a case ending such as "আজিমপুরে"
  can escape the rules. The name-finder catches many of these, but not provably all.
- **Indirect details.** An occupation together with a small place could still point to someone. These are not
  systematically removed.
- **Voice.** Audio is never sent to a remote service. Local speech recognition (Bhatiyali) runs on the PI's
  machine only.
- **Public origin.** The segments are public broadcasts, so a determined person could find the source video
  from the content. De-identification lowers what this project adds to that risk. It does not remove it.

## 8. Incident log

**2026-12-11: identifiers sent to Azure before the full protocol existed.**
- **What happened.** A first version of the local rules ran without layers 4–5. It matched names only from
  Bangla-script metadata, but 62 records had the name, and 88 the place, only in Latin letters. Its
  self-introduction rule also missed a name placed between "থেকে" and "বলছি". The 354 transcripts were then
  sent to gpt-4.1-mini on the PI's paid Azure deployment for turn splitting. The PI found the problem in a
  sample, and the work stopped.
- **Calls affected.** At least 97 of the 354 calls still held a name or place that only the later layers 4–5
  caught.
- **Exposure.** The text went only to the PI's paid Azure OpenAI deployment, never to a free tier or another
  provider, and the source segments are public broadcasts.
- **Actions.**
  - Built layers 2–6 as above, with the evidence protection and the rules review.
  - Re-ran the whole pipeline from the raw source.
  - Repeated the turn split on the fully de-identified text.
  - The first run's turn splits are not used anywhere.
  - Recorded this entry.

## 9. Text for the paper

> Real call-in transcripts were de-identified before any remote processing. Six layers were applied:
> 1. removal of metadata fields;
> 2. replacement of the caller's recorded name and location;
> 3. pattern rules for self-introductions and phone numbers;
> 4. propagation of detected names to every mention within a call;
> 5. a model-assisted pass, in which an LLM listed candidate identifiers and code replaced only strings that
>    occur verbatim;
> 6. a manual check of every hand-labelled test call.
>
> Symptom vocabulary, durations and numbers were protected from replacement, so de-identification could not
> remove clinical evidence. Only de-identified text was sent to a paid, non-training API tier. Audio never left
> the local machine, and removed strings were never stored. One early processing step sent partially
> de-identified text to the same paid API; this is documented in the project's incident log.
>
> *(The "non-training" wording needs a citation to Microsoft's Azure OpenAI data-privacy terms before
> submission.)*
