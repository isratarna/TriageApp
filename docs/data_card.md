# Data card

**Current contents: none.** No case cards, dialogues, labels or real calls exist yet. Every size
below is 0 until clinicians supply cards and the pipeline is run. This card describes what each
data source will be and how it is handled.

## Sources

| Source | What | How produced | Size now |
|---|---|---|---|
| Case cards | Structured synthetic cases (`data/schemas/case_card.schema.json`): age, sex, day of illness, true findings, true ISOLATE / URGENCY, diagnosis category, difficulty tags | Written and approved by clinicians (`python -m triage card-template`, `validate-cards`) | 0 |
| Synthetic dialogues | Caregiver–health worker calls, 3 variants per card: Bangla script, Banglish, code-mixed | `python -m triage generate` with `gpt-5.5-2026-04-23`, a family not evaluated. Each file records the model, returned version, full prompt, prompt sha256, seed, realism plan and card sha256. | 0 |
| Role-played calls | Actors play caregiver and health worker from case cards, on the phone | Consent: `docs/consent_template.md`. ASR: `python -m triage transcribe`. De-identified by a person before any API call. | 0 |
| DocTalkBN subset | Fever/child-illness calls from the public DocTalkBN corpus ([arXiv 2608.27110](https://arxiv.org/abs/2608.27110), CC BY 4.0; broadcast telemedicine) | Loader not written: the paper does not document the file format and the data is hosted at an anonymous review link. Calls enter as dialogue JSON (`source: doctalkbn`) after de-identification. They have no case card, so they are used for reading metrics (RQ1) only. | 0 |
| TTS→ASR noise condition | Optional in the spec | Not built | 0 |

## Labels

- Two clinicians label every caregiver utterance independently: P, A or blank per finding, plus
  numbers for quantities. Sheets are made with `python -m triage export-labels`.
- Cohen's κ per finding and a disagreement sheet come from `compare-labels`. Adjudicated labels
  become gold (`build-gold`), written to `data/gold/`.
- Labels describe what was actually said, not what the card says.

## Splits

- Assigned by case card, never by dialogue, so the language variants of one case never cross
  splits (`python -m triage split`).
- Stratified by diagnosis category; fractions and seed are in `configs/analysis.yaml`.
- Real calls without a card are keyed by dialogue id.
- The test split is hashed and locked (`lock-test`) before any tuning. Temperature fitting refuses
  to run without the lock, and dev runs refuse the test split.

## Languages

Bangla (Bengali script), romanized Bangla (Banglish), and Bangla–English code-mixing, including
regional dialect features when a card is tagged `dialect`.

## Privacy (protocol rule 8)

- The card schema allows no fields beyond those listed, so no names, phone numbers or addresses.
- Real dialogues must carry `deidentified: true` and `deidentified_by` before any remote API call.
  The harness refuses otherwise; local Laya and ASR are not remote.
- Raw audio and not-yet-de-identified transcripts live in `data/real/`, which is git-ignored.

## Known limitations

- Synthetic calls reflect the generator model's idea of Bangla caregiver speech. Their realism is
  instructed, not measured.
- Clinician-written cards cover the cases clinicians think of, not the real case mix. Base rates
  in `rules.yaml` should come from surveillance data, not from the card mix.
- DocTalkBN is broadcast telemedicine, not community phone triage. Its callers are mostly adults
  talking to doctors on air.
- The number lexicon (`configs/lexicon.yaml`) was drafted by a non-native speaker and is pending
  review.
