# Limitations and ethics notes

## Limitations

### Design

- **Independence assumption.** The Monte Carlo engine samples findings independently, given the
  readings. Correlated findings (for example cough and runny nose) are not modelled jointly. The
  assumption is stated in `engine.py` and tested; whether it holds clinically is not.
- **Unknown quantities.** A rule condition on an unknown quantity (such as age < X) is treated as
  true with probability 0.5, independently for each condition. In one sample this can make both
  `age < X` and `age >= X` true, which errs toward over-triage.
- **Rash invariant is deliberately not Bayesian.** "No rash" is treated as uninformative for
  isolation, so the VOI of asking about rash can be negative.
- **Danger signs are always asked.** In interactive mode the stopping rule never ends a call while a
  danger sign is unasked. This is a safety choice that adds questions.
- **Decision labels come from the loss matrix.** Labels minimize expected loss under the
  clinician loss matrix, so the matrix fully determines the isolate/urgency thresholds.
- **3-way readings have no "caregiver doesn't know" state.** An asked but unanswered finding stays
  not_discussed. The interactive harness never asks it again, but its uncertainty is not
  distinguished from "never asked".
- **Numbers.** The parser handles durations and counts, with Bangla, Banglish and English number
  words drafted by a non-native speaker. It does not handle relative dates ("since Friday") or
  30-second breath counts.

- **Bangla language layer.** Hand-written cues and negation rules by a non-native speaker. Its
  held-out accuracy on stated findings (0.867 on `probe_v2`) is far below its dev accuracy
  (1.000), the expected over-fitting of rules. It never reads an unmentioned finding as absent
  on the probes, but unknown paraphrases are missed.

### Evaluation

- **Probe sets** are engineer-written by the same author as the lexicon; they measure reading
  of what words say, not clinical truth. Simulated ASR noise overlaps the lexicon's spelling
  folds and favours it.

- **The checklist comparator** is our interpretation of "a fixed guideline-order checklist":
  keyword matching on clinician synonyms, feeding the same rules.
- **McNemar ignores clustering**, since variants of one card are correlated. The cluster
  bootstrap CI is the primary inference.
- **Synthetic data** carries the generator model's biases. The "different family" rule reduces,
  but does not remove, shared-training-data effects.
- **Zero-shot readers.** Laya's own README reports near-chance zero-shot accuracy on typed
  decisions. Jev's docs say non-English accuracy is lower. RQ1 measures this; it cannot be assumed
  away.

### Current status

No results exist.
- **Rules and thresholds:** all clinical rules and thresholds are TODO.
- **Data:** no case cards or dialogues exist.
- **Credentials:** Jev, Anthropic and OpenAI credentials are absent in this environment.
- **What did run:** only the Laya smoke test.

## Ethics notes

- **No real patients.** The system is never used on real patients. Deployment is out of scope.
- **Decision support only.** The model never outputs a diagnosis or disposition; code applies
  clinician-approved rules. Safety invariants cannot be disabled from configuration.
- **Consent.** Role-play participants give written consent (`docs/consent_template.md`, to be
  approved by the ethics board). Actors use case cards only, never their own or anyone's real
  health information.
- **De-identification before any API call.**
  - This is enforced in code.
  - DocTalkBN comes from public broadcasts, but callers may still say names or places; the
    transcripts are de-identified the same way.
  - Remote providers have their own data retention: TypeSafe offers zero data retention (ZDR)
    only on enterprise plans, and Anthropic and OpenAI have their own policies. Real data should
    go only to providers with an agreement the ethics board has approved.
  - Jev currently runs through OpenRouter, so both OpenRouter's and TypeSafe's policies apply.
    OpenRouter's provider preferences document `data_collection: deny` and `zdr: true`. These
    are not set yet: setting them fails the request if no endpoint qualifies. Decide before any
    real data is sent.
- **Ethics approval.** IRB/ERC approval is TODO (PI) before any role-play recording or use of
  DocTalkBN.
- **Honest reporting.**
  - Dev reports are stamped as diagnostics.
  - Failed calls are counted, never dropped.
  - Every under-triaged test call is exported for clinician review.
