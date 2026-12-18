# Metric definitions

Every metric reported by `python -m triage run` is defined here. Each definition matches its
implementation in `src/triage/evaluate.py` (and `experiment.py` for grouping); tests with
hand-computed answers are in `tests/test_evaluate.py`.

## Units of analysis

| Unit | What it is |
|---|---|
| **Reading** | One model answer for one choice3 finding after one caregiver utterance, a probability over present / absent / not_discussed |
| **Call** | One (system, dialogue) pair |
| **Cluster** | The case card the dialogue was generated from. For real calls without a card, the dialogue itself. |

All confidence intervals are 95% percentile intervals from a bootstrap that resamples clusters with
replacement (`bootstrap_replicates` in `configs/analysis.yaml`, fixed seed). This keeps the language
variants of one case together, the same way the splits do.

## RQ1: reading findings

**Gold label of a reading.** Two clinicians label each caregiver utterance independently: P, A, or
blank for "not said here". Disagreements are adjudicated. The gold label of a reading is the
latest labelled statement inside the window of turns the reader saw; if there is none, it is
`not_discussed`. This is the same "latest explicit statement wins" rule the state manager uses.

| Metric | Definition |
|---|---|
| Accuracy | Share of readings whose most probable state equals the gold label |
| Macro-F1 | Mean over the three states of F1 = 2TP / (2TP + FP + FN). A state that appears in neither gold nor predictions is left out. |
| Confusion matrix | 3×3 counts; rows are gold, columns are predicted, in order present / absent / not_discussed |
| ECE (15 bins) | Σ over 15 equal-width confidence bins on [0, 1] of (n_bin / n) · \|accuracy_bin − mean confidence_bin\|. Confidence is the top-state probability. |
| Adaptive ECE (15 bins) | The same sum over 15 equal-mass bins, with edges at confidence quantiles. Tied confidences share a bin. |
| Brier score | Mean over readings of Σ_k (p_k − 1[gold = k])², over the three states |
| Reliability diagram | Mean confidence against accuracy for each non-empty equal-width bin |
| Temperature scaling | p_T = softmax(log p / T). T minimizes the negative log-likelihood on calibration-split readings only (bounded search on [0.05, 20]). Metrics after scaling exclude calibration-split readings. |

Kappa: Cohen's κ per finding over caregiver utterances, with categories P / A / blank. κ is
undefined (reported as none) when chance agreement is 1, for example when both raters left every
row blank.

## RQ2: decisions

The decision of a call is the one after its last caregiver utterance. If that call failed, the
call has no decision and counts as not flagged.

| Metric | Definition |
|---|---|
| **Under-triage (primary)** | Among calls whose card says GO_NOW, the share not decided GO_NOW |
| Over-triage | Among calls whose card is not GO_NOW, the share decided at a higher urgency than the card |
| Isolation sensitivity | Among calls with card ISOLATE = yes, the share decided ISOLATE = yes |
| Isolation specificity | Among calls with card ISOLATE = no, the share decided ISOLATE = no |
| Escalation rate | Share of calls in which ESCALATE_TO_CLINICIAN was raised at any point |
| No-decision rate | Share of calls whose final model call failed |
| Selective under-triage at rate r | The ⌈r·n⌉ calls with the lowest confidence in their urgency label, P(decided level), go to a clinician. The metric is the number of true-GO_NOW calls that are neither decided GO_NOW nor escalated, divided by all true-GO_NOW calls. |
| GO_NOW sensitivity at rate r | 1 − selective under-triage at r |
| Risk–coverage curve | Calls sorted by confidence, highest first. At coverage k/n, risk = (under-triaged calls among the k covered) / k. |

**Paired comparisons** (reference pipeline against each other system) are run on the calls both
systems made, at each escalation rate:
- McNemar's exact test: a two-sided binomial test on the discordant pairs, at the call level.
- The difference in selective under-triage rates (reference minus comparator), with a
  cluster-bootstrap CI.
- Holm's step-down adjustment across the whole family (systems × escalation rates).

McNemar treats calls as independent. The variants of one card are not independent, so the
clustered bootstrap CI of the difference is the primary inference; McNemar is reported as the
spec requires.

## Timing (RQ2, RQ3)

| Metric | Definition |
|---|---|
| Time to flag (utterances) | For a true-GO_NOW call: the index of the first caregiver utterance (1-based) from which the decision is GO_NOW and stays GO_NOW to the end. The same applies to ISOLATE for true-ISOLATE calls. It is averaged over calls where the flag is reached and held. Calls never flagged are counted in under-triage instead. |
| Time to flag (seconds) | The same, using the turn's timestamp `t` (seconds from call start). Only available for calls with timestamps: real calls, and ASR output. |
| Questions to decision (RQ3) | The number of questions the system asked before the stopping rule (or `max_questions`) ended the simulated call |

## Engineering

| Metric | Definition |
|---|---|
| Latency p50/p95 | Client wall-clock time around each model call (network plus inference), measured when the call was first made. Each unique call (input hash) is counted once. One-off model loading is excluded. |
| Code time p50/p95 | Time per caregiver turn for rules, Monte Carlo, escalation and VOI, measured on turns whose model calls were all served from cache |
| Cost per 1,000 calls | 1000 × the mean recorded cost per unique call. Prices: Jev $0.042 per million input tokens (docs.typesafe.ai "Models"); Claude from the published model table; Laya is local, $0. It is none if any call has an unknown price. |
| Context-limit failures | Unique calls whose state exceeded the reader's state budget. For Laya this is max_len − head_max_len tokens, so the state was truncated. |
| Failed turns | Caregiver turns where the system call raised an error. The error is recorded in the trace. |

## Sample size

The number of true-GO_NOW calls needed for a 95% CI half-width d on an under-triage rate near p is

n = z²·p(1−p)/d² × DEFF, where DEFF = 1 + (m − 1)·ICC

m is the number of dialogues per card. All inputs are set in `configs/analysis.yaml`.

## Subgroups

Under-triage with a cluster-bootstrap CI is reported for each:
- language variant
- diagnosis category
- difficulty tag (a call counts in every tag it has)
- age band (edges in `configs/analysis.yaml`)

Reading metrics are also reported by variant, finding and source (synthetic, role-play,
DocTalkBN).
