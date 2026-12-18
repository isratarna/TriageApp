# laya-tiny-bn-v1

Fine-tuned typed-decision reader for Bangla / Banglish / code-mixed fever-rash phone calls.
**Research use only. Not a medical device. Never use with real patients.**

| | |
|---|---|
| Base | `tiny (Laya architecture, random init, trained from scratch)` |
| Architecture | Laya DecisionModel (laya 0.3.11) |
| Training data | Synthetic calls from `data/synth/grammar_v1.yaml` (sha256 3b1f1272ba8c), train split only |
| Calibration | One temperature for choice questions fitted on the dev split: 1.023 |
| Selected epoch | best dev NLL: 10 |
| Dev (calibrated) | NLL 0.5283, accuracy 0.7667 |
| Weights sha256 | `fedb54f41b4ff6fa46fb7e93bc0329e0a5d712d586a1e2c0447a85a115145cb0` |

Limits: trained only on engineer-written synthetic calls (no native-speaker or clinician data);
evaluate on the held-out synthetic test split and the hand-written probes with
`python -m triage bench --readers laya-ft laya-ft-smart --checkpoint <this dir>`; never on data
used here. Last epoch: {"epoch": 10, "train_loss": 0.5692821642956337, "dev_nll": 0.5284461537550342, "dev_accuracy": 0.7666874610106051, "dev_n": 3206, "seconds": 400.6}.
