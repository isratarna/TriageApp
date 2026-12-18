# Fine-tuning Laya for Bangla fever-rash reading

This runbook fine-tunes the pretrained **Laya multilingual** checkpoint (mmBERT-base, 322M
parameters) on this project's synthetic Bangla calls, calibrates it, and evaluates it on data it
never saw. It needs one download of the checkpoint from Hugging Face (about 1.3 GB, cached
afterwards); everything after that runs locally.

> The Laya pip package contains only code. The weights come from
> `huggingface.co/convaiinnovations/laya` on first use and are cached in
> `~/.cache/huggingface`. If you already ran Laya on your machine, they are there.

## 1. Install

```
pip install -e ".[train,live]"          # torch, transformers, tokenizers, laya 0.3.11
```

GPU: install the CUDA build of torch first (pytorch.org). Apple Silicon: the default torch
build uses MPS. CPU works but is slow for the 322M model (see the time table).

## 2. Data

```
python -m triage synth                  # data/synth/{train,dev,test}.jsonl + manifest.json
```

6,000 train, 600 dev and 1,200 test calls in Bangla, Banglish, code-mixed and speech-
recognition-noised Bangla, with labels by construction. About 30% of every phrase list is
held out of training and used only in the test split. `manifest.json` records the grammar hash
and a leakage check (share of test caregiver lines that also appear in train, about 3%).

## 3. Train

```
python -m triage finetune --base convaiinnovations/laya --subfolder multilingual \
    --out models/laya-ml-bn-v1 --epochs 3 --batch 8 --grad-accum 4
```

- If the checkpoint is already on disk: `--base /path/to/laya/multilingual`.
- `--rl-weight 0` trains with cross-entropy only (ablation of Laya's RLCD term).
- `--smart-share` sets how many calls use the smart-reader format (default 0.5).
- `--half` stores fp16 weights (GPU serving; halves the file).

What happens: items in both reader formats with randomized option order; cross-entropy plus
Laya's proper-scoring RLCD term; the epoch with the lowest dev NLL is kept; one choice
temperature is fitted on dev; the model is exported with `training_manifest.json` (data and
grammar hashes, git commit, versions, every epoch's metrics, weights sha256) and `MODEL_CARD.md`.

| Hardware | Approx. time for 3 epochs (~32k items) |
|---|---|
| 1× T4 / L4 GPU (Kaggle, Colab) | 1–2 h |
| Apple M-series (MPS) | 3–5 h |
| 4-core CPU | a day or more; use `--train-limit` to test first |

Kaggle or Colab: clone the repo, `pip install -e ".[train]"`, run the two commands above, and
download `models/laya-ml-bn-v1/`.

## 4. Evaluate (never on training data)

```
python -m triage bench --checkpoint models/laya-ml-bn-v1 \
    --readers lexical laya laya-smart laya-ft laya-ft-smart --set synth-test --conditions clean asr-0.15
python -m triage bench --checkpoint models/laya-ml-bn-v1 \
    --readers lexical laya-ft laya-ft-smart --set probe          # hand-written held-out probe v2
```

The report has accuracy and macro-F1 with case-cluster bootstrap CIs, accuracy on stated
findings, ECE, Brier, false-absent and missed-present rates, by language variant and case type,
plus reliability diagrams and a LaTeX table.

Fit the smart reader's fusion weight for the new model on dev data, not test:

```
python -m triage bench --checkpoint models/laya-ml-bn-v1 --readers lexical laya-ft --set synth-dev --fit
```

and put the weight in `configs/bangla.yaml` (`fusion_weight_model: laya-ft`).

## 5. Serve

```
python -m triage live --laya-checkpoint models/laya-ml-bn-v1 --open
```

The Laya readers then use the fine-tuned model; the page shows its name and weights hash. The
adapter refuses to load a checkpoint whose weights do not match its `training_manifest.json`.

## 6. Reporting checklist

- Report the base checkpoint (repo, subfolder, revision), the grammar sha256, the train file
  sha256, the seed, and the weights sha256 from `training_manifest.json`.
- Report synth-test (held-out phrasings) and probe v2 (independent, hand-written) separately.
  Synthetic data from one grammar flatters any model trained on it; the probe is the honest
  generalization number, and native-speaker probes are still needed.
- Keep the 4 hard-coded safety invariants and the "model reads, code decides" split: a
  fine-tuned reader still never outputs a decision.
