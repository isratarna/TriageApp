# Kaggle job files

Each file lists fine-tuning jobs for `experiments/kaggle_finetune.py`. Push one with
`bash experiments/kaggle_push.sh <kaggle-username> experiments/kaggle_jobs/<file>.json [pilot|full]`.

```json
{"kernel": "laya-curve", "jobs": [{"name": "curve-n0-s0", "args": "--epochs 2 --seed 0", "bench": ["probe"]}]}
```

- **`kernel`**: the Kaggle kernel name (one per job file).
- **`name`**: becomes `models/<name>` and the bench run names `<name>--<set>`. It must be unique.
- **`args`**: extra `python -m triage finetune` options. Fixed for every job: pretrained Laya multilingual,
  soft cross-entropy (`--rl-weight 0`), `--amp`, batch 8, grad-accum 4.
- **`bench`** (optional): defaults to `probe`, `probe-v1`, `synth-test` and `gen-dev`, each clean and with simulated ASR noise.
- **`run`** (optional): shell commands after the benches, on the same model (`models/<name>`); write results to `runs/bench/<name>--<something>/`.
- **Order:** jobs alternate between the two GPUs in list order.

**Never add `probe-v3` or any real-call data to a job.** Both are frozen or held out (COMPLETION_PLAN rule 5).
