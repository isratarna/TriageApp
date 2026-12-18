#!/usr/bin/env bash
# One like-for-like comparison of every reader (2026-10-04): same cases, same conditions, same seed.
# probe-v3 is the held-out set (frozen, data/bench/FROZEN.sha256); probe (v2) and scripts are development sets.
# Summary table: python experiments/compare_readers.py  ->  docs/MODEL_COMPARISON.md
set -eu
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
READERS="lexical laya laya-smart laya-smart:rotate=0 jev jev-smart"
for SET in probe-v3 probe scripts; do
  $PY -m triage bench --set $SET --conditions clean asr-0.15 --readers $READERS \
      --max-calls 400 --max-cost 0.10 --name compare-$SET
done
