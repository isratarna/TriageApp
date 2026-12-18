#!/usr/bin/env bash
# Held-out speech test on probe v3 (frozen 2026-10-04, data/bench/FROZEN.sha256):
#   Gemini TTS -> Groq Whisper (per line) and Gemini Transcribe (per block) -> every reader.
# Free-tier quotas (TTS 10/day/model, Gemini Transcribe 25/day) reset at midnight Pacific; this
# retries every 10 minutes (up to 10 h) and resumes from the cache, so it can simply be left running.
# Usage (repository root, Git Bash):  bash experiments/heldout_asr_probe_v3.sh
set -u
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
VOICE=gemini-2.5-flash-preview-tts:Kore
retry() { for i in $(seq 1 60); do "$@" && return 0; echo "attempt $i failed; retrying in 10 min"; sleep 600; done; return 1; }

retry $PY -m triage asr-roundtrip --set probe-v3 --batch 5 --voices $VOICE \
      --engines groq-whisper-v3 groq-whisper-v3-turbo --name heldout-probe-v3 || exit 1
retry $PY -m triage asr-roundtrip --set probe-v3 --batch 5 --voices $VOICE \
      --engines gemini-transcribe --bias on --name heldout-probe-v3-gemini || echo "Gemini part skipped"

CONDS="clean"
for e in groq-whisper-v3:clean:off groq-whisper-v3:phone:off groq-whisper-v3:clean:on groq-whisper-v3-turbo:clean:off; do
  CONDS="$CONDS asr-run:heldout-probe-v3:$e"
done
[ -f runs/asr/heldout-probe-v3-gemini/transcripts.jsonl ] && CONDS="$CONDS asr-run:heldout-probe-v3-gemini:gemini-transcribe:clean:on asr-run:heldout-probe-v3-gemini:gemini-transcribe:phone:on"
$PY -m triage bench --set probe-v3 --conditions $CONDS --max-calls 600 --max-cost 0.10 \
    --readers lexical lexical:repair=0 "laya-smart:rotate=0" "laya-smart:rotate=0,repair=0" jev jev-smart \
    --name heldout-probe-v3-asr
