#!/usr/bin/env bash
# Run fine-tuning jobs on Kaggle's free GPU (2x T4) from a clone of this repo, without a GitHub token:
# the repo's tracked files are uploaded as a PRIVATE Kaggle dataset and a private script kernel runs
# experiments/kaggle_finetune.py with the given job file.
#
# Once: pip install kaggle; `kaggle auth login` (or KAGGLE_API_TOKEN from kaggle.com/settings);
#       phone-verify the Kaggle account (needed for GPU and internet).
# Usage: bash experiments/kaggle_push.sh <kaggle-username> <experiments/kaggle_jobs/X.json> [pilot|full]
#        pilot first (about 20 min, first 2 jobs, 100 steps each): proves the pipeline before a long run.
# Then:  kaggle kernels status <user>/<kernel from the job file>
#        kaggle kernels output <user>/<kernel> -p runs/kaggle-<kernel>
# Uploads tracked files only, uncommitted edits included; .env and other untracked files never go.
# CLI docs: github.com/Kaggle/kaggle-cli/docs. If a call says "Permission ... denied" after a few hours, the
# OAuth login expired: `kaggle auth login --force`.
set -euo pipefail
U=${1:?usage: kaggle_push.sh <kaggle-username> <jobs.json> [pilot|full]}
JOBS=${2:?usage: kaggle_push.sh <kaggle-username> <jobs.json> [pilot|full]}
MODE=${3:-full}
case $MODE in pilot|full) ;; *) echo "mode must be pilot or full" >&2; exit 2;; esac
# cd + pwd: on Git Bash, git prints C:/... but realpath prints /c/...; mixing them breaks --relative-to
ROOT=$(cd "$(git rev-parse --show-toplevel)" && pwd)
# The jobs train on data committed to git: refuse to upload a clone that is behind GitHub (skipped when offline
# or when the branch has no upstream).
if git -C "$ROOT" fetch -q 2>/dev/null && [ "$(git -C "$ROOT" rev-list --count 'HEAD..@{u}' 2>/dev/null || echo 0)" != 0 ]; then
  echo "Your clone is behind GitHub (new data or fixes were pushed). Run 'git pull', then run this command again." >&2
  exit 2
fi
JOBS=$(realpath --relative-to="$ROOT" "$JOBS")
git -C "$ROOT" ls-files --error-unmatch "$JOBS" >/dev/null 2>&1 || { echo "$JOBS must be tracked by git (git add it)" >&2; exit 2; }
KERNEL=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['kernel'])" "$ROOT/$JOBS")
# other kernels whose outputs (model zips) the jobs read via "from"
SOURCES=$(python -c "import json,sys; print(json.dumps(json.load(open(sys.argv[1])).get('sources', [])))" "$ROOT/$JOBS")
# "gpu": false in the job file: a CPU-only machine, which uses no GPU quota
GPU=$(python -c "import json,sys; print(json.dumps(json.load(open(sys.argv[1])).get('gpu', True)))" "$ROOT/$JOBS")
B=$(mktemp -d)
mkdir -p "$B/src" "$B/kernel"
# Folders for kaggle -p as native paths: on Git Bash for Windows the CLI (2.2.5) names its upload-state
# file after the path with only "\" and ":" replaced, so a "C:/..." path breaks it.
w() { if command -v cygpath >/dev/null; then cygpath -w "$1"; else echo "$1"; fi; }
# Tracked files as they are now, uncommitted edits included (stash create makes a commit object
# without touching the branch, index or stash list); untracked files are left out.
REF=$(git -C "$ROOT" stash create)
# Real-call audio and transcripts (data/raw, data/real) never leave the PI's machine: excluded from the upload.
git -C "$ROOT" archive --format=zip -o "$B/src/realtime-triage.zip" "${REF:-HEAD}" -- . ':(exclude)data/raw' ':(exclude)data/real'
# PI decision 2026-12-12: a job file with "real": true adds the de-identified dev-A/dev-B calls (bench fields only;
# no raw text or audio); "real": ["test"] adds the test split, for the one-time final job only to the private snapshot. Only the PI has data/real.
python - "$ROOT/$JOBS" "$ROOT/data/real/calls.jsonl" "$(w "$B/src/realtime-triage.zip")" <<'EOF'
import json, os, subprocess, sys, zipfile
jobs, calls, z = sys.argv[1:]
real = json.load(open(jobs)).get("real")
if real:
    splits = real if isinstance(real, list) else ["dev-A", "dev-B"]  # real-test only from the one-time final job
    keep = ("id", "split", "region", "transcript_source", "turns", "silver", "silver_skip")
    rows = [json.loads(x) for x in open(calls, encoding="utf-8") if x.strip()]
    rows = [{k: r[k] for k in keep} for r in rows if r["split"] in splits]
    with zipfile.ZipFile(z, "a") as f:
        f.writestr("data/real/calls.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        if json.load(open(jobs)).get("local_asr"):  # T24: recogniser text of the same calls (gate G1b, issue #17)
            if set(splits) - {"dev-A", "dev-B"}:
                sys.exit("local_asr is for dev calls only")
            for r in rows:
                raw = subprocess.run(["git", "-C", os.environ["TRIAGE_DATASET_REPO"], "show",
                                      f"origin/main:work/local_asr/{r['id']}.json"], capture_output=True, check=True).stdout
                f.writestr(f"data/real/local_asr/{r['id']}.json",
                           json.dumps({"segments": json.loads(raw)["segments"]}, ensure_ascii=False))
            print(f"added the recogniser text of {len(rows)} calls")
        for name in sorted({j["asr"] for j in json.load(open(jobs))["jobs"] if "asr" in j}):  # T24 (#18): runs/t24/asr/<name>/
            if set(splits) - {"dev-A", "dev-B"}:
                sys.exit("recogniser text is for dev calls only")
            for r in rows:
                f.write(os.path.join(os.path.dirname(calls), "..", "..", "runs", "t24", "asr", name, f"{r['id']}.json"),
                        f"data/real/asr/{name}/{r['id']}.json")
            print(f"added {name}'s text of {len(rows)} calls")
    print(f"added {len(rows)} de-identified {'/'.join(splits)} calls to the private snapshot")
EOF
kaggle datasets init -p "$(w "$B/src")"
python - "$B/src/dataset-metadata.json" "$U" <<'EOF'
import json, sys
p, u = sys.argv[1:]
m = json.load(open(p))
m.update(title="realtime-triage-src", id=f"{u}/realtime-triage-src")
json.dump(m, open(p, "w"))
EOF
if kaggle datasets status "$U/realtime-triage-src" >/dev/null 2>&1; then
  kaggle datasets version -p "$(w "$B/src")" -m "tree ${REF:-$(git -C "$ROOT" rev-parse HEAD)}" -q
else
  kaggle datasets create -p "$(w "$B/src")" -q  # private by default
fi
sleep 30  # right after a new version, status can still report the old one as ready (2026-12-13: kernel got the old snapshot)
until kaggle datasets status "$U/realtime-triage-src" | grep -qi ready; do sleep 15; done

sed -e "s/^MODE = .*/MODE = \"$MODE\"/" -e "s#^JOBFILE = .*#JOBFILE = \"$JOBS\"#" \
  "$ROOT/experiments/kaggle_finetune.py" > "$B/kernel/kaggle_finetune.py"
grep -q "^JOBFILE = \"$JOBS\"" "$B/kernel/kaggle_finetune.py" || { echo "JOBFILE line not found" >&2; exit 1; }
cat > "$B/kernel/kernel-metadata.json" <<EOF
{"id": "$U/$KERNEL", "title": "$KERNEL", "code_file": "kaggle_finetune.py",
 "language": "python", "kernel_type": "script", "is_private": true, "enable_gpu": $GPU,
 "enable_internet": true,$([ "$GPU" = true ] && echo ' "machine_shape": "NvidiaTeslaT4",') "dataset_sources": ["$U/realtime-triage-src"], "kernel_sources": $SOURCES}
EOF
kaggle kernels push -p "$(w "$B/kernel")" $([ "$GPU" = true ] && echo "--accelerator NvidiaTeslaT4")
echo "Running $JOBS ($MODE). Check: kaggle kernels status $U/$KERNEL"
