"""Run a Kaggle job file (experiments/kaggle_jobs/*.json) on Modal instead: one A10G per job, all jobs at once.
Same snapshot as kaggle_push.sh (tracked files incl. uncommitted edits; data/raw and data/real excluded; with "real": true the
de-identified dev-A/dev-B calls, bench fields only; PI ok for Modal 2026-12-15) and the same kaggle_finetune.py, unchanged.
    JOBS=experiments/kaggle_jobs/t5b_bert.json .venv/Scripts/modal run experiments/modal_finetune.py
Results: runs/modal-<kernel>/<job>/results.zip (bench dirs, manifests, logs); model zips stay in Modal volume "realtime-triage-models", folder <kernel>.
"""
import json
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
SNAP = Path(tempfile.gettempdir()) / "realtime-triage-modal.zip"
GPU = "A10G"
JOBS = os.environ.get("JOBS", "")

def snapshot(jobfile):
    """kaggle_push.sh's snapshot, in Python."""
    ref = subprocess.run(["git", "stash", "create"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or "HEAD"
    subprocess.run(["git", "archive", "--format=zip", "-o", str(SNAP), ref, "--", ".", ":(exclude)data/raw",
                    ":(exclude)data/real"], cwd=ROOT, check=True)
    real = json.loads((ROOT / jobfile).read_text(encoding="utf-8")).get("real")
    if real:
        splits = real if isinstance(real, list) else ["dev-A", "dev-B"]
        keep = ("id", "split", "region", "transcript_source", "turns", "silver", "silver_skip")
        rows = [json.loads(x) for x in open(ROOT / "data/real/calls.jsonl", encoding="utf-8") if x.strip()]
        rows = [{k: r[k] for k in keep} for r in rows if r["split"] in splits]
        with zipfile.ZipFile(SNAP, "a") as f:
            f.writestr("data/real/calls.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"added {len(rows)} de-identified {'/'.join(splits)} calls to the snapshot")


if modal.is_local():  # the image below uploads the snapshot, so build it first
    snapshot(JOBS)
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
         .pip_install("laya==0.3.11", "torch>=2.12", "transformers>=5.17", "tokenizers>=0.23", "safetensors>=0.8",
                      "huggingface_hub>=1.27", "PyYAML==6.0.3", "jsonschema==4.26.0", "numpy==2.4.6", "scipy==1.18.0",
                      "matplotlib==3.11.0", "git+https://github.com/csebuetnlp/normalizer")
         .add_local_file(ROOT / "experiments/kaggle_finetune.py", "/app/kaggle_finetune.py")
         .add_local_file(SNAP, "/kaggle/input/realtime-triage-src/realtime-triage.zip"))
app = modal.App("realtime-triage-jobs", image=image)
vol = modal.Volume.from_name("realtime-triage-models", create_if_missing=True)


@app.function(gpu=GPU, timeout=6 * 3600, volumes={"/models": vol})
def run_job(spec, kernel):
    import os, shutil
    os.makedirs("/kaggle/working", exist_ok=True)
    json.dump(spec, open("/tmp/job.json", "w"))
    src = open("/app/kaggle_finetune.py").read().replace('JOBFILE = "experiments/kaggle_jobs/example.json"',
                                                          'JOBFILE = "/tmp/job.json"')
    assert 'JOBFILE = "/tmp/job.json"' in src
    exec(compile(src, "kaggle_finetune.py", "exec"), {"__name__": "__main__"})
    name = spec["jobs"][0]["name"]
    os.makedirs(f"/models/{kernel}", exist_ok=True)
    if os.path.exists(f"/kaggle/working/{name}.zip"):
        shutil.copy(f"/kaggle/working/{name}.zip", f"/models/{kernel}/{name}.zip")
        vol.commit()
    return open("/kaggle/working/results.zip", "rb").read()


@app.local_entrypoint()
def main():
    spec = json.loads((ROOT / JOBS).read_text(encoding="utf-8"))
    kernel = spec["kernel"]
    out = ROOT / f"runs/modal-{kernel}"
    args = [({**spec, "jobs": [j]}, kernel) for j in spec["jobs"]]
    for (s, _), data in zip(args, run_job.starmap(args, return_exceptions=True)):
        name = s["jobs"][0]["name"]
        if isinstance(data, Exception):
            print("FAILED", name, repr(data)[:300])
            continue
        (out / name).mkdir(parents=True, exist_ok=True)
        (out / name / "results.zip").write_bytes(data)
        print("done", name)

