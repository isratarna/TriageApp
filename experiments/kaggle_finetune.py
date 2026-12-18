"""Run a list of Laya fine-tuning jobs on Kaggle's 2x T4, one worker per GPU, then bench each model on
development sets only. The jobs come from a JSON file in experiments/kaggle_jobs/ (see its README).

Push from a clone of the repo: `bash experiments/kaggle_push.sh <kaggle-username> experiments/kaggle_jobs/<file>.json [pilot|full]`
(kaggle_push.sh rewrites the JOBFILE and MODE lines below). Setup proven in the P5.1 run (kaggle_p51_finetune.py):
repo snapshot as a private dataset, torchvision/torchaudio removed, TRIAGE_LAYA_DEVICE per worker.
Held-out sets (probe-v3, real-test) only in the one-time final job (PI decision 2026-12-12); never for tuning.
Real calls: the de-identified calls are benched here only from a job file with "real" set, pushed from the PI's
account (kaggle_push.sh adds them to the private snapshot).
"""
import glob
import json
import os
import shutil
import subprocess

JOBFILE = "experiments/kaggle_jobs/example.json"
MODE = "full"
PILOT = MODE == "pilot"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("out")
WORK = "/tmp/rt" if OUT == "/kaggle/working" else os.path.join(OUT, "rt")
BASE = "--base convaiinnovations/laya --subfolder multilingual --rl-weight 0 --amp --batch 8 --grad-accum 4"
DEFAULT_BENCH = ["probe", "probe-v1", "synth-test", "gen-dev"]


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


snap = glob.glob("/kaggle/input/**/realtime-triage.zip", recursive=True)
tree = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/pyproject.toml", recursive=True)
        if os.path.isdir(os.path.join(os.path.dirname(p), "src", "triage"))]
if not os.path.isdir(WORK):
    if snap:
        shutil.unpack_archive(snap[0], WORK)
    elif tree:
        shutil.copytree(tree[0], WORK)
    else:
        raise SystemExit("repo snapshot not found under /kaggle/input (push with experiments/kaggle_push.sh)")
os.chdir(WORK)
spec = json.load(open(JOBFILE))
sh('pip install -q -e ".[train]"')
sh("pip uninstall -q -y torchvision torchaudio || true")
if any(j.get("kind") == "bert" for j in spec["jobs"]):  # BanglaBERT's own text normalizer (T5b)
    sh("pip install -q git+https://github.com/csebuetnlp/normalizer && pip show normalizer | head -2")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv" + ("" if spec.get("gpu", True) else " || true"))
import torch  # noqa: E402  (after the install)
n_gpu = max(1, torch.cuda.device_count())
jobs = spec["jobs"][:2] if PILOT else spec["jobs"]


def job(j):
    """Train one job (or unzip a trained model named by "from"), then bench it on the same GPU."""
    out = f"models/{j['name']}"
    if "from" in j:  # a model zip from another kernel's output, attached via the job file's "sources"
        z = glob.glob(f"/kaggle/input/**/{j['from']}", recursive=True)
        d = glob.glob(f"/kaggle/input/**/{j['from'][:-4]}/model.safetensors", recursive=True)  # if Kaggle unzipped it
        cmds = [f"python -c \"import shutil; shutil.unpack_archive('{z[0]}', '{out}')\"" if z else
                f"mkdir -p models && ln -s {os.path.dirname(d[0])} {out}" if d else f"echo 'missing {j['from']}' && false"]
    else:
        train = "bert-train" if j.get("kind") == "bert" else f"finetune {BASE}"  # bert: T5b plain-encoder baseline
        cmds = [f"python -m triage {train} --out {out} {j['args']}" + (" --max-steps 100" if PILOT else "")]
    dev = ""
    if "device" in j:  # e.g. "cpu": time the reader on the machine's CPU instead of the T4
        dev = f"TRIAGE_LAYA_DEVICE={j['device']} "
        cmds.append("lscpu | grep -i 'model name' ; nproc")
    if "asr" in j:  # T24: another recogniser's text for the local-asr condition (kaggle_push.sh adds it)
        dev += f"TRIAGE_ASR_DIR=data/real/asr/{j['asr']} "
    for s in (["probe"] if PILOT else j.get("bench", DEFAULT_BENCH)):
        conds = "clean" if PILOT else j.get("conditions", "clean asr-0.15")
        if not s.startswith("real-"):
            conds = " ".join(c for c in conds.split() if c != "local-asr")  # only real calls have recogniser text
        cmds.append(f"{dev}python -m triage bench --checkpoint {out} --readers {j.get('readers', 'laya-ft laya-ft-smart')} --set {s} "
                    f"--conditions {conds} --name {j['name']}--{s}")
    cmds += [] if PILOT else j.get("run", [])  # more commands on the same model; results go to runs/bench/<name>--...
    if "from" in j:
        cmds.append(f"rm -rf {out}")  # 1.3 GB each: free the disk for the next model
    return " && ".join(f"echo '+ {c}' && date && {c}" for c in cmds)


procs = []
for g in range(min(n_gpu, len(jobs))):
    mine = jobs[g::n_gpu]
    # one failed job must not stop the rest of this GPU's queue: ';' between jobs, '&&' inside a job
    cmd = " ; ".join(f"( {job(j)} ) || echo 'JOB FAILED: {j['name']}'" for j in mine)
    log = open(f"{OUT}/train-gpu{g}.log", "w")
    print(f"+ [gpu {g}] {[j['name'] for j in mine]} (log: train-gpu{g}.log)", flush=True)
    procs.append(subprocess.Popen(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT, env={
        **os.environ, "CUDA_VISIBLE_DEVICES": str(g), "TRIAGE_LAYA_DEVICE": "cuda"}))
for p in procs:
    p.wait()

res = f"{OUT}/results"
names = [j["name"] for j in jobs]
for d in os.listdir("runs/bench") if os.path.isdir("runs/bench") else []:
    if d.split("--")[0] in names:
        shutil.copytree(f"runs/bench/{d}", f"{res}/runs/bench/{d}", dirs_exist_ok=True)
for n in names:
    if not os.path.isdir(f"models/{n}"):
        continue
    os.makedirs(f"{res}/models/{n}", exist_ok=True)
    for f in ("training_manifest.json", "MODEL_CARD.md"):
        if os.path.exists(f"models/{n}/{f}"):
            shutil.copy(f"models/{n}/{f}", f"{res}/models/{n}/{f}")
    if not PILOT:
        shutil.make_archive(f"{OUT}/{n}", "zip", f"models/{n}")
for g in range(min(n_gpu, len(jobs))):
    shutil.copy(f"{OUT}/train-gpu{g}.log", f"{res}/train-gpu{g}.log")
shutil.copy(JOBFILE, f"{res}/jobs.json")
shutil.make_archive(res, "zip", res)
