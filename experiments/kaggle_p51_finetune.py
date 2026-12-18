"""Plan P5.1: fine-tune pretrained Laya multilingual on the grammar corpus (D8), soft cross-entropy
(--rl-weight 0), mixed precision (--amp); then score each seed on development sets only.
One training process per visible GPU, so Kaggle's two T4s train two seeds at once.

Easiest: `bash experiments/kaggle_push.sh <kaggle-username>` from this machine (no GitHub token needed).
Kaggle web UI instead: Settings -> Accelerator "GPU T4 x2", Internet on (phone-verified account);
  Add-ons -> Secrets -> GITHUB_TOKEN (fine-grained, read-only "Contents", this repo only).
  Paste this file into one cell; "Save Version" -> "Save & Run All" runs it in the background.
Rented GPU (RunPod, Vast.ai, ...): `GITHUB_TOKEN=... python kaggle_p51_finetune.py`; output in ./out.

Download p51_results.zip (small) and the model zip of the seed you want.
Never add probe-v3 here: it is frozen held-out data (COMPLETION_PLAN rule 5).
"""
import os
import shutil
import subprocess

REPO, BRANCH = "Aalvee-Aarham/realtime-triage", "main"
# kaggle_push.sh rewrites these two lines. pilot = 100 steps per seed and one small bench: checks the
# pipeline end to end and logs s/batch, so the full run's length is known before it uses a 12 h session.
MODE = "full"
SEEDS = [0, 1, 2]
PILOT = MODE == "pilot"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("out")
# On Kaggle the checkout lives outside /kaggle/working, so the saved output holds only results and zips.
WORK = "/tmp/rt" if OUT == "/kaggle/working" else os.path.join(OUT, "rt")


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


import glob  # noqa: E402
# The repo snapshot that experiments/kaggle_push.sh uploads as a private dataset; searched recursively because
# dataset mount paths under /kaggle/input vary. Otherwise clone with GITHUB_TOKEN (Kaggle Secret or env var).
# Kaggle unpacks an uploaded zip, so the snapshot may arrive as a folder; it is read-only, hence the copy.
snap = glob.glob("/kaggle/input/**/realtime-triage.zip", recursive=True)
tree = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/pyproject.toml", recursive=True)
        if os.path.isdir(os.path.join(os.path.dirname(p), "src", "triage"))]
if os.path.isdir(WORK):
    pass
elif snap:
    shutil.unpack_archive(snap[0], WORK)
elif tree:
    shutil.copytree(tree[0], WORK)
else:
    if os.path.isdir("/kaggle/input"):
        sh("find /kaggle/input -maxdepth 4 | head -50")
        raise SystemExit("repo snapshot not found under /kaggle/input")
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("GITHUB_TOKEN")
    except ImportError:
        token = os.environ["GITHUB_TOKEN"]
    subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH,  # not echoed: the URL holds the token
                    f"https://x-access-token:{token}@github.com/{REPO}.git", WORK], check=True)
os.chdir(WORK)
sh('pip install -q -e ".[train]"')
# Kaggle's torchvision/torchaudio are built for its preinstalled torch; the install above upgrades torch,
# and transformers then fails to import ModernBERT through the stale torchvision. Neither is used here.
sh("pip uninstall -q -y torchvision torchaudio || true")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh('python -c "import torch, transformers, laya; from transformers import ModernBertModel; '
   'print(torch.__version__, transformers.__version__, torch.cuda.get_device_capability(0), '
   '(torch.ones(2, 2, device=\'cuda\') @ torch.ones(2, 2, device=\'cuda\')).sum().item())"')
import torch  # noqa: E402  (after the install)
n_gpu = max(1, torch.cuda.device_count())


def job(seed):
    """Train one seed, then bench it on the same GPU (development sets only)."""
    out = f"models/laya-ft-grammar-s{seed}"
    cmds = [f"python -m triage finetune --base convaiinnovations/laya --subfolder multilingual "
            f"--out {out} --seed {seed} --rl-weight 0 --amp --epochs 3 --batch 8 --grad-accum 4"
            + (" --max-steps 100" if PILOT else "")]
    for s in (["probe"] if PILOT else ["probe", "probe-v1", "synth-test"]):
        conds = "clean" if PILOT else "clean asr-0.15"
        cmds.append(f"python -m triage bench --checkpoint {out} --readers laya-ft laya-ft-smart --set {s} "
                    f"--conditions {conds} --name p51-{s}-s{seed}")
    return " && ".join(f"echo '+ {c}' && date && {c}" for c in cmds)


# One worker per GPU, each running its seeds in turn: GPU g gets SEEDS[g], SEEDS[g + n_gpu], ...
procs = []
for g in range(min(n_gpu, len(SEEDS))):
    mine = SEEDS[g::n_gpu]
    cmd = " && ".join(job(s) for s in mine)
    log = open(f"{OUT}/train-gpu{g}.log", "w")
    print(f"+ [gpu {g}] seeds {mine} (log: train-gpu{g}.log)", flush=True)
    procs.append(subprocess.Popen(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT, env={
        **os.environ, "CUDA_VISIBLE_DEVICES": str(g), "TRIAGE_LAYA_DEVICE": "cuda"}))
if any(p.wait() for p in procs):
    raise SystemExit("a worker failed: see train-gpu*.log")

if not PILOT:  # weights for download; the pilot's 100-step models are not worth keeping
    for seed in SEEDS:
        shutil.make_archive(f"{OUT}/laya-ft-grammar-s{seed}", "zip", f"models/laya-ft-grammar-s{seed}")

res = f"{OUT}/p51_results"
for d in os.listdir("runs/bench"):
    if d.startswith("p51-"):
        shutil.copytree(f"runs/bench/{d}", f"{res}/runs/bench/{d}", dirs_exist_ok=True)
for seed in SEEDS:
    os.makedirs(f"{res}/models/laya-ft-grammar-s{seed}", exist_ok=True)
    for f in ("training_manifest.json", "MODEL_CARD.md"):
        shutil.copy(f"models/laya-ft-grammar-s{seed}/{f}", f"{res}/models/laya-ft-grammar-s{seed}/{f}")
for g in range(min(n_gpu, len(SEEDS))):
    shutil.copy(f"{OUT}/train-gpu{g}.log", f"{res}/train-gpu{g}.log")
shutil.make_archive(res, "zip", res)
