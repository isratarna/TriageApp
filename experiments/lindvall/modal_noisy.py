"""Run kaggle_baselines.py (robustness mode) unchanged on Modal (A10G), same library versions as the Kaggle run.
Kaggle T4 queue was stuck >5 h on 15 Dec 2026. Public Lindvall data + our noisy copies only; no patient calls.
    .venv/Scripts/modal run experiments/lindvall/modal_noisy.py
Writes runs/lindvall/modal-noisy/*.csv (same files the Kaggle kernel would write)."""
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "transformers==5.20.2", "scikit-learn==1.6.1", "medspacy==1.3.1", "pandas")
         .add_local_file(HERE / "kaggle_baselines.py", "/app/kaggle_baselines.py")
         .add_local_dir(ROOT / "cache/lindvall/noisy", "/kaggle/input/lindvall-noisy"))
app = modal.App("lindvall-noisy", image=image)


@app.function(gpu="A10G", timeout=3 * 3600)
def run():
    import os, runpy
    os.makedirs("/kaggle/working", exist_ok=True)
    runpy.run_path("/app/kaggle_baselines.py", run_name="__main__")
    return {f: open(f"/kaggle/working/{f}", "rb").read() for f in os.listdir("/kaggle/working") if f.endswith(".csv")}


@app.local_entrypoint()
def main():
    out = ROOT / "runs/lindvall/modal-noisy"
    out.mkdir(parents=True, exist_ok=True)
    for name, data in run.remote().items():
        (out / name).write_bytes(data)
        print("wrote", name)
