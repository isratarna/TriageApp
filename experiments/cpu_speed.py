"""T13: speed of exported readers (export_mobile.py) on this machine's CPU, one program at a time.

    python experiments/cpu_speed.py <checkpoint> <results.jsonl> <file.onnx|torch>... [--threads 1 2 4] [--repeats 3]

PYTHONPATH=src. Text: generated calls only, as 20 calls with the token lengths of the real dev-B calls (LENGTHS). Two
timings: the whole call in one pass, and one pass after each caregiver turn on the call so far (what a live call needs).
Every file and thread count runs in a new process, so load time and peak memory belong to that file alone. A row gives the
median and p95 over the calls (or turns) of each one's median repeat, and "spread": slowest / fastest repeat of the whole
list; above 1.15 the machine was busy and the row should be run again. The tokens are saved as <results>.texts.json; with
that file copied along, only numpy and onnxruntime are needed (phone steps: docs/benchmarks.md T13).
"""
import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# 2.5%, 7.5%, ... 97.5% points of the token counts of the 115 real dev-B calls, cut at 1,024 (counts only, no text)
LENGTHS = [117, 159, 196, 202, 207, 225, 260, 269, 282, 301, 319, 336, 371, 408, 480, 554, 644, 867, 960, 1024]


def texts(ckpt):
    """[(ids of the whole call, [ids after each caregiver turn])], made of generated development calls."""
    from transformers import AutoTokenizer
    from triage.bench import ROOT
    from triage.bert_baseline import _text, encode
    tok = AutoTokenizer.from_pretrained(Path(ckpt, "tokenizer"))
    pool = [c["turns"] for p in ("pool", "pool_v2", "pool_v3") for c in map(json.loads, filter(None, Path(
        ROOT, "data", "train_bn", f"{p}.jsonl").read_text(encoding="utf-8").split("\n"))) if c["split"] == "dev"]
    size = lambda turns: len(encode(tok, _text(turns, None), 10**6))  # noqa: E731
    rng, out = random.Random(0), []
    for want in LENGTHS:
        turns = []
        while size(turns) < want:  # real calls are longer than generated ones: join generated calls, then stop at the length
            for t in rng.choice(pool):
                turns = turns + [t]
                if size(turns) >= want:
                    break
        live = [encode(tok, _text(turns[:k + 1], None), 1024) for k, t in enumerate(turns) if t["speaker"] == "CG"]
        out.append((encode(tok, _text(turns, None), 1024), live))
    return out


def peak_mb():
    if os.name != "nt":
        status = Path("/proc/self/status").read_text()  # not ru_maxrss: that one starts from the parent's peak
        return int(status.split("VmHWM:")[1].split()[0]) * 1024 / 1e6
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "peak", "now", "a", "b", "c", "d", "e", "f")]
    c = Counters()
    info = ctypes.windll.kernel32.K32GetProcessMemoryInfo
    info.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    assert info(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), ctypes.sizeof(c))
    return c.peak / 1e6


def child(ckpt, file, threads, repeats, calls):
    t0 = time.perf_counter()
    if file == "torch":
        import torch
        from triage.bert_baseline import BertReader
        torch.set_num_threads(threads)
        model = BertReader(ckpt, "cpu").model

        def run(ids):
            with torch.no_grad():
                model(torch.tensor([ids]), None)
    else:
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        session = ort.InferenceSession(file, o, providers=["CPUExecutionProvider"])

        def run(ids):
            session.run(None, {"ids": np.array([ids], np.int64)})
    load = time.perf_counter() - t0
    for ids, _ in calls[-3:]:  # warm-up on the longest calls
        run(ids)
    row = {"file": Path(file).name, "threads": threads, "load_s": round(load, 2)}
    for what, items in (("call", [c for c, _ in calls]), ("turn", [t for _, live in calls for t in live])):
        ms = np.zeros((repeats, len(items)))
        for r in range(repeats):
            for i, ids in enumerate(items):
                t0 = time.perf_counter()
                run(ids)
                ms[r, i] = (time.perf_counter() - t0) * 1000
        mid, total = np.median(ms, 0), ms.sum(1)
        row[what] = {"n": len(items), "median_ms": round(float(np.median(mid)), 1), "p95_ms": round(float(np.percentile(mid, 95)), 1),
                     "spread": round(float(total.max() / total.min()), 3)}
    row["peak_mb"] = round(peak_mb())
    print(json.dumps(row))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("ckpt")
    a.add_argument("out", type=Path)
    a.add_argument("files", nargs="+")
    a.add_argument("--threads", type=int, nargs="+", default=sorted({1, 2, 4, os.cpu_count()}))
    a.add_argument("--repeats", type=int, default=3)
    a.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = a.parse_args()
    work = a.out.with_suffix(".texts.json")
    if a.child:
        return child(a.ckpt, a.files[0], a.threads[0], a.repeats, json.loads(work.read_text()))
    calls = json.loads(work.read_text()) if work.exists() else texts(a.ckpt)  # a phone gets the ready token file
    assert all(abs(len(ids) - n) < 80 for (ids, _), n in zip(calls, LENGTHS)), [len(c[0]) for c in calls]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    work.write_text(json.dumps(calls))
    print([len(c[0]) for c in calls], "tokens;", sum(len(c[1]) for c in calls), "caregiver turns;", platform.processor(), os.cpu_count())
    for file in a.files:
        for n in a.threads:
            p = subprocess.run([sys.executable, __file__, a.ckpt, str(a.out), file, "--threads", str(n), "--repeats", str(a.repeats),
                                "--child"], stdout=subprocess.PIPE, text=True, check=True)
            line = p.stdout.strip().split("\n")[-1]
            print(line, flush=True)
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps({**json.loads(line), "mb": 0 if file == "torch" else round(os.path.getsize(file) / 1e6, 1),
                                    "cpu": platform.processor(), "cores": os.cpu_count()}) + "\n")


if __name__ == "__main__":
    main()
