"""T21 steps 2-3: score the real dev calls with a fine-tuned checkpoint on the new Laya (0.6.x), on this machine.

Runs in a separate environment (`pip install "laya==0.6.0" pyyaml`); the project itself stays on laya 0.3.11. Writes
<out>/rows.jsonl in the bench format (reader laya-ft, condition clean), for quant_compare.py and laya06_tables.py.

Usage (from the repo folder that has data/real, PYTHONPATH=src):
    python experiments/laya06_rows.py <checkpoint> <dev-A|dev-B> <out dir> [--mode cut|2048|8192|long] [--over TOKENS]
--mode cut: the checkpoint's own limit (1,024 tokens, start dropped). 2048 / 8192: that max_len at inference.
       long: predict_long, overlapping windows. --over N: only calls longer than N tokens (shorter calls fit every mode).
A stopped run continues where it ended.
"""
import argparse
import json
import os
import time
from pathlib import Path

import laya
import yaml
import torch
from laya.common import serialize_state

from triage.adapters import ModelExtractor, Questions, transcript
from triage.config import CONFIG_DIR, load_registry
from triage.safety import STATES

a = argparse.ArgumentParser()
a.add_argument("checkpoint")
a.add_argument("split", choices=["dev-A", "dev-B"])  # never the test split
a.add_argument("out")
a.add_argument("--mode", default="cut", choices=["cut", "2048", "8192", "long"])
a.add_argument("--over", type=int, default=0)
a = a.parse_args()

torch.set_num_threads(os.cpu_count() or 1)
registry = load_registry()
fids = [f for f, v in registry.items() if v["answer_type"] == "choice3"]
q = Questions(registry, yaml.safe_load((CONFIG_DIR / "prompts.yaml").read_text(encoding="utf-8"))["extraction"])
questions = {f: q.finding(f) for f in fids}
calls = [json.loads(x) for x in open("data/real/calls.jsonl", encoding="utf-8") if x.strip()]
calls = [c for c in calls if c["split"] == a.split and c.get("turns") and c.get("silver") is not None]

agent = laya.load(a.checkpoint, device=os.environ.get("TRIAGE_LAYA_DEVICE") or "cpu")
out = Path(a.out, "rows.jsonl")
out.parent.mkdir(parents=True, exist_ok=True)
done = {json.loads(x)["case"] for x in open(out, encoding="utf-8")} if out.exists() else set()
Path(a.out, "manifest.json").write_text(json.dumps({
    "laya": laya.__version__, "torch": torch.__version__, "checkpoint": Path(a.checkpoint).name, "split": a.split,
    "mode": a.mode, "over": a.over, "weights_sha256": json.loads(
        Path(a.checkpoint, "training_manifest.json").read_text(encoding="utf-8"))["weights_sha256"]}, indent=1))
with open(out, "a", encoding="utf-8") as f:
    for i, c in enumerate(calls):
        state = transcript(c["turns"])
        n = len(agent.tok(serialize_state(state), add_special_tokens=False)["input_ids"])
        if c["id"] in done or n <= a.over:
            continue
        t0 = time.perf_counter()
        if a.mode == "long":
            res = agent.predict_long(state, questions)
        else:
            res = agent.predict(state, questions, **({} if a.mode == "cut" else {"max_len": int(a.mode)}))
        ms = round((time.perf_counter() - t0) * 1000)
        rows = []
        for fid in fids:
            if fid in (c.get("silver_skip") or []):
                continue
            p = ModelExtractor._parse(res["answers"][fid], None)
            rows.append({"reader": "laya-ft", "condition": "clean", "case": c["id"], "cluster": c["id"],
                         "set": f"real-{a.split.lower()}", "finding": fid, "y": STATES.index(c["silver"].get(fid, "not_discussed")),
                         "p": [round(p[s], 4) for s in STATES], "tokens": n, "ms": ms})
        f.write("".join(json.dumps(r) + "\n" for r in rows))
        f.flush()
        print(f"{i + 1}/{len(calls)} {n} tokens {ms} ms", flush=True)
