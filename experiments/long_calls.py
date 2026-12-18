"""T21 step 1: do long calls lose accuracy? Saved Laya r3n dev rows (no model call), split by call length.

Length = mmBERT tokens of the text Laya reads (the turns as JSON). Laya 0.3.11 keeps 1,024 tokens including its question (about
850-950 left for the call) and drops the start of a longer call. Seeds are averaged per cell, as in select_model.py.

Usage (from the repo folder that has data/real): python experiments/long_calls.py <bench dir> [<bench dir> ...]     # dev-A and dev-B dirs, all seeds
       (Opus key: run experiments/rescore_opus.py on the dirs first and pass runs/opus-key/<dir> ...)
"""
import json
import sys
from collections import defaultdict

import numpy as np
from laya.common import serialize_state
from transformers import AutoTokenizer

from select_model import f1  # same folder
from triage import evaluate as ev
from triage.adapters import transcript

GROUPS = [("over 1,024", lambda n: n > 1024), ("513 to 1,024", lambda n: 512 < n <= 1024),
          ("over 512", lambda n: n > 512), ("512 or fewer", lambda n: n <= 512), ("all", lambda n: True)]


def table(rows, tokens, B=2000):
    """rows: one per (call, finding), seeds already averaged -> [(group, calls, cells, stated cells, F1, lo, hi)]"""
    out = []
    for name, keep in GROUPS:
        g = [r for r in rows if keep(tokens[r["case"]])]
        calls = {r["case"] for r in g}
        if not calls:
            out.append((name, 0, 0, 0, None, None, None))
            continue
        ci = ev.cluster_ci([{"card": r["case"], "r": r} for r in g], lambda us: f1([u["r"] for u in us]), B, 0)
        out.append((name, len(calls), len(g), sum(r["y"] != 2 for r in g), f1(g), *ci["ci95"]))
    return out


def main(dirs):
    ps, row = defaultdict(list), {}
    for d in dirs:
        for line in open(f"{d}/rows.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["reader"] == "laya-ft" and r["condition"] == "clean":
                assert r["set"] in ("real-dev-a", "real-dev-b"), r["set"]  # never the test split
                ps[(r["case"], r["finding"])].append(r["p"])
                row[(r["case"], r["finding"])] = r
    rows = [{**row[k], "p": list(np.mean(p, 0))} for k, p in ps.items()]
    tok = AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-base")
    calls = [json.loads(x) for x in open("data/real/calls.jsonl", encoding="utf-8") if x.strip()]
    cases = [c for c in calls if c["split"] in ("dev-A", "dev-B") and c.get("turns")]
    tokens = {c["id"]: len(tok(serialize_state(transcript(c["turns"])), add_special_tokens=False)["input_ids"]) for c in cases}
    print(f"{len({r['case'] for r in rows})} calls, {len(rows)} cells, {max(map(len, ps.values()))} seeds averaged\n")
    print("| Call length (tokens) | Calls | Cells | Stated cells | Macro-F1 [95% CI] |\n|---|---|---|---|---|")
    for name, n, cells, stated, f, lo, hi in table(rows, tokens):
        print(f"| {name} | {n} | {cells} | {stated} | " + (f"{f:.3f} [{lo:.3f}, {hi:.3f}] |" if n else "no calls |"))


if __name__ == "__main__":
    main(sys.argv[1:])
