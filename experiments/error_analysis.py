"""Error analysis of bench readers on one set, from the rows.jsonl files the bench writes (no model calls).
  python experiments/error_analysis.py runs/bench/p51s0--real-dev-b runs/bench/baselines--real-dev-b
Prints, per reader: the 3x3 confusion matrix (gold rows, predicted columns), then per finding the gold counts and
each reader's errors, then error rates for calls longer than the 768-token state window (if data/real is present).
Cells the labels left out (silver_skip) are already absent from rows.jsonl.
"""
import collections
import json
import sys
from pathlib import Path

STATES = ("present", "absent", "not_discussed")
ROWS = [json.loads(x) for d in sys.argv[1:] for x in (Path(d) / "rows.jsonl").read_text(encoding="utf-8").split("\n") if x]
ROWS = [r for r in ROWS if r.get("y") is not None and r.get("p")]
READERS = sorted({r["reader"] for r in ROWS})
pred = lambda r: max(range(3), key=lambda k: r["p"][k])  # noqa: E731

print("confusion (rows gold, cols predicted: present absent not_discussed)")
for rd in READERS:
    m = collections.Counter((r["y"], pred(r)) for r in ROWS if r["reader"] == rd)
    print(f"  {rd:16}", " | ".join(" ".join(f"{m[g, k]:4}" for k in range(3)) for g in range(3)))

findings = sorted({r["finding"] for r in ROWS})
gold = {f: collections.Counter(r["y"] for r in ROWS if r["reader"] == READERS[0] and r["finding"] == f) for f in findings}
print("\nper finding: gold present/absent, then per reader missed-present / false-absent / false-present counts")
print(" " * 34 + "".join(f"{rd[:14]:>16}" for rd in READERS))
for f in sorted(findings, key=lambda f: -(gold[f][0] + gold[f][1])):
    cells = []
    for rd in READERS:
        rs = [r for r in ROWS if r["reader"] == rd and r["finding"] == f]
        miss = sum(r["y"] == 0 and pred(r) != 0 for r in rs)
        fabs = sum(r["y"] == 0 and pred(r) == 1 for r in rs)
        fpres = sum(r["y"] != 0 and pred(r) == 0 for r in rs)
        cells.append(f"{miss:>4}/{fabs:<2}/{fpres:<4}")
    print(f"  {f:24} {gold[f][0]:3}p {gold[f][1]:3}a" + "".join(f"{c:>16}" for c in cells))

calls = Path("data/real/calls.jsonl")
if calls.exists():
    from transformers import AutoTokenizer  # the tokenizer saved with the fine-tuned checkpoint
    tok = AutoTokenizer.from_pretrained("models/laya-ft-grammar-s0/tokenizer")
    long = set()
    for c in map(json.loads, filter(None, calls.read_text(encoding="utf-8").split("\n"))):
        if c.get("turns") and len(tok("\n".join(t["text"] for t in c["turns"]))["input_ids"]) > 768:
            long.add(c["id"])
    print(f"\nstated cells wrong (gold present or absent), calls over 768 tokens vs the rest")
    for rd in READERS:
        out = []
        for name, keep in (("long", lambda r: r["case"] in long), ("short", lambda r: r["case"] not in long)):
            rs = [r for r in ROWS if r["reader"] == rd and r["y"] != 2 and keep(r)]
            out.append(f"{name} {sum(pred(r) != r['y'] for r in rs)}/{len(rs)}")
        print(f"  {rd:16} " + "   ".join(out))
