"""Paper tables from the teammates' Kaggle results (issues #3, #4): mean [min-max] over seeds per recipe/size.

Usage: python experiments/synthetic_tables.py runs/kaggle-laya-recipe runs/kaggle-laya-recipe-p2 ...
(each folder holds results/runs/bench/<model>--<set>/metrics.json, from the kernel's results.zip)
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

COLS = [("gen-dev", "clean", "macro_f1"), ("gen-dev", "asr-0.15", "macro_f1"),
        ("synth-test", "clean", "macro_f1"), ("probe", "clean", "accuracy_discussed")]
vals = defaultdict(list)  # (recipe, reader, col) -> values over seeds
for root in sys.argv[1:]:
    for m in Path(root).glob("results/runs/bench/*/metrics.json"):
        model, bset = m.parent.name.split("--")
        recipe = re.sub(r"-s\d+$", "", model)
        for reader in ("laya-ft", "laya-ft-smart"):
            for s, cond, key in COLS:
                if s == bset:
                    vals[(recipe, reader, (s, cond, key))].append(json.load(open(m))[f"{reader}|{cond}"][key])
for reader in ("laya-ft", "laya-ft-smart"):
    print(f"\n**{reader}** (mean [min-max] over seeds; n = seeds)\n")
    print("| recipe | n | " + " | ".join(f"{k.replace('accuracy_discussed', 'acc. stated').replace('_', '-')} {s} {c}"
                                         for s, c, k in COLS) + " |")
    print("|---" * (len(COLS) + 2) + "|")
    recipes = sorted({r for r, rd, _ in vals if rd == reader},
                     key=lambda r: -sum(vals[(r, reader, COLS[0])]) / len(vals[(r, reader, COLS[0])]))
    for r in recipes:
        cells = []
        for c in COLS:
            v = vals[(r, reader, c)]
            cells.append(f"{sum(v) / len(v):.3f} [{min(v):.3f}-{max(v):.3f}]" if len(v) > 1 else f"{v[0]:.3f}")
        print(f"| {r} | {len(vals[(r, reader, COLS[0])])} | " + " | ".join(cells) + " |")
