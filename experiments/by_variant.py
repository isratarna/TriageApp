"""Macro-F1 by variant (gen-dev: language variety; real sets: region BD / Kolkata), seeds averaged.

Usage: python experiments/by_variant.py <set> <bench dir> [<bench dir> ...] [--condition clean]
Each bench dir holds rows.jsonl (e.g. the 3 seeds of the final recipe, or a baselines run).
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from select_model import f1  # same folder

a = argparse.ArgumentParser()
a.add_argument("set")
a.add_argument("dirs", nargs="+")
a.add_argument("--condition", default="clean")
a = a.parse_args()
p = defaultdict(list)  # (reader, case, finding) -> probability lists over seeds
row = {}
for d in a.dirs:
    for line in open(f"{d}/rows.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["condition"] == a.condition and r["set"] == a.set:
            k = (r["reader"], r["case"], r["finding"])
            p[k].append(r["p"])
            row[k] = r
by = defaultdict(list)  # (reader, variant) -> rows
for k, ps in p.items():
    r = row[k]
    by[(r["reader"], r["variant"])].append({**r, "p": list(np.mean(ps, 0))})
print(f"{a.set} ({a.condition}), {len(a.dirs)} run(s) averaged\n\n| reader | variant | calls | macro-F1 |\n|---|---|---|---|")
for (reader, variant), rows in sorted(by.items()):
    print(f"| {reader} | {variant[:40]} | {len({r['case'] for r in rows})} | {f1(rows):.3f} |")
