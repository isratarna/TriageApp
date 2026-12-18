"""Per-state F1 (present / absent / not discussed) and macro-F1 on one bench set, seeds averaged per group.

Each group = a label and the bench dirs whose rows are averaged (the seeds of one model, or one baselines run).
Every (call, finding) cell is one item; its predicted state is the argmax of the averaged probabilities.
Macro-F1 = the plain mean of the three per-state F1s (same as evaluate.macro_f1 / final_table.py).

Usage: python experiments/per_state_f1.py --set real-test --condition clean LABEL=dir1,dir2 [LABEL=dir ...] [--reader laya-ft]
"""
import argparse
import json
from collections import Counter, defaultdict

import numpy as np

a = argparse.ArgumentParser()
a.add_argument("groups", nargs="+")
a.add_argument("--set", required=True)
a.add_argument("--condition", default="clean")
a = a.parse_args()
S = ("present", "absent", "not discussed")
print(f"| Reader | F1 present | F1 absent | F1 not discussed | **Macro-F1** (mean of 3) | cells (P/A/ND gold) |")
print("|---|---|---|---|---|---|")
for g in a.groups:
    label, dirs = g.split("=", 1)
    want = None
    if "@" in label:  # LABEL@reader picks one reader from a multi-reader run
        label, want = label.split("@")
    ps, y = defaultdict(list), {}
    for d in dirs.split(","):
        for line in open(f"{d}/rows.jsonl", encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r["set"].replace("_", "-") != a.set or r["condition"] != a.condition or r.get("y") is None or not r.get("p"):
                continue
            if want and r["reader"] != want:
                continue
            k = (r["case"], r["finding"])
            ps[k].append(r["p"]); y[k] = r["y"]
    c = Counter((y[k], int(np.argmax(np.mean(p, 0)))) for k, p in ps.items())
    f1 = []
    for s in range(3):
        tp = c[s, s]; fp = sum(c[g2, s] for g2 in range(3)) - tp; fn = sum(c[s, q] for q in range(3)) - tp
        f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    gold = [sum(c[s, q] for q in range(3)) for s in range(3)]
    print(f"| {label} | {f1[0]:.3f} | {f1[1]:.3f} | {f1[2]:.3f} | **{np.mean(f1):.3f}** | {'/'.join(map(str, gold))} |")
