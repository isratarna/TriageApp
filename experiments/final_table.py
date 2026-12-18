"""Main comparison table on one bench set: every reader x condition, seeds averaged.

Rows with the same (reader, condition) in several run folders (the seeds of one model) have their probabilities
averaged per (call, finding). Columns: macro-F1 [95% call-cluster bootstrap CI], accuracy on stated findings,
false-absent rate, missed-present rate, and the paired macro-F1 difference against a reference reader.

Usage: python experiments/final_table.py --set real-test --ref jev <run dir> [<run dir> ...] [--B 2000]
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from select_model import f1  # same folder
from triage import evaluate as ev

a = argparse.ArgumentParser()
a.add_argument("dirs", nargs="+")
a.add_argument("--set", required=True)
a.add_argument("--ref", default="jev")
a.add_argument("--B", type=int, default=2000)
a = a.parse_args()

ps, row = defaultdict(list), {}
for d in a.dirs:
    for line in open(f"{d}/rows.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["set"] == a.set or r["set"].replace("_", "-") == a.set.replace("_", "-"):
            k = (r["reader"], r["condition"], r["case"], r["finding"])
            ps[k].append(r["p"])
            row[k] = r
arms = defaultdict(dict)  # (reader, condition) -> (case, finding) -> row
seeds = {}
for k, p in ps.items():
    arms[k[:2]][k[2:]] = {**row[k], "p": list(np.mean(p, 0))}
    seeds[k[:2]] = len(p)


def rates(rows):
    P, y = ev.arrays(rows)
    pred = P.argmax(1)
    d, nd, pr = y != 2, y == 2, y == 0
    return (float((pred[d] == y[d]).mean()), float((pred[nd] == 1).mean()), float((pred[pr] != 0).mean()))


print(f"{a.set}: {len(arms)} reader x condition arms; CI and paired difference by call-level bootstrap (B={a.B})\n")
print(f"| reader | condition | runs | macro-F1 [95% CI] | acc. stated | false-absent | missed-present | vs {a.ref} |")
print("|---|---|---|---|---|---|---|---|")
for key in sorted(arms, key=lambda k: (k[1], -f1(list(arms[k].values())))):
    rows = list(arms[key].values())
    units = [{"card": r["case"], "r": r} for r in rows]
    ci = ev.cluster_ci(units, lambda us: f1([u["r"] for u in us]), a.B, 0)
    acc, fa, mp = rates(rows)
    ref = arms.get((a.ref, key[1]))
    if ref and key[0] != a.ref:
        ks = sorted(arms[key].keys() & ref.keys())
        pu = [{"card": k[0], "a": arms[key][k], "b": ref[k]} for k in ks]
        dci = ev.cluster_ci(pu, lambda us: f1([u["a"] for u in us]) - f1([u["b"] for u in us]), a.B, 0)
        diff = f"{dci['estimate']:+.3f} [{dci['ci95'][0]:+.3f}, {dci['ci95'][1]:+.3f}]"
    else:
        diff = "reference" if key[0] == a.ref else "-"
    lo, hi = ci["ci95"]
    print(f"| {key[0]} | {key[1]} | {seeds[key]} | {ci['estimate']:.3f} [{lo:.3f}, {hi:.3f}] | {acc:.3f} | {fa:.3f} | "
          f"{mp:.3f} | {diff} |")
