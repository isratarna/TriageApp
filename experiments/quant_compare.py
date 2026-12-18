"""T12: compare a quantised run with its fp32 run on the same set (rows.jsonl of two bench dirs, same reader).
Pass rule fixed in docs/PLAN_V2.md before any run: macro-F1 drop <= 0.005 on dev-B and >= 99.5% of cells keep the same state.
With a numbers.json in both dirs (export_mobile.py) it also counts the number phrases that changed.
Usage: python experiments/quant_compare.py <fp32 dir> <quantised dir> [reader]
"""
import json
import sys
from pathlib import Path

import numpy as np

from select_model import f1  # same folder


def compare(ref, q, reader="laya-ft"):
    def load(d):
        out = {}
        for line in open(Path(d, "rows.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            if r["reader"] == reader and r["condition"] == "clean":
                out[(r["case"], r["finding"])] = (np.array(r["p"]), r["y"])
        return out
    a, b = load(ref), load(q)
    keys = sorted(set(a) & set(b))
    pa = np.array([a[k][0] for k in keys])
    pb = np.array([b[k][0] for k in keys])
    y = np.array([a[k][1] for k in keys])
    fa, fb = (f1([{"p": list(p), "y": int(t)} for p, t in zip(P, y)]) for P in (pa, pb))
    sa, sb = pa.argmax(1), pb.argmax(1)
    out = {"cells": len(keys), "f1_fp32": fa, "f1": fb, "drop": fa - fb, "same": float((sa == sb).mean()),
           "lost": int(((y == 0) & (sa == 0) & (sb != 0)).sum()), "won": int(((y == 0) & (sa != 0) & (sb == 0)).sum()),
           "shift": float(np.abs(pa - pb).max())}
    answers = [Path(d, "numbers.json") for d in (ref, q)]
    if all(p.exists() for p in answers):
        na, nb = (json.loads(p.read_text(encoding="utf-8")) for p in answers)
        pairs = [(na[c][f], nb[c][f]) for c in na for f in na[c]]
        out.update(numbers_changed=sum(x != z for x, z in pairs), numbers_asked=len(pairs))
    return out


if __name__ == "__main__":
    r = compare(*sys.argv[1:4])
    print(f"cells {r['cells']}; macro-F1 fp32 {r['f1_fp32']:.4f}, quantised {r['f1']:.4f}, drop {r['drop']:+.4f}; same state "
          f"{r['same']:.2%}; largest probability shift {r['shift']:.3f}; pass={r['drop'] <= 0.005 and r['same'] >= 0.995}")
    if "numbers_changed" in r:
        print(f"number answers changed: {r['numbers_changed']} of {r['numbers_asked']}")
