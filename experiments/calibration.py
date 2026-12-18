"""T7 (docs/PLAN_V2.md): calibration of every reader from saved probabilities (no reader is run).
Per reader x condition (seeds averaged per cell, as final_table.py): expected calibration error on the top-class
confidence (15 equal-width bins), multi-class Brier score, mean confidence vs accuracy; optional reliability figure.

Usage: python experiments/calibration.py --set real-test [--fig docs/figures/calibration.png] <run dir> ...
"""
import argparse
import json
from collections import defaultdict

import numpy as np


def ece(conf, ok, bins=15):
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    return sum(abs(conf[idx == b].mean() - ok[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())


def arms(dirs, want):
    ps, ys = defaultdict(list), {}
    for d in dirs:
        for line in open(f"{d}/rows.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["set"].replace("_", "-") == want:
                k = (r["reader"], r["condition"], r["case"], r["finding"])
                ps[k].append(r["p"])
                ys[k] = r["y"]
    out = defaultdict(lambda: ([], []))
    for k, p in ps.items():
        out[k[:2]][0].append(np.mean(p, 0))
        out[k[:2]][1].append(ys[k])
    return {a: (np.array(p, float), np.array(y)) for a, (p, y) in out.items()}


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("dirs", nargs="+")
    a.add_argument("--set", required=True)
    a.add_argument("--fig")
    a = a.parse_args()
    res = arms(a.dirs, a.set)
    print(f"{a.set}: calibration per reader (cells = calls x findings; ECE on top-class confidence, 15 bins)\n")
    print("| Reader | Condition | Cells | ECE | Brier | Mean confidence | Accuracy | Cells with confidence >= 0.99 |")
    print("|---|---|---|---|---|---|---|---|")
    for (rd, c), (p, y) in sorted(res.items(), key=lambda kv: ece(kv[1][0].max(1), kv[1][0].argmax(1) == kv[1][1])):
        conf, ok = p.max(1), p.argmax(1) == y
        brier = ((p - np.eye(3)[y]) ** 2).sum(1).mean()
        print(f"| {rd} | {c} | {len(y)} | {ece(conf, ok):.3f} | {brier:.3f} | {conf.mean():.3f} | {ok.mean():.3f} | "
              f"{(conf >= 0.99).mean():.0%} |")
    if a.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sel = [k for k in res if k[1] == "clean"]
        fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=200)
        ax.set_prop_cycle(color=plt.cm.tab20.colors)
        ax.plot([0, 1], [0, 1], color="0.7", lw=1, ls="--")
        edges = np.linspace(1 / 3, 1, 9)
        for k in sorted(sel):
            p, y = res[k]
            conf, ok = p.max(1), p.argmax(1) == y
            b = np.clip(np.digitize(conf, edges) - 1, 0, len(edges) - 2)
            xs = [conf[b == i].mean() for i in range(len(edges) - 1) if (b == i).sum() >= 20]
            ys = [ok[b == i].mean() for i in range(len(edges) - 1) if (b == i).sum() >= 20]
            ax.plot(xs, ys, marker="o", ms=3, lw=1.2, label=k[0])
        ax.set_xlabel("Confidence (top class)")
        ax.set_ylabel("Accuracy")
        ax.set_xlim(1 / 3, 1.01)
        ax.set_ylim(0, 1.01)
        ax.set_title(f"Reliability, {a.set} (bins with >= 20 cells)", fontsize=9)
        ax.legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(a.fig)
