"""Learning-curve figure (E21): macro-F1 against the number of generated calls, on gen-dev and on real dev-B.

Mean over seeds with min-max bars; Jev on real dev-B as a horizontal line.
Usage: python experiments/curve_figure.py runs/kaggle-laya-curve runs/kaggle-laya-select [--out docs/figures/curve.png]
(the first folder holds the issue #3 results, the second the real-call benches; both unzipped results.zip)
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIZES = [("n0", 0), ("n250", 250), ("n500", 500), ("nall", 727)]
a = argparse.ArgumentParser()
a.add_argument("curve")
a.add_argument("real")
a.add_argument("--out", default="docs/figures/curve.png")
a = a.parse_args()


def series(root, bset, reader):
    xs, mean, lo, hi = [], [], [], []
    for tag, n in SIZES:
        v = [json.load(open(m))[f"{reader}|clean"]["macro_f1"]
             for m in Path(root).glob(f"results/runs/bench/curve-{tag}-s*--{bset}/metrics.json")]
        if v:
            xs.append(n), mean.append(sum(v) / len(v)), lo.append(min(v)), hi.append(max(v))
    return xs, mean, lo, hi


fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, (root, bset, title) in zip(axes, [(a.curve, "gen-dev", "gen-dev (LLM-written)"),
                                         (a.real, "real-dev-b", "real dev-B (broadcast calls)")]):
    for reader, style in (("laya-ft", "o-"), ("laya-ft-smart", "s--")):
        xs, m, lo, hi = series(root, bset, reader)
        if xs:
            ax.errorbar(xs, m, yerr=[[x - y for x, y in zip(m, lo)], [y - x for x, y in zip(m, hi)]],
                        fmt=style, capsize=3, label=reader)
            print(bset, reader, [f"{n}: {v:.3f}" for n, v in zip(xs, m)])
    if bset == "real-dev-b" and Path("runs/bench/baselines--real-dev-b/metrics.json").exists():
        jev = json.load(open("runs/bench/baselines--real-dev-b/metrics.json"))["jev|clean"]["macro_f1"]
        ax.axhline(jev, color="grey", ls=":", label=f"Jev ({jev:.3f})")
    ax.set_title(title)
    ax.set_xlabel("generated training calls (plus all template calls)")
    ax.set_xticks([n for _, n in SIZES])
    ax.grid(alpha=0.3)
axes[0].set_ylabel("macro-F1 (mean over 3 seeds, min-max bars)")
axes[1].legend(loc="lower right")
fig.tight_layout()
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.out, dpi=200)
print("wrote", a.out)
