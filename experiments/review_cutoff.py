"""T11 step 3: send uncertain answers to a person, as T21 (laya06_tables.py), on a model's seeds averaged per cell.

The limit for each target share is chosen on dev-A (from confidence only, no labels) and applied unchanged to dev-B.
Saved rows only; no model call.

Usage: python experiments/review_cutoff.py <bench folder>/<model> [...]      each <model> has -s<k>--real-dev-a|b folders
       e.g. runs/kaggle-laya-r3n/runs/bench/r3n; runs/opus-key/r3n (after experiments/rescore_opus.py) for the Opus key
"""
import glob
import sys
from pathlib import Path

import numpy as np

from laya06_tables import KEEP, conf, limit, load  # same folder; load() refuses the test split
from select_model import f1


def averaged(model, which):
    """(case, finding) -> row with p averaged over the model's seeds; rows of other readers in the file are skipped"""
    runs = [load(d, "bert", "mmbert-small", "laya-ft") for d in sorted(glob.glob(f"{model}-s[0-9]--real-dev-{which}"))]
    assert runs and all(r.keys() == runs[0].keys() for r in runs), (model, which)
    return {k: {**r, "p": list(np.mean([x[k]["p"] for x in runs], 0))} for k, r in runs[0].items()}, len(runs)


def main(models):
    print("| Model | Seeds | Gate on | Target kept (dev-A) | Limit | dev-B kept | dev-B F1 kept | dev-B F1 sent to review |")
    print("|---|---|---|---|---|---|---|---|")
    for model in models:
        (a, n), (b, _) = averaged(model, "a"), averaged(model, "b")
        for what, by_call in (("answers", False), ("calls", True)):
            ca, cb = conf(a, by_call), conf(b, by_call)
            for keep in KEEP:
                t = limit(ca, keep, by_call) if keep < 1 else 0.0
                kept, sent = [r for k, r in b.items() if cb[k] >= t], [r for k, r in b.items() if cb[k] < t]
                share = len({r["case"] for r in kept}) / len({k[0] for k in b}) if by_call else len(kept) / len(b)
                print(f"| {Path(model).name} | {n} | {what} | {keep:.0%} | {t:.4f} | {share:.1%} | {f1(kept):.3f} | "
                      f"{f'{f1(sent):.3f}' if sent else 'none'} |")


if __name__ == "__main__":
    main(sys.argv[1:])
