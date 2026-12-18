"""T24 recognisers (issue #18): macro-F1 of mmBERT-small (seeds averaged) on each recogniser's text, dev-A and dev-B, both
answer keys, with the paired call-bootstrap difference against a reference text.

Usage: python experiments/recogniser_table.py <bench runs root> --ref current-rerun <name> [<name> ...]
       Each name needs <root>/<name>-s<k>--real-dev-{a,b}/rows.jsonl (job file kaggle_jobs/issue18_recognisers.json).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from rescore_opus import STATES, opus  # same folder
from select_model import f1
from triage import evaluate as ev

a = argparse.ArgumentParser()
a.add_argument("root")
a.add_argument("names", nargs="+")
a.add_argument("--ref", required=True)
a.add_argument("--B", type=int, default=2000)
a = a.parse_args()


def load(name, split, key):
    ps, row = defaultdict(list), {}
    dirs = sorted(Path(a.root).glob(f"{name}-s[0-9]--real-dev-{split}"))
    assert len(dirs) == 3, (name, split, len(dirs))
    for d in dirs:
        for x in map(json.loads, open(d / "rows.jsonl", encoding="utf-8")):
            k = (x["case"], x["finding"])
            if key is not None:
                if k not in key:
                    continue
                x["y"] = STATES.index(key[k])
            ps[k].append(x["p"])
            row[k] = x
    return {k: {**row[k], "p": list(np.mean(p, 0))} for k, p in ps.items()}


for title, key in (("3-LLM vote key", None), ("Opus key", opus())):
    for split in "ba":
        print(f"\n**Dev-{split.upper()}, {title}**\n\n| Text | Macro-F1 [95% CI] | Missed present | vs {a.ref} [95% CI] |\n|---|---|---|---|")
        ref = load(a.ref, split, key)
        for name in [a.ref] + [n for n in a.names if n != a.ref]:
            rows = load(name, split, key)
            assert rows.keys() == ref.keys()
            c = ev.cluster_ci([{"card": k[0], "r": r} for k, r in rows.items()], lambda u: f1([x["r"] for x in u]), a.B, 0)
            d = ev.cluster_ci([{"card": k[0], "a": rows[k], "b": ref[k]} for k in sorted(ref)],
                              lambda u: f1([x["a"] for x in u]) - f1([x["b"] for x in u]), a.B, 0)
            pos = [int(np.argmax(r["p"])) != 0 for r in rows.values() if r["y"] == 0]
            lo, hi = c["ci95"]
            dlo, dhi = d["ci95"]
            diff = "reference" if name == a.ref else f"{d['estimate']:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
            print(f"| {name} | {c['estimate']:.3f} [{lo:.3f}, {hi:.3f}] | {sum(pos)}/{len(pos)} | {diff} |")
