"""C8 (issue #27): judge each data arm of mmBERT-small against the control by the rules fixed in the issue. Dev sets only.

Seeds 0-2 are averaged as probabilities. Gate on dev-B, 3-LLM vote key, clean text: macro-F1 not down by more than 0.005; mean
p(absent) on gold-absent cells up; absent AUPRC not down; present F1 down by at most 0.01; invented presents on gold-not-discussed
cells up by at most 10%; dev-A macro-F1 not down by more than 0.01. The arm "asrtts" must also raise dev-B macro-F1 on the
recogniser's text. The Opus key is a check and does not decide.

Usage (cwd with runs/): python experiments/arms_table.py <arm>=<bench dir> [<arm>=<bench dir> ...]
  e.g. asrtts=runs/kaggle-c8-asrtts/results/runs/bench ; reads <bench dir>/<arm>-s<k>--real-dev-{a,b}/rows.jsonl
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from rescore_opus import STATES, opus  # same folder
from select_model import f1
from triage import evaluate as ev

CLEAN, ASR = ("mmbs", "runs/kaggle-c8-mmbs/runs/bench"), ("t24-mmbs", "runs/kaggle-t24-mmbs-asr/runs/bench")


def load(name, root, split, cond, key):
    seeds, row = [], {}
    for k in range(3):
        seeds.append({})
        for x in map(json.loads, open(Path(root) / f"{name}-s{k}--real-dev-{split}" / "rows.jsonl", encoding="utf-8")):
            c = (x["case"], x["finding"])
            if x["condition"] == cond and (key is None or c in key):
                row[c] = {**x, "y": x["y"] if key is None else STATES.index(key[c])}
                seeds[-1][c] = x["p"]
    assert row and all(s.keys() == row.keys() for s in seeds), (name, split, cond)
    return {c: {**r, "p": list(np.mean([s[c] for s in seeds], 0))} for c, r in row.items()}, [
        f1([{**r, "p": s[c]} for c, r in row.items()]) for s in seeds]


def auprc(score, hit):
    """Average precision; tied scores count as one step."""
    score, hit = np.asarray(score), np.asarray(hit, float)
    o = np.argsort(-score, kind="stable")
    tp, last = np.cumsum(hit[o]), np.append(np.diff(score[o]) != 0, True)
    tp, n = tp[last], (np.arange(len(hit)) + 1)[last]
    return float(np.sum(np.diff(np.append(0, tp)) * tp / n) / hit.sum())


def gates(rows):
    P, y = np.array([r["p"] for r in rows]), np.array([r["y"] for r in rows])
    top = P.argmax(1)
    tp = ((top == 0) & (y == 0)).sum()
    return {"F1": f1(rows), "p(absent)": float(P[y == 1, 1].mean()), "AUPRC absent": auprc(P[:, 1], y == 1),
            "F1 present": float(2 * tp / ((top == 0).sum() + (y == 0).sum())), "invented": int(((top == 0) & (y == 2)).sum())}


def versus(a, b):
    assert a.keys() == b.keys()
    d = ev.cluster_ci([{"card": k[0], "a": a[k], "b": b[k]} for k in sorted(a)],
                      lambda u: f1([x["a"] for x in u]) - f1([x["b"] for x in u]), 2000, 0)
    return "{:+.3f} [{:+.3f}, {:+.3f}]".format(d["estimate"], *d["ci95"]), d["estimate"]


def main(arms):
    for title, key in (("3-LLM vote key (decides)", None), ("Opus key (check)", opus())):
        print(f"\n**{title}**\n\n| Arm | Dev-B F1 | Single seeds | Minus control [95% CI] | p(absent) | AUPRC absent | F1 present | Invented presents | "
              "Dev-A F1 | Minus control [95% CI] | Dev-B, recogniser's text | Minus control [95% CI] | Dev-A, recogniser's text |\n|" + "---|" * 13)
        base = {(s, c): load(*(CLEAN if c == "clean" else ASR), s, c, key) for s in "ba" for c in ("clean", "local-asr")}
        g0, verdicts = gates(list(base["b", "clean"][0].values())), []
        for name, root in [("control", None), *arms]:
            got = base if root is None else {(s, c): load(name, root, s, c, key) for s, c in base}
            g, (dB, b), (dA, a), (dR, r) = (gates(list(got["b", "clean"][0].values())),
                                            *(versus(got[k][0], base[k][0]) for k in (("b", "clean"), ("a", "clean"), ("b", "local-asr"))))
            F = {k: f1(list(v[0].values())) for k, v in got.items()}
            if root is None:
                dB = dA = dR = "reference"
            print(f"| {name} | {g['F1']:.3f} | {' / '.join(f'{x:.3f}' for x in got['b', 'clean'][1])} | {dB} | {g['p(absent)']:.3f} | {g['AUPRC absent']:.3f} | "
                  f"{g['F1 present']:.3f} | {g['invented']} | {F['a', 'clean']:.3f} | {dA} | {F['b', 'local-asr']:.3f} | {dR} | {F['a', 'local-asr']:.3f} |")
            if root:
                bad = [t for t, ok in (("dev-B F1", b >= -0.005), ("p(absent)", g["p(absent)"] > g0["p(absent)"]),
                                       ("AUPRC absent", g["AUPRC absent"] >= g0["AUPRC absent"]), ("F1 present", g["F1 present"] >= g0["F1 present"] - 0.01),
                                       ("invented presents", g["invented"] <= 1.1 * g0["invented"]), ("dev-A F1", a >= -0.01),
                                       ("recogniser's text", "asrtts" not in name or r > 0)) if not ok]
                verdicts.append(f"- {name}: " + ("passes every gate" if not bad else "fails on " + ", ".join(bad)))
        print("\n" + "\n".join(verdicts))


if __name__ == "__main__":
    assert abs(auprc([.9, .8, .7, .6], [1, 0, 1, 0]) - (1 + 2 / 3) / 2) < 1e-9 and auprc([.5, .5], [1, 0]) == 0.5
    main([a.split("=", 1) for a in sys.argv[1:]])
