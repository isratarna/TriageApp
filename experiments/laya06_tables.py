"""T21 step 3: what Laya 0.6's long-call modes and confidence gate give on the real dev calls (saved rows, no model call).

Table 1: each mode against the 1,024-token cut. Only calls over 700 tokens were scored again (--over 700 in laya06_rows.py);
shorter calls fit every mode and keep the cut's rows.
Table 2: the gate. Laya calls an answer uncertain when max(p) is under min_confidence. The limit for each target share is
chosen on dev-A and applied unchanged to dev-B. "Calls": the whole call goes to review if any of its answers is uncertain.

Usage: python experiments/laya06_tables.py <folder with r3n-s0--laya06*--real-dev-a|b>     (runs/t21, or runs/opus-key after
       experiments/rescore_opus.py on those folders)
"""
import json
import sys
from pathlib import Path

import numpy as np

from select_model import f1  # same folder
from triage import evaluate as ev

NAME = "r3n-s0--laya06"
MODES = [("max_len 2048", "-2048"), ("max_len 8192", "-8192"), ("predict_long", "-long")]
KEEP = [1.0, 0.95, 0.9, 0.8, 0.7, 0.5]


def load(d, *readers):
    """(case, finding) -> row; with readers, only their rows (a file can hold more than one reader)"""
    rows = [json.loads(x) for x in open(Path(d, "rows.jsonl"), encoding="utf-8")]
    rows = [r for r in rows if not readers or r["reader"] in readers]
    assert all(r["set"] in ("real-dev-a", "real-dev-b") for r in rows)  # never the test split
    return {(r["case"], r["finding"]): r for r in rows}


def diff(cut, new, B=2000):
    """-> (F1 cut, F1 new, lo, hi) of the paired call-level bootstrap of new - cut"""
    units = [{"card": k[0], "a": new[k], "b": cut[k]} for k in sorted(cut)]
    ci = ev.cluster_ci(units, lambda us: f1([u["a"] for u in us]) - f1([u["b"] for u in us]), B, 0)["ci95"]
    return f1(list(cut.values())), f1(list(new.values())), *ci


def conf(rows, by_call):
    """(case, finding) -> confidence: the answer's own max(p), or the lowest one in its call"""
    c = {k: max(r["p"]) for k, r in rows.items()}
    if by_call:
        low = {}
        for (case, _), v in c.items():
            low[case] = min(v, low.get(case, 1.0))
        c = {k: low[k[0]] for k in c}
    return c


def limit(conf_a, keep, by_call):
    """The min_confidence that keeps at least `keep` of the dev-A answers (or calls)."""
    v = sorted(({k[0]: x for k, x in conf_a.items()} if by_call else conf_a).values(), reverse=True)
    return v[int(np.ceil(keep * len(v))) - 1]


def main(root):
    cut = {s: load(f"{root}/{NAME}--real-dev-{s}") for s in "ab"}
    both = {**cut["a"], **cut["b"]}
    print("| Mode | Calls | Set | F1 cut | F1 mode | Difference [95% CI] | Answers changed |\n|---|---|---|---|---|---|---|")
    for label, tag in MODES:
        new = {**load(f"{root}/{NAME}{tag}--real-dev-a"), **load(f"{root}/{NAME}{tag}--real-dev-b")}
        assert new.keys() <= both.keys()
        for group, keep in [("over 1,024 tokens", lambda r: r["tokens"] > 1024), ("all dev", lambda r: True)]:
            c = {k: r for k, r in both.items() if keep(r)}
            n = {k: new.get(k, r) for k, r in c.items()}
            a, b, lo, hi = diff(c, n)
            moved = sum(np.argmax(c[k]["p"]) != np.argmax(n[k]["p"]) for k in c)
            print(f"| {label} | {len({k[0] for k in c})} | {group} | {a:.3f} | {b:.3f} | {b - a:+.3f} [{lo:+.3f}, {hi:+.3f}] | {moved} of {len(c)} |")
    print("\n| Gate on | Target kept (dev-A) | min_confidence | dev-B kept | dev-B F1 kept | dev-B F1 sent to review |\n|---|---|---|---|---|---|")
    for what, by_call in (("answers", False), ("calls", True)):
        ca, cb = conf(cut["a"], by_call), conf(cut["b"], by_call)
        for keep in KEEP:
            t = limit(ca, keep, by_call) if keep < 1 else 0.0
            kept = [r for k, r in cut["b"].items() if cb[k] >= t]
            sent = [r for k, r in cut["b"].items() if cb[k] < t]
            share = len({r["case"] for r in kept}) / len({k[0] for k in cb}) if by_call else len(kept) / len(cb)
            print(f"| {what} | {keep:.0%} | {t:.3f} | {share:.1%} | {f1(kept):.3f} | " + (f"{f1(sent):.3f} |" if sent else "none |"))


if __name__ == "__main__":
    a = {("c1", "f"): .9, ("c1", "g"): .5, ("c2", "f"): .8, ("c2", "g"): .7}  # self-check of the gate
    assert limit(a, .5, False) == .8 and conf({k: {"p": [v, 1 - v, 0]} for k, v in a.items()}, True)[("c1", "f")] == .5
    main(sys.argv[1])
