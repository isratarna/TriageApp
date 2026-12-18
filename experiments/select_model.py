"""Pick the final Laya model on a real dev set from bench rows (no model calls).

Each arm = recipe x reader (laya-ft, laya-ft-smart). Seeds of one recipe (<recipe>-s<k>) are averaged per
(call, finding) probability, as the plan says. Every arm is compared with the best one by a call-level paired
bootstrap of the macro-F1 difference. Jev and lexical rows from a baselines run are added as references.

Usage: python experiments/select_model.py <dir with <model>--<set> bench folders> [--set real-dev-b]
                                         [--baselines runs/bench/baselines--real-dev-b] [--B 2000]
                                         [--condition clean] [--ref jev]
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from triage import evaluate as ev  # noqa: E402


COND = "clean"


def load(path, readers):
    out = defaultdict(dict)  # reader -> (case, finding) -> row
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["reader"] in readers and r["condition"] == COND:
            out[r["reader"]][(r["case"], r["finding"])] = r
    return out


def f1(rows):
    return ev.macro_f1(ev.confusion(*ev.arrays(rows)))


def acc_stated(rows):
    P, y = ev.arrays(rows)
    d = y != 2
    return float((P.argmax(1)[d] == y[d]).mean())


def main():
    a = argparse.ArgumentParser()
    a.add_argument("root")
    a.add_argument("--set", default="real-dev-b")
    a.add_argument("--baselines")
    a.add_argument("--B", type=int, default=2000)
    a.add_argument("--condition", default="clean")
    a.add_argument("--ref", help="compare every arm with this arm (e.g. jev) instead of the best Laya arm")
    a = a.parse_args()
    global COND
    COND = a.condition
    seeds = defaultdict(list)  # (recipe, reader) -> [rows by key]
    for d in sorted(Path(a.root).glob(f"*--{a.set}")):
        model = d.name.split("--")[0]
        recipe = re.sub(r"-s\d+$", "", model)
        for reader, rows in load(d / "rows.jsonl", {"laya-ft", "laya-ft-smart"}).items():
            seeds[(recipe, reader)].append(rows)
    arms = {}
    for (recipe, reader), runs in seeds.items():
        keys = sorted(set.intersection(*(set(r) for r in runs)))
        arms[f"{recipe} {reader} ({len(runs)} seed{'s' * (len(runs) > 1)})"] = {
            k: {**runs[0][k], "p": list(np.mean([r[k]["p"] for r in runs], 0))} for k in keys}
        if len(runs) > 1:
            arms[f"{recipe} {reader} (seed 0)"] = runs[0]
    base = a.baselines or f"runs/bench/baselines--{a.set}"
    if Path(base, "rows.jsonl").exists():
        for reader, rows in load(Path(base, "rows.jsonl"), {"jev", "jev-smart", "lexical"}).items():
            arms[reader] = rows
    score = {n: f1(list(r.values())) for n, r in arms.items()}
    best = a.ref or max((n for n in arms if "laya" in n), key=score.get)
    print(f"{a.set} ({COND}): {len(arms)} arms; paired call-level bootstrap (B={a.B}) of macro-F1 vs {best}\n")
    print("| arm | macro-F1 | acc. stated | diff. vs reference [95% CI] |\n|---|---|---|---|")
    for n in sorted(arms, key=score.get, reverse=True):
        keys = sorted(arms[n].keys() & arms[best].keys())
        units = [{"card": k[0], "a": arms[n][k], "b": arms[best][k]} for k in keys]
        ci = ev.cluster_ci(units, lambda us: f1([u["a"] for u in us]) - f1([u["b"] for u in us]), a.B, 0)
        lo, hi = ci["ci95"]
        print(f"| {n} | {score[n]:.3f} | {acc_stated(list(arms[n].values())):.3f} | "
              + ("reference" if n == best else f"{ci['estimate']:+.3f} [{lo:+.3f}, {hi:+.3f}]") + " |")


if __name__ == "__main__":
    main()
