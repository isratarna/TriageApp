"""T1 (docs/PLAN_V2.md): re-score saved reader outputs against the Claude Opus 5.5 answer key. No reader is run again,
so this is not a new test read. Writes runs/opus-key/<run dir name>/rows.jsonl (same rows, gold y from Opus) and prints
Opus-vs-vote agreement (Cohen's kappa, per-state counts) on the rows' cells.

Usage: python experiments/rescore_opus.py <run dir> [<run dir> ...]
Then:  python experiments/final_table.py --set real-test --ref jev runs/opus-key/<dir> ...
Opus labels: dataset repo origin/main annotated_using_claude/annotations.jsonl (read with git show; never training data).
"""
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from triage.safety import STATES

DATA = Path(os.environ.get("TRIAGE_DATASET_REPO", "C:/Users/User/Downloads/doctor patient convo dataset"))
OUT = Path("runs/opus-key")


def opus():
    txt = subprocess.run(["git", "-C", str(DATA), "show", "origin/main:annotated_using_claude/annotations.jsonl"],
                         capture_output=True, check=True).stdout.decode("utf-8")
    return {(r["call_id"], f): v["state"] for r in map(json.loads, filter(None, txt.splitlines()))
            for f, v in r["findings"].items()}


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[s] * cb[s] for s in ca) / n / n
    return (po - pe) / (1 - pe), po


if __name__ == "__main__":
    key = opus()
    for d in map(Path, sys.argv[1:]):
        rows, cells, miss = [], {}, 0
        for line in open(d / "rows.jsonl", encoding="utf-8"):
            r = json.loads(line)
            s = key.get((r["case"], r["finding"]))
            if s is None:
                miss += 1
                continue
            cells[(r["set"], r["case"], r["finding"])] = (STATES[r["y"]], s)
            rows.append({**r, "y": STATES.index(s)})
        (OUT / d.name).mkdir(parents=True, exist_ok=True)
        (OUT / d.name / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                                 encoding="utf-8")
        k, po = kappa(list(cells.values()))
        print(f"{d.name}: {len(rows)} rows ({miss} without an Opus label), {len(cells)} cells; vote vs Opus "
              f"kappa {k:.3f}, raw agreement {po:.3f}; vote {dict(Counter(a for a, _ in cells.values()))}, "
              f"Opus {dict(Counter(b for _, b in cells.values()))}")
