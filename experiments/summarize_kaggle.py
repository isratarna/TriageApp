"""One table from a Kaggle results folder: python experiments/summarize_kaggle.py runs/kaggle-<kernel>/results
Primary development metric: macro-F1 of laya-ft on gen-dev (clean); also accuracy on stated findings."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for m in sorted(root.glob("runs/bench/*/metrics.json")):
    job, bench_set = m.parent.name.split("--")
    for key, v in json.loads(m.read_text(encoding="utf-8")).items():
        reader, cond = key.split("|")
        rows.append((job, bench_set, reader, cond, v["macro_f1"], v["accuracy_discussed"],
                     v["false_absent_rate"], v["missed_present_rate"]))
print("| job | set | reader | condition | macro-F1 | acc. stated | false absent | missed present |")
print("|---|---|---|---|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(r[:4]) + " | " + " | ".join(f"{x:.3f}" for x in r[4:]) + " |")
