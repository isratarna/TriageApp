"""T2: word error rate of the offline recogniser against the dataset transcript (Gemini / YouTube captions, not a human
reference), and its decode time, on the scored test calls. Prints a markdown table; no call text is printed.
Usage: python experiments/t2_wer.py > runs/t2/wer.md
"""
import csv
import io
import json
import re
import subprocess
import unicodedata

import numpy as np

REPO = "C:/Users/User/Downloads/doctor patient convo dataset"


def words(s):
    s = unicodedata.normalize("NFC", s or "")
    return re.findall(r"\w+", s.lower())


def edits(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[len(b)]


assert edits("a b c".split(), "a x c d".split()) == 2
if __name__ == "__main__":  # words() and edits() are imported by asr_reference.py; only the script itself reads test calls
    calls = [json.loads(x) for x in open("data/real/calls.jsonl", encoding="utf-8")]
    test = {c["id"] for c in calls if c["split"] == "test" and not c.get("silver_skip")}
    git = lambda p: subprocess.run(["git", "-C", REPO, "show", f"origin/main:{p}"], capture_output=True, check=True).stdout.decode("utf-8-sig")
    rows = [r for r in csv.DictReader(io.StringIO(git("work/local_asr.csv"))) if r["call_id"] in test]
    e = n = 0
    dec, per = [], []
    for r in rows:
        ref, hyp = words(r["transcript_dataset"]), words(r["transcript_local"])
        k = edits(ref, hyp)
        e, n = e + k, n + len(ref)
        per.append(k / max(1, len(ref)))
        dec.append(json.loads(git(f"work/local_asr/{r['call_id']}.json"))["decode_sec"])
    print(f"| Calls | Reference words | WER (pooled) | WER per call, median [IQR] | Decode s per call, median [p90] |")
    print("|---|---|---|---|---|")
    print(f"| {len(rows)} | {n} | {e / n:.3f} | {np.median(per):.3f} [{np.percentile(per, 25):.3f}, {np.percentile(per, 75):.3f}] | "
          f"{np.median(dec):.1f} [{np.percentile(dec, 90):.1f}] |")
