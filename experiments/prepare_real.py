"""Step 1 of the real-call pipeline (docs/DEIDENTIFICATION.md): drop identifying fields, apply the local
de-identification layers (src/triage/deid.py, layers 2-4), split by channel, write data/real/calls.jsonl
(git-ignored). Runs on the PI's machine only; nothing here calls a remote service.
Usage: python experiments/prepare_real.py "C:/Users/User/Downloads/doctor patient convo dataset/dataset/all_calls.csv"
Next: python experiments/real_remote.py  (layer 5 name-finder, then turn splitting, both on Azure)

Split (COMPLETION_PLAN D10/D17, by channel so no show is in two splits): dev-A = DD Bangla (120, Kolkata);
dev-B = Bangladesh Television plus the largest other Bangladeshi channels up to 120; test = every other channel,
which keeps all small-channel Kolkata calls in test so both countries are tested.
"""
import collections
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from triage import deid  # noqa: E402

KEEP = ["region", "channel", "category", "duration_sec", "relation", "patient_age", "patient_sex",
        "transcript_source"]  # everything else is dropped (layer 1): name, location, link, video id/title, dates


def split_of(rows):
    by_channel = collections.Counter(r["channel"] for r in rows)
    country = {r["channel"]: r["region"] for r in rows}
    split = {"DD Bangla": "dev-A", "Bangladesh Television": "dev-B"}
    size_b = by_channel["Bangladesh Television"]
    for ch, k in sorted(by_channel.items(), key=lambda x: (-x[1], x[0])):
        if ch in split:
            continue
        if country[ch] == "BD" and size_b + k <= 120:
            split[ch], size_b = "dev-B", size_b + k
        else:
            split[ch] = "test"
    return split


def main(src):
    rows = list(csv.DictReader(open(src, encoding="utf-8-sig")))
    assert len(rows) == 354, f"expected the 354 usable calls, got {len(rows)}"
    split, protect = split_of(rows), deid.protected_words()
    out = []
    for r in rows:
        text, n = deid.local(r["transcript_bn"], r, protect)
        out.append({"id": r["call_id"], "split": split[r["channel"]], **{k: r[k] for k in KEEP},
                    "text": text, "deid": dict(n)})
    dst = Path("data/real/calls.jsonl")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in out), encoding="utf-8")
    count = collections.Counter((c["split"], c["region"]) for c in out)
    total = sum((collections.Counter(c["deid"]) for c in out), collections.Counter())
    print(json.dumps({"calls": len(out), "split_region": {f"{s}/{g}": k for (s, g), k in sorted(count.items())},
                      "replacements_by_layer": dict(sorted(total.items())),
                      "calls_with_a_replacement": sum(bool(c["deid"]) for c in out)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
