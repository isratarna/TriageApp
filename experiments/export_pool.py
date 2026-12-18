"""Copy judged gen-pool calls into data/train_bn/pool.jsonl (committed, read by finetune --extra-calls and
bench --set gen-dev) and write data/train_bn/manifest.json.
Usage: python experiments/export_pool.py runs/gen/pool-v1"""
import collections
import hashlib
import json
import sys
from pathlib import Path

src = Path(sys.argv[1])
out = Path("data/train_bn")
out.mkdir(parents=True, exist_ok=True)
read = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x]
kept = read(src / "judged.jsonl")
log = read(src / "judged.log.jsonl")
generated = read(src / "calls.jsonl")
rejected = read(src / "rejects.jsonl")
# file order is generation order, which is random over specifications: the first N give nested subsets
order = {c["id"]: i for i, c in enumerate(generated)}
kept.sort(key=lambda c: order[c["id"]])
# optional second judge (gpt-oss-120b, 2026-12-11): run over the kept calls; a call stays only if it agrees too
log2_path = src / "judged2.log.jsonl"
log2 = read(log2_path) if log2_path.exists() else []
if log2:
    second = {x["id"]: x for x in log2}
    missing = [c["id"] for c in kept if c["id"] not in second]
    assert not missing, f"second judge has not read {len(missing)} kept calls (e.g. {missing[:3]}); rerun gen-judge"
    first_kept = len(kept)
    kept = [{**c, "judge2": second[c["id"]]["judge"]} for c in kept if not second[c["id"]]["diff"]]
for c in kept:
    c.pop("dropped_quantities", None)
text = "\n".join(json.dumps(c, ensure_ascii=False) for c in kept) + "\n"
(out / "pool.jsonl").write_text(text, encoding="utf-8")
judged = {x["id"]: x for x in log}
count = lambda key: dict(collections.Counter(key(c) for c in kept).most_common())
manifest = {
    "source": str(src),
    "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    "attempts": len(generated) + len(rejected),
    "passed_generator_checks": len(generated),
    "judged": len(judged),
    "kept": len(kept),
    "split": count(lambda c: c["split"]),
    "second_judge": ({"judge": sorted({x["judge"] for x in log2}), "read": first_kept, "kept": len(kept),
                      "most_disputed": dict(collections.Counter(f for x in log2 for f in x["diff"]).most_common(8))}
                     if log2 else None),
    "by_judge_kept_of_judged": {j: [sum(1 for x in log if x["judge"] == j and not x["diff"]),
                                    sum(1 for x in log if x["judge"] == j)] for j in sorted({x["judge"] for x in log})},
    "variety": count(lambda c: c["variant"]),
    "pattern": count(lambda c: c["structures"][0]),
    "generator": sorted({(c["gen"]["model"], c["gen"]["model_version"]) for c in kept}),
    "prompt_sha256": sorted({c["gen"]["prompt_sha256"] for c in kept}),
    "spend_usd_total_generation_and_judging": json.loads(Path("runs/gen/cost.json").read_text())["spent_usd"],
    "labels": "by construction from code-sampled specifications; a call is kept only if a judge of another model "
              "family, reading the call without the specification, states all 23 three-way findings identically; "
              "with second_judge set, gpt-oss-120b must also state all 23 identically",
    "known_limits": "regional-dialect calls are LLM-styled, not native; residual label errors exist (judge and "
                    "generator can share a mistake); estimate the rate with a human review sample",
    "never": "real calls are never in this file (PI rule, 2026-12-09)",
}
(out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: manifest[k] for k in ("attempts", "passed_generator_checks", "judged", "kept", "split",
                                           "by_judge_kept_of_judged", "second_judge")}, indent=1))
