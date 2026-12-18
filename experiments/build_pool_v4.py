"""T11 / issue #20: write data/train_bn/pool_v4_{denial,hardneg,long}.jsonl and manifest_v4.json from the generated calls
that both judges kept (runs/gen/pool-v4-<set>/judged-both.jsonl). Long calls outside 1,000-3,000 mmBERT tokens are dropped.
Stops on a duplicate call, a label that differs from the specification, or a call that names a real call id.

Usage: PYTHONPATH=src python experiments/build_pool_v4.py <spend before, USD> <spend after, USD>
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
GEN, OUT, SETS = ROOT / "runs/gen", ROOT / "data/train_bn", ("denial", "hardneg", "long")
SEEDS = {"hardneg": 50, "denial": 51, "long": 52}


def rows(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x]


def key(c):
    return "\n".join(t["text"].strip() for t in c["turns"])


before, after = map(float, sys.argv[1:])
tok = AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-small")
old = [c for f in ("pool.jsonl", "pool_v2.jsonl", "pool_v3.jsonl") for c in rows(OUT / f)]
split_of, seen = {c["id"]: c["split"] for c in old}, {key(c) for c in old}
ids, sets = set(split_of), {}
for s in SETS:
    d = GEN / f"pool-v4-{s}"
    passed, log1 = rows(d / "calls.jsonl"), rows(d / "judged-gptoss120.log.jsonl")
    one, both = rows(d / "judged-gptoss120.jsonl"), rows(d / "judged-both.jsonl")
    kept, n_tok = [], []
    for c in sorted(both, key=lambda c: c["id"]):
        c["judge2"] = "gptoss120"  # `judge` holds llama33, which read last
        n = len(tok(key(c))["input_ids"])
        if s == "long" and not 1000 <= n <= 3000:
            continue
        assert c["id"] not in ids and key(c) not in seen, f"duplicate {c['id']}"
        assert c["labels"] == {f: v[-1][1] for f, v in c["statements"].items()}, f"label {c['id']}"
        if s == "denial":
            spec = c["gen"]["spec"]
            assert split_of[spec["twin_of"]] == c["split"] == "train" and c["labels"][spec["denied"]] == "absent", c["id"]
        ids.add(c["id"])
        seen.add(key(c))
        kept.append(c)
        n_tok.append(n)
    path = OUT / f"pool_v4_{s}.jsonl"
    path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in kept), encoding="utf-8", newline="\n")
    count = lambda f: dict(Counter(f(c) for c in kept).most_common())
    sets[path.name] = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "source": f"runs/gen/pool-v4-{s} (gen-pool --round {s} --seed {SEEDS[s]})",
        "attempts": len(passed) + len(rows(d / "rejects.jsonl")), "passed_code_checks": len(passed),
        "judge_gptoss120": {"read": len(log1), "kept": len(one)},
        "judge_llama33": {"read": len(rows(d / "judged-both.log.jsonl")), "kept": len(both)},
        "kept": len(kept), "split": count(lambda c: c["split"]), "pattern": count(lambda c: c["gen"]["spec"]["pattern"]),
        "variety": count(lambda c: c["variant"]),
        "present": dict(Counter(f for c in kept for f, v in c["labels"].items() if v == "present").most_common()),
        "absent": dict(Counter(f for c in kept for f, v in c["labels"].items() if v == "absent").most_common()),
        "mmbert_tokens": {"min": min(n_tok), "median": sorted(n_tok)[len(n_tok) // 2], "max": max(n_tok),
                          "per_500": {f"{k * 500}-{k * 500 + 499}": v for k, v in sorted(Counter(n // 500 for n in n_tok).items())}},
        "prompt_sha256": sorted({c["gen"]["prompt_sha256"] for c in kept})}
manifest = {"sets": sets, "generator": "gpt-4.1-mini (Azure, 2025-04-14)",
            "spend_usd_generation_and_judging": round(after - before, 2),
            "spend_note": f"runs/gen/cost.json {before} -> {after}; includes any other Azure job of the same hours",
            "labels": "by construction from code-sampled specifications; a call is kept only if gpt-oss-120b and Llama 3.3 70B, "
                      "reading it without the specification, each state all 23 three-way findings identically",
            "never": "real calls are never in these files; only counts of error kinds on the dev sets guided the patterns"}
(OUT / "manifest_v4.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(manifest, ensure_ascii=False, indent=1))
