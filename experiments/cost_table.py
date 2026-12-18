"""Cost table for the paper (Section 6.6): per-call cost of every reader, one-time data costs, training time.

Usage: python experiments/cost_table.py > runs/cost-table.md

Sources: logs/calls.jsonl (tokens of every logged model call), prices as recorded in code
(experiments/llm_readers.py READERS, src/triage/gen_pool.py PRICES/JUDGE_PRICES), Jev's billed cost from
runs/bench/baselines--real-test/metrics.json, Laya latency from the paper (Section 6.6), training seconds from
runs/kaggle-laya-r3n/models/r3n-s*/training_manifest.json (final model r3n). Hosted-reader costs are tokens x listed price, averaged over
every logged call of that reader (dev-A, dev-B and test runs together), not billed amounts.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from triage.gen_pool import PRICES, JUDGE_PRICES  # noqa: E402
from llm_readers import READERS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

tok = defaultdict(lambda: [0, 0, 0])  # backend -> calls, input tokens, output tokens
for line in open(ROOT / "logs" / "calls.jsonl", encoding="utf-8", errors="replace"):
    try:
        r = json.loads(line)
    except ValueError:
        continue
    if r.get("model"):  # entries without a model are failed requests
        t = tok[r["backend"]]
        t[0] += 1
        t[1] += r.get("input_tokens") or 0
        t[2] += r.get("output_tokens") or 0


def usd(n_in, n_out, price):
    return (n_in * price[0] + n_out * price[1]) / 1e6


print("## Per-call reading cost (USD per 1,000 calls)\n")
print("| Reader | Runs on | Logged calls | Mean in/out tokens | USD per 1,000 calls |")
print("|---|---|---|---|---|")
jev = json.load(open(ROOT / "runs/bench/baselines--real-test/metrics.json"))
print(f"| Jev | hosted | 110 (test, billed) | - | {jev['jev|clean']['engineering']['cost_usd'] / 110 * 1000:.3f} |")
print(f"| Jev + layer | hosted | 110 (test, billed) | - | "
      f"{jev['jev-smart|clean']['engineering']['cost_usd'] / 110 * 1000:.3f} |")
for name in ("phi4", "deepseek-v4.1-flash-noreason", "claude-haiku-5.5", "qwen4-35b-a3b"):
    n, i, o = tok[f"llm-reader-{name}"]
    where = "Azure" if READERS[name]["provider"] == "azure" else "OpenRouter"
    print(f"| {name} | {where} | {n} | {i // n}/{o // n} | {usd(i, o, READERS[name]['price']) / n * 1000:.3f} |")
print("| Laya (ours), lexical layer | local | - | - | 0 (no fee; GPU time below) |\n")

print("## One-time costs (logged tokens x listed price)\n")
print("| Item | Model | Logged calls | USD |")
print("|---|---|---|---|")
items = [("Training-call writing", "llm-azure", "gpt-4.1-mini", PRICES["gpt-4.1-mini"]),
         ("Training-call judge 1 (after Gemini free tier)", "llm-judge", "llama33", JUDGE_PRICES["llama33"]),
         ("Real-call de-identification name-finder", "llm-azure-real-deid", "gpt-4.1-mini", PRICES["gpt-4.1-mini"]),
         ("Real-call turn splitting", "llm-azure-real-turns", "gpt-4.1-mini", PRICES["gpt-4.1-mini"]),
         ("Real-call labels, labeller 1", "llm-azure-real-labels", "gpt-4.1-mini", PRICES["gpt-4.1-mini"]),
         ("Real-call labels, labeller 2", "llm-judge-real-labels", "llama33", JUDGE_PRICES["llama33"]),
         ("Real-call labels, labeller 3", "llm-judge-real-labels", "gptoss120", JUDGE_PRICES["gptoss120"])]
judge = defaultdict(lambda: [0, 0, 0])  # judge logs share a backend; split them by model
for line in open(ROOT / "logs" / "calls.jsonl", encoding="utf-8", errors="replace"):
    try:
        r = json.loads(line)
    except ValueError:
        continue
    if r.get("backend", "").startswith("llm-judge") and r.get("model"):
        j = judge[(r["backend"], r["model"])]
        j[0] += 1
        j[1] += r.get("input_tokens") or 0
        j[2] += r.get("output_tokens") or 0
for label, backend, model, price in items:
    n, i, o = judge[(backend, model)] if backend.startswith("llm-judge") else tok[backend]
    print(f"| {label} | {model} | {n} | {usd(i, o, price):.2f} |")
n, i, o = judge[("llm-judge", "gptoss120")]
print(f"| Training-call judge 2 | gptoss120 | {n} | {usd(i, o, JUDGE_PRICES['gptoss120']):.2f} |\n")

print("## Training time (final model r3n: round 3 + noisy copies; seed 2 failed at the end, time not logged)\n")
secs = [json.load(open(p))["train_seconds"]
        for p in sorted(ROOT.glob("runs/kaggle-laya-r3n/models/r3n-s*/training_manifest.json"))]
print(f"Finished seeds: {len(secs)}; seconds per seed on one Tesla T4: {', '.join(f'{s:.0f}' for s in secs)}; "
      f"total {sum(secs) / 3600:.2f} GPU-hours.")
