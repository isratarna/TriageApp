"""Bar chart of real-test macro-F1 [95% CI], clean condition, from the final_table.py markdown output.

Usage: python experiments/test_figure.py runs/final-table-real-test-fig2.md docs/figures/test_results.png
(final-table-real-test-fig2.md = r3n rows + the other readers; r3 renamed laya-ft-r3.)
"""
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"jev": "Jev (hosted)", "jev-smart": "Jev + layer", "laya-ft": "Laya final (ours)",
         "laya-ft-smart": "Laya final + layer (ours)", "laya-ft-r3": "Laya r3, tested first (ours)", "lexical": "Lexical layer", "laya": "Laya zero-shot",
         "llm-deepseek-v4.1-flash-noreason": "DeepSeek V4.1 Flash", "llm-qwen4-35b-a3b": "Qwen4 35B-A3B",
         "llm-phi4": "Phi-4", "llm-claude-haiku-5.5": "Claude Haiku 5.5"}
rows = []
for line in open(sys.argv[1], encoding="utf-8"):
    m = re.match(r"\| (\S+) \| clean \| \d+ \| ([\d.]+) \[([\d.]+), ([\d.]+)\]", line)
    if m:
        rows.append((m[1], *map(float, m.groups()[1:])))
assert rows, "no clean rows parsed"
rows.sort(key=lambda r: r[1])
fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=200)
for i, (r, f, lo, hi) in enumerate(rows):
    ours = r.startswith("laya-ft")
    ax.barh(i, f, color="#2f6db3" if ours else "#b9c3cf", height=0.65)
    ax.errorbar(f, i, xerr=[[f - lo], [hi - f]], color="#222", capsize=2, lw=0.8)
    ax.text(0.015, i, f"{f:.3f}", va="center", fontsize=6.5, color="white" if ours else "#222")
ax.set_yticks(range(len(rows)), [NAMES.get(r[0], r[0]) for r in rows], fontsize=7)
ax.set_xlim(0, 1)
ax.set_xlabel("Macro-F1 on 110 real test calls (95% CI)", fontsize=7.5)
ax.tick_params(axis="x", labelsize=7)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(sys.argv[2])
print(len(rows), "bars ->", sys.argv[2])
