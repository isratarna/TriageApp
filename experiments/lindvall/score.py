"""Score every method on the Lindvall-lab benchmark the way the benchmark does (precision / recall / accuracy / F1 per
task, a missing answer is dropped as in its metrics.py), with 95% CIs from a bootstrap over interviews (`source`,
1,000 resamples), Jev-minus-method differences on the same resamples, and a latency table. Writes runs/lindvall/results.md.
"""
import ast
import csv
import json
from pathlib import Path

import numpy as np

from bench import DATA, OUT, SYMPTOMS, key, load

NAMES = [key(s) for s in SYMPTOMS]
PUBLISHED = {"gpt_4_1_2025_04_14": "GPT-4.1", "gpt_4_1_mini_2025_04_14": "GPT-4.1 mini",
             "gpt_4_1_nano_2025_04_14": "GPT-4.1 nano", "gpt_4o_mini_2024_07_18": "GPT-4o mini",
             "meta_llama/Llama_3_3_70B_Instruct_Turbo": "Llama 3.3 70B",
             "meta_llama/Meta_Llama_3_1_8B_Instruct_Turbo": "Llama 3.1 8B",
             "meta_llama/Llama_3_2_3B_Instruct_Turbo": "Llama 3.2 3B",
             "deepseek_ai/DeepSeek_V3": "DeepSeek-V3", "moonshotai/Kimi_K2_Instruct": "Kimi K2"}
OURS = {"rules": "Rules: medspaCy matching", "rules-context": "Rules: medspaCy + ConText",
        "tfidf-lr": "TF-IDF + logistic regression", "clinicalbert": "Bio_ClinicalBERT (fine-tuned)"}
KAGGLE = OUT / "kaggle-baselines"


def gold(task):
    rows = load(task)
    if task == "status":
        return rows, np.array([[r["label"] == "Positive"] for r in rows], float)
    sets = [{key(x) for x in r["label"].split(";")} for r in rows]
    return rows, np.array([[n in s for n in NAMES] for s in sets], float)


def published(task):
    """{model: array (n, k) of 0/1 or nan}; the benchmark's own parse rules (src/utils.py)."""
    with open(DATA / f"{task}_responses_all.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for col, name in PUBLISHED.items():
        if task == "status":
            v = [r[f"pred_status_{col}"] for r in rows]
            out[name] = np.array([[1.0 if x == "True" else 0.0 if x == "False" else np.nan] for x in v])
        else:
            arr = []
            for r in rows:
                try:
                    d = {key(k): v for k, v in ast.literal_eval(r[f"response_detail_{col}"]).items()}
                    arr.append([float(d[n]) if isinstance(d.get(n), bool) else np.nan for n in NAMES])
                except (ValueError, SyntaxError, AttributeError):
                    arr.append([np.nan] * len(NAMES))
            out[name] = np.array(arr)
    return out


def jev(task, k, suffix=""):
    P = np.full((len(load(task)), k), np.nan)
    path = OUT / f"jev-{task}{suffix}.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        P[r["i"]] = [r["p"][n] for n in (["status"] if task == "status" else NAMES)]
    return (P >= 0.5).astype(float) * np.where(np.isnan(P), np.nan, 1)


def ours(task):
    out = {}
    for m, name in OURS.items():
        p = KAGGLE / f"preds-{m}-{task}.csv"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                rows = sorted(csv.DictReader(f), key=lambda r: int(r["i"]))
            cols = ["status"] if task == "status" else NAMES
            out[name] = np.array([[float(float(r[c]) >= 0.5) for c in cols] for r in rows])
    return out


AZURE_FULL = {"gptoss120": "gpt-oss-120b (Azure, run by us; reasoning low)", "phi4": "Phi-4 (Azure, run by us)"}


def azure_full(task):
    """T4c rows: Azure deployments run by us on every excerpt (bench.py full <dep>); missing/unparsed = nan."""
    cols = ["status"] if task == "status" else NAMES
    out = {}
    for dep, name in AZURE_FULL.items():
        recs = _last(OUT / f"azure-{dep}-{task}.jsonl")
        if recs:
            def row(i):
                a = (recs.get(i) or {}).get("ans")
                while isinstance(a, dict) and len(a) == 1 and isinstance(next(iter(a.values())), dict):
                    a = next(iter(a.values()))  # gpt-oss sometimes nests the object under a stray key ("final{")
                if not isinstance(a, dict):
                    return [np.nan] * len(cols)
                a = {key(k): v for k, v in a.items()}
                return [float(bool(a[c])) if isinstance(a.get(c), bool) else np.nan for c in cols]
            out[name] = np.array([row(i) for i in range(len(load(task)))])
    return out


def prf(y, p):
    """Pooled over all cells; missing predictions dropped (benchmark: mask on NaN)."""
    m = ~np.isnan(p)
    y, p = y[m].astype(bool), p[m].astype(bool)
    tp, fp, fn = (y & p).sum(), (~y & p).sum(), (y & ~p).sum()
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else np.nan
    return prec, rec, (y == p).mean(), f1


def macro_f1(y, p):
    return np.nanmean([prf(y[:, j], p[:, j])[3] for j in range(y.shape[1])])


def named(y, p, idx):
    """Micro-F1 over the 16 named symptoms only: Jev's 'other' question spelled out "any symptom other than [the 16]",
    the benchmark's LLM prompt only said 'other', so this column removes that wording difference."""
    y, p = y[:, :-1], p[:, :-1]
    lo, hi = ci([prf(y[b], p[b])[3] for b in idx])
    return f"{prf(y, p)[3]:.3f} [{lo:.3f}, {hi:.3f}]"


def boot_index(rows, n=1000, seed=0):
    src = np.array([r["source"] for r in rows])
    groups = {s: np.flatnonzero(src == s) for s in np.unique(src)}
    keys, rng = list(groups), np.random.default_rng(seed)
    return [np.concatenate([groups[keys[j]] for j in rng.integers(0, len(keys), len(keys))]) for _ in range(n)]


def ci(vals):
    v = np.array([x for x in vals if not np.isnan(x)])
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def latency():
    rows = []
    for p in sorted(OUT.glob("timing-*.jsonl")):
        name = p.stem[len("timing-"):]
        if not name.startswith("openrouter-"):  # pre-rule OpenRouter timings: reference only (docs/decisions.md)
            recs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
            for task in ("status", "detail"):
                ms = [r["ms"] for r in recs if r["task"] == task and r["ms"] is not None]
                if ms:
                    rows.append((name, task, "hosted API from the laptop (network included)", np.median(ms),
                                 np.percentile(ms, 90), len(ms)))
    t = KAGGLE / "timing.json"
    if t.exists():
        for k, v in json.loads(t.read_text()).items():
            m, task, hw = k.split("/")
            rows.append((m, task, f"Kaggle {hw.upper()}", v["median_ms"], v["p90_ms"], v["n"]))
    t = OUT / "kaggle-llm-timing" / "llm_timing.jsonl"
    if t.exists():
        recs = [json.loads(l) for l in t.read_text(encoding="utf-8").splitlines()]
        for m in sorted({r["model"] for r in recs}):
            for task in ("status", "detail"):
                ms = [r["ms"] for r in recs if r["model"] == m and r["task"] == task and not r["warmup"]]
                if ms:
                    rows.append((m, task, "self-hosted, Kaggle 2x T4 fp16", np.median(ms), np.percentile(ms, 90),
                                 len(ms)))
    return rows


NOISY = OUT / "noisy"
KAGGLE_NOISY = OUT / "kaggle-noisy"
COND_NAMES = {"asr15": "simulated recognition errors, 15% WER (noise_en.py)",
              "lay": "lay wording from the Consumer Health Vocabulary, patient turns (lay_en.py)"}


def _last(path):
    """{row index: record}, the last successful record per row (failed requests are retried and appended)."""
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "error" not in r:
                out[r["i"]] = r
    return out


def noisy_methods(task, cond, idx):
    """{method: (len(idx), k) array of 0/1/nan} for the quarter subset rows `idx` under a condition."""
    cols = ["status"] if task == "status" else NAMES
    out = {}
    for m in ("rules", "rules-context", "clinicalbert"):
        f = KAGGLE_NOISY / f"noisy-{m}-{cond}-{task}.csv"
        if f.exists():
            with open(f, encoding="utf-8") as fh:
                by = {int(r["i"]): r for r in csv.DictReader(fh)}
            out[OURS[m]] = np.array([[float(float(by[i][c]) >= 0.5) if by[i][c] not in ("", "nan") else np.nan
                                      for c in cols] for i in idx])
    for name, suffix in (("Jev (typed-decision)", ""), ("Jev, 'mentioned' wording (post-hoc)", "-mention")):
        if task == "status" and suffix:
            continue
        recs = _last(OUT / f"jev-{task}{suffix}.jsonl" if cond == "clean" else NOISY / cond / f"jev-{task}{suffix}.jsonl")
        if recs:
            out[name] = np.array([[float(recs[i]["p"][c] >= 0.5) for c in cols] if i in recs else [np.nan] * len(cols)
                                  for i in idx])
    recs = _last(NOISY / cond / f"llama33-{task}.jsonl")
    if recs:
        def row(i):
            a = (recs.get(i) or {}).get("ans")
            if not isinstance(a, dict):
                return [np.nan] * len(cols)
            a = {key(k): v for k, v in a.items()}
            return [float(bool(a[c])) if isinstance(a.get(c), bool) else np.nan for c in cols]
        out["Llama 3.3 70B (Azure, ours)"] = np.array([row(i) for i in idx])
    return out


def noisy_lines():
    sub = json.loads((Path(__file__).parent / "noisy_subset.json").read_text())
    lines = ["## Robustness: quarter subset (66 of 264 interviews), clean vs noisy copies", "",
             "Fixed before any result (docs/PLAN_V2.md, T4). Task 1: F1; task 2: F1 on the 16 named symptoms. Clean = the "
             "same subset rows unchanged (Jev: its full-run answers; ClinicalBERT: retrained per fold with the same "
             "settings; Llama 3.3 70B: re-run on our Azure deployment, not the published answers). Drop = clean minus "
             "noisy. 'vs Jev' = the method's drop minus Jev's drop (positive = loses more than Jev). CIs: 1,000 "
             "interview-bootstrap resamples of the subset.", ""]
    for task in ("status", "detail"):
        rows_all, y_all = gold(task)
        idx = sub[f"{task}_rows"]
        rows, y = [rows_all[i] for i in idx], y_all[idx]
        if task == "detail":
            y = y[:, :-1]
        boot = boot_index(rows)
        f = lambda p, b=slice(None): prf(y[b], p[b])[3]
        clean0 = {m: (p[:, :-1] if task == "detail" else p) for m, p in noisy_methods(task, "clean", idx).items()}
        for cond, title in COND_NAMES.items():
            clean = dict(clean0)
            noisy = {m: (p[:, :-1] if task == "detail" else p) for m, p in noisy_methods(task, cond, idx).items()}
            ms = [m for m in clean if m in noisy]
            for m in ms:  # paired: score only rows answered in both conditions
                bad = np.isnan(clean[m]).any(1) | np.isnan(noisy[m]).any(1)
                clean[m] = np.where(bad[:, None], np.nan, clean[m])
                noisy[m] = np.where(bad[:, None], np.nan, noisy[m])
            if not ms:
                continue
            ref = "Jev (typed-decision)"
            lines += [f"### Task {1 if task == 'status' else 2}, {title}", "",
                      "| Method | n clean / noisy | Clean F1 [95% CI] | Noisy F1 [95% CI] | Drop [95% CI] | Drop vs Jev [95% CI] |",
                      "|---|---|---|---|---|---|"]
            for m in ms:
                c, n = clean[m], noisy[m]
                ci_c, ci_n = ci([f(c, b) for b in boot]), ci([f(n, b) for b in boot])
                d = [f(c, b) - f(n, b) for b in boot]
                vs = "reference" if m == ref or ref not in ms else (
                    "{:+.3f} [{:+.3f}, {:+.3f}]".format(
                        (f(c) - f(n)) - (f(clean[ref]) - f(noisy[ref])),
                        *ci([(f(c, b) - f(n, b)) - (f(clean[ref], b) - f(noisy[ref], b)) for b in boot])))
                nc, nn = int((~np.isnan(c)).all(1).sum()), int((~np.isnan(n)).all(1).sum())
                lines.append(f"| {m} | {nc} / {nn} | {f(c):.3f} [{ci_c[0]:.3f}, {ci_c[1]:.3f}] | {f(n):.3f} "
                             f"[{ci_n[0]:.3f}, {ci_n[1]:.3f}] | {f(c) - f(n):+.3f} [{ci(d)[0]:+.3f}, {ci(d)[1]:+.3f}] | {vs} |")
            lines.append("")
    wer = OUT.parent.parent / "cache/lindvall/noisy/asr15-wer.json"
    if wer.exists():
        w = json.loads(wer.read_text())
        lines += [f"Measured WER of the simulated recognition copies: {w['wer']:.4f} ({w['edits']} edits / {w['words']} "
                  "words, task-1 subset).", ""]
    return lines


def main():
    lines = ["# Lindvall-lab symptom-detection benchmark: Jev vs rules, supervised ML and LLMs", "",
             "Generated by `experiments/lindvall/score.py`. LLM rows are the benchmark's own published answers, "
             "re-scored here; rules, TF-IDF and ClinicalBERT are ours (5-fold, grouped by interview); Jev is ours. "
             "CIs: bootstrap over interviews (1,000). 'vs Jev' = method minus Jev on the same resamples. "
             "gpt-oss-120b (T4c, 15 Dec 2026): run by us on Azure with the benchmark's prompt, reasoning effort low "
             "(Azure gave no quota for GPT-6 Luna, DeepSeek V4.1 Flash or GPT-4.1); its answers that were not valid JSON "
             "(17% of task 1, mostly a stray 'final{' key) were asked once more with a strict JSON schema. "
             "Phi-4 (model version 7, 16 Dec 2026): same prompt and temperature 0, every answer parsed. Azure's "
             "content filter blocked the same 2 task-1 and 3 task-2 excerpts for both models on every try; they are dropped "
             "for these two rows only.", ""]
    for task in ("status", "detail"):
        rows, y = gold(task)
        methods = {"Jev (typed-decision)": jev(task, y.shape[1]), **ours(task), **published(task), **azure_full(task)}
        if (OUT / f"jev-{task}-mention.jsonl").exists():  # post-hoc re-ask, reported beside the original
            methods["Jev, 'mentioned' wording (post-hoc)"] = jev(task, y.shape[1], "-mention")
        idx = boot_index(rows)
        jp = methods["Jev (typed-decision)"]
        title = ("Task 1, any symptom mentioned (3,085 excerpts)" if task == "status" else
                 "Task 2, which symptoms (2,087 excerpts x 17 labels; micro = pooled cells, macro = mean over labels)")
        lines += [f"## {title}", "",
                  "| Method | n answered | Precision | Recall | Accuracy | F1 [95% CI] | " +
                  ("Macro-F1 | F1, 16 named (no other) [95% CI] | " if task == "detail" else "") + "F1 vs Jev [95% CI] |",
                  "|---|---|---|---|---|---|" + ("---|---|" if task == "detail" else "") + "---|"]
        for name, p in methods.items():
            pr, rc, ac, f1 = prf(y, p)
            fb = [prf(y[b], p[b])[3] for b in idx]
            d = [prf(y[b], p[b])[3] - prf(y[b], jp[b])[3] for b in idx]
            lo, hi = ci(fb)
            dlo, dhi = ci(d)
            n_ans = int((~np.isnan(p)).all(axis=1).sum())
            vs = "reference" if name == "Jev (typed-decision)" else f"{f1 - prf(y, jp)[3]:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
            lines.append(f"| {name} | {n_ans} | {pr:.3f} | {rc:.3f} | {ac:.3f} | {f1:.3f} [{lo:.3f}, {hi:.3f}] | "
                         + (f"{macro_f1(y, p):.3f} | {named(y, p, idx)} | " if task == "detail" else "") + f"{vs} |")
        lines.append("")
        mj, ru = methods.get("Jev, 'mentioned' wording (post-hoc)"), methods.get("Rules: medspaCy matching")
        if mj is not None and ru is not None:  # the post-hoc Jev against the best non-LLM method, same resamples
            f = lambda p, b=slice(None): prf(y[b][:, :-1], p[b][:, :-1])[3]
            lo, hi = ci([f(mj, b) - f(ru, b) for b in idx])
            lines += [f"'Mentioned' Jev minus rules, F1 on the 16 named symptoms: {f(mj) - f(ru):+.3f} "
                      f"[{lo:+.3f}, {hi:+.3f}]", ""]
        if task == "detail":
            lines += ["### Per-label F1", "", "| Label | n gold | " + " | ".join(methods) + " |",
                      "|---|---|" + "---|" * len(methods)]
            for j, n in enumerate(NAMES):
                lines.append(f"| {n} | {int(y[:, j].sum())} | " +
                             " | ".join(f"{prf(y[:, j], p[:, j])[3]:.2f}" for p in methods.values()) + " |")
            lines.append("")
    lines += noisy_lines()
    lines += ["## Latency per excerpt (same 100 excerpts per task, one at a time)", "",
              "Phi-4 was timed on 16 Dec 2026 from member C's laptop and Azure resource (Japan East); the other hosted rows were "
              "timed earlier from the PI's laptop. Network time differs, so compare Phi-4 with them only roughly.", "",
              "| Method | Task | Where | Median ms | p90 ms | n |", "|---|---|---|---|---|---|"]
    lines += [f"| {m} | {t} | {w} | {a:.0f} | {b:.0f} | {n} |" for m, t, w, a, b, n in latency()]
    cost = json.loads((OUT / "cost.json").read_text())["spent_usd"] if (OUT / "cost.json").exists() else None
    lines += ["", f"Spend recorded in runs/lindvall/cost.json (Jev + OpenRouter Llama timing): ${cost:.4f}" if cost
              is not None else ""]
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    docs = Path(__file__).resolve().parents[2] / "docs" / "benchmarks.md"  # tracked copy of every table
    body = "\n".join(lines) + "".join("\n" + (OUT / f).read_text(encoding="utf-8") for f in ("denials.md", "lay_terms.md")
                                    if (OUT / f).exists())
    body = body.replace("\n### ", "\n#### ").replace("\n## ", "\n### ").replace("\n# ", "\n### ")
    head, rest = docs.read_text(encoding="utf-8").split("<!-- lindvall:begin -->")
    docs.write_text(head + "<!-- lindvall:begin -->\n" + body.split("\n", 1)[1].strip() + "\n<!-- lindvall:end -->"
                    + rest.split("<!-- lindvall:end -->")[1], encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
