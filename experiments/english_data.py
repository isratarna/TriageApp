"""T5 (issue #21): open English doctor-patient dialogues, labelled on Azure, as training calls in two arms.

Arm 1 data/train_en/en_asis.jsonl: the English dialogue. Arm 2 data/train_en/en_bn.jsonl: the same calls translated into
spoken Bangla, turn by turn. Same schema as data/train_bn/pool_v3.jsonl.

Sources (both CC BY 4.0, as their README files state): MTS-Dialog main dataset (1,701 short dialogues), ACI-Bench challenge
data (207 full visits). Fareez et al. (OSCE interviews) is left out: the Lindvall benchmark uses 264 of its 272 interviews.

Labels: gpt-oss-120b states all 23 findings; Llama 3.3 70B reads the same dialogue. A dialogue is kept only if both agree on
every finding, as for the Bangla pools. Dialogues with no finding discussed are kept up to a fifth of the set (seed 5).
A dialogue longer than the final model's 1,024 tokens in either language is dropped from both arms: training cuts off its start,
and these labels do not say which turn they come from.

Usage (cwd with runs/, cache/t5/ and .env):
  python experiments/english_data.py label gptoss120|llama33 [limit]     # runs/t5/label-<model>.jsonl, resumable
  python experiments/english_data.py translate [limit]                   # gpt-oss-120b; runs/t5/bn-parts.jsonl, kept dialogues only
  python experiments/english_data.py build                               # data/train_en/*.jsonl + manifest.json
"""
import csv
import hashlib
import json
import os
import random
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from transformers import AutoTokenizer

from triage.bert_baseline import _text
from triage.cache import cached_call
from triage.config import load_registry
from triage.gen_pool import JUDGE_MAX_OUT, JUDGE_PRICES, CostCap, _judge_prompt, judge_chat

REPO, SRC, OUT = Path(__file__).resolve().parents[1], Path("cache/t5"), Path("runs/t5")
TRANSLATOR, PART = "gptoss120", 20  # turns per request
COMMITS = {"MTS-Dialog": "3ff0801933608d6f570468c13125125fb5cabdea", "aci-bench": "b909b2bb9cf1d19de08df15cddde7bd0179665e4"}
TAG = re.compile(r"^\s*\[?(doctor|patient|patient_guest|guest_family(?:_\d+)?|guest_clinician|guest)\]?\s*:?\s+", re.I)


def turns(text):
    out = []
    for line in text.replace("\r", "").split("\n"):
        m = TAG.match(line)
        if m:
            who = m.group(1).lower()
            out.append({"speaker": "HW" if who in ("doctor", "guest_clinician") else "CG", "text": line[m.end():].strip()})
        elif line.strip() and out:
            out[-1]["text"] += " " + line.strip()
    return [t for t in out if t["text"]]


def dialogues():
    csv.field_size_limit(10 ** 9)
    files = [("mts", p) for p in sorted((SRC / "MTS-Dialog/Main-Dataset").glob("*.csv"))]
    files += [("aci", p) for p in sorted((SRC / "aci-bench/data/challenge_data").glob("*.csv")) if "metadata" not in p.name]
    out, seen = {}, set()
    for src, p in files:
        for k, r in enumerate(csv.DictReader(open(p, encoding="utf-8-sig"))):
            t = turns(r["dialogue"])
            key = " ".join(x["text"] for x in t).lower()
            if len(t) < 2 or key in seen or not any(x["speaker"] == "CG" for x in t):
                continue
            seen.add(key)
            i = f"en-{src}-{p.stem.replace('MTS-Dialog-', '')}-{k:04d}"
            out[i] = {"id": i, "turns": t, "gen": {"spec": {"pattern": "general_question"}}}  # the "child or adult" prompt of round 3
    return out


def lines(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").split("\n") if x] if Path(p).exists() else []


def run(model, todo, make, out, workers):
    """make(call) -> (prompt, schema, parse); appends parse(answer) as one line per call. One ledger, one cap."""
    for x in Path(".env").read_text(encoding="utf-8").splitlines():
        if x.startswith("AZURE_AIS_"):
            k, v = x.split("=", 1)
            os.environ[k] = v.strip().strip('"')
    cap, lock, spent, failed = CostCap(Path("runs/gen/cost.json"), float(os.environ.get("AZURE_CAP", 20)), JUDGE_PRICES[model]), threading.Lock(), [], []
    OUT.mkdir(parents=True, exist_ok=True)

    def one(c):
        prompt, schema, parse = make(c)
        worst, cost = cap.cost(len(prompt), JUDGE_MAX_OUT.get(model, 1500)), 0.0
        if not cap.reserve(worst):
            failed.append("cap")
            return
        try:
            rec = cached_call("t5", {"judge": model, "prompt": prompt, "schema": schema}, judge_chat)
            price = cap.cost(rec["input_tokens"], rec["output_tokens"])
            cost = 0.0 if rec.get("cache_hit") else price
            got = {"id": c["id"], **parse(json.loads(rec["raw_output"]))}
            with lock, open(out, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(got, ensure_ascii=False) + "\n")
                spent.append(price)
        except Exception as e:
            failed.append(f"{type(e).__name__}: {str(e)[:100]}")
        finally:
            cap.settle(worst, cost)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    print(f"{model}: {len(spent)} done, {len(failed)} failed {Counter(failed).most_common(3)}; ${sum(spent):.4f}, "
          f"${sum(spent) / max(1, len(spent)):.5f} per dialogue", flush=True)


def label(model, limit=None):
    reg, out = load_registry(), OUT / f"label-{model}.jsonl"
    done = {r["id"] for r in lines(out)}
    calls = list(dialogues().values())
    if model != "gptoss120":  # the second reader sees only dialogues where the first found something, plus the empties we may keep
        first = {r["id"]: r["labels"] for r in lines(OUT / "label-gptoss120.jsonl")}
        calls = [c for c in calls if c["id"] in first and (first[c["id"]] or c["id"] in empties(first))]
    if limit:
        calls = random.Random(5).sample(calls, limit)

    def make(c):
        choice, prompt = _judge_prompt(c, reg)
        schema = {"type": "object", "additionalProperties": False, "required": choice,
                  "properties": {f: {"type": "string", "enum": ["present", "absent", "not_discussed"]} for f in choice}}
        return prompt, schema, lambda a: {"labels": {f: a[f] for f in choice if a.get(f, "not_discussed") != "not_discussed"}}
    run(model, [c for c in calls if c["id"] not in done], make, out, 8 if model == "gptoss120" else 2)


def empties(first):
    none = sorted(i for i, v in first.items() if not v)
    return set(random.Random(5).sample(none, min(len(none), (len(first) - len(none)) // 4)))


def kept():
    a, b = ({r["id"]: r["labels"] for r in lines(OUT / f"label-{m}.jsonl")} for m in ("gptoss120", "llama33"))
    both = {i: v for i, v in a.items() if b.get(i) == v}
    none = sorted(i for i, v in both.items() if not v)
    none = set(random.Random(5).sample(none, min(len(none), (len(both) - len(none)) // 4)))  # at most a fifth of the set
    return {i: v for i, v in both.items() if v or i in none}


def bengali(s):
    letters = [c for c in s if c.isalpha()]
    return sum("\u0980" <= c <= "\u09ff" for c in letters) / max(1, len(letters))


def translate(limit=None):
    calls, done = dialogues(), {r["id"] for r in lines(OUT / "bn-parts.jsonl")}
    parts = [{"id": f"{i}#{k}", "turns": calls[i]["turns"][k:k + PART], "before": calls[i]["turns"][max(0, k - 3):k]}
             for i in sorted(kept())[:limit] for k in range(0, len(calls[i]["turns"]), PART)]

    def make(c):
        keys = [str(k + 1) for k in range(len(c["turns"]))]
        say = lambda ts: "\n".join(f"{t['speaker']}: {t['text']}" for t in ts)
        prompt = ("Translate this part of a talk between a doctor (HW) and a patient or relative (CG) into everyday spoken Bangla, in "
                  "Bengali script, as people talk on the phone. Use the plain words ordinary people use for symptoms, not textbook "
                  "terms. Doctor and patient always say আপনি to each other, never তুমি or তুই. Write medicine and disease names in Bengali "
                  "script. Keep every fact, denial, number and doubt exactly as it is; add nothing and drop nothing. Answer with "
                  "JSON: one entry per numbered turn, holding only that turn's translation.\n\n"
                  + (f"What was said just before (do not translate):\n{say(c['before'])}\n\n" if c["before"] else "") + "Turns:\n"
                  + "\n".join(f"{k}. {t['speaker']}: {t['text']}" for k, t in zip(keys, c["turns"])))
        schema = {"type": "object", "additionalProperties": False, "required": keys, "properties": {k: {"type": "string"} for k in keys}}

        def parse(a):
            t = [re.sub(r"^\s*(\d+[.)]\s*)?((HW|CG)\s*:\s*)?", "", a[k]).strip() for k in keys]
            assert all(t), "empty turn"
            assert bengali(" ".join(t)) >= 0.8, "not Bengali script"
            return {"turns": t}
        return prompt, schema, parse
    run(TRANSLATOR, [c for c in parts if c["id"] not in done], make, OUT / "bn-parts.jsonl", 8)


def translated(calls):
    got = {r["id"]: r["turns"] for r in lines(OUT / "bn-parts.jsonl")}
    out = {}
    for i in kept():
        t = [x for k in range(0, len(calls[i]["turns"]), PART) for x in got.get(f"{i}#{k}", [])]
        if len(t) == len(calls[i]["turns"]):
            out[i] = t
    return out


def build():
    calls, lab = dialogues(), kept()
    bn = translated(calls)
    tok = AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-small")
    n_tok = lambda i, text: len(tok(_text([{**t, "text": x} for t, x in zip(calls[i]["turns"], text)], None))["input_ids"])
    ids = sorted(i for i in lab if i in bn  # both arms hold the same dialogues
                 and max(n_tok(i, [t["text"] for t in calls[i]["turns"]]), n_tok(i, bn[i])) <= 1024)
    a, b = ({r["id"]: r["labels"] for r in lines(OUT / f"label-{m}.jsonl")} for m in ("gptoss120", "llama33"))
    folder = REPO / "data/train_en"
    folder.mkdir(parents=True, exist_ok=True)
    man = {"sources": {k: {"commit": v, "licence": "CC BY 4.0 (README, read 2026-12-16)"} for k, v in COMMITS.items()},
           "left_out": "Fareez et al. 2022: the Lindvall benchmark uses 264 of its 272 interviews",
           "dialogues": len(calls), "labelled": {"gptoss120": len(a), "llama33": len(b)},
           "both_agree_on_all_23": sum(a.get(i) == v for i, v in b.items()), "kept_by_labels": len(lab),
           "translated": len(bn), "kept": len(ids), "dropped_over_1024_tokens": len(bn) - len(ids), "with_a_finding": sum(bool(lab[i]) for i in ids),
           "labels": "gpt-oss-120b and Llama 3.3 70B on Azure; kept only if both state all 23 findings identically; no human checked them",
           "translator": "gpt-oss-120b on Azure (arm 2); the labels are those of the English dialogue", "files": {}}
    for name, text in (("en_asis", lambda i: [t["text"] for t in calls[i]["turns"]]), ("en_bn", lambda i: bn[i])):
        rows = [{"id": i if name == "en_asis" else i + "~bn", "split": "train", "variant": name, "structures": ["english_source"],
                 "turns": [{"speaker": t["speaker"], "text": x} for t, x in zip(calls[i]["turns"], text(i))],
                 "labels": lab[i], "quantities": {}} for i in ids]
        p = folder / f"{name}.jsonl"
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
        man["files"][p.name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "calls": len(rows),
                                "by_source": Counter(i.split("-")[1] for i in ids)}
    for s in ("present", "absent"):
        man[s] = dict(Counter(f for i in ids for f, v in lab[i].items() if v == s).most_common())
    (folder / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(man, ensure_ascii=False, indent=1))


def check():
    t = turns("Doctor: Any fever?\nPatient: No.\nand no cough\n[patient_guest] he had a rash\n[doctor] ok")
    assert t == [{"speaker": "HW", "text": "Any fever?"}, {"speaker": "CG", "text": "No. and no cough"},
                 {"speaker": "CG", "text": "he had a rash"}, {"speaker": "HW", "text": "ok"}], t
    assert bengali("জ্বর আছে") == 1 and bengali("fever") == 0
    print("check ok")


if __name__ == "__main__":
    cmd, args = (sys.argv[1:2] or ["check"])[0], sys.argv[2:]
    if cmd == "label":
        label(args[0], int(args[1]) if args[1:] else None)
    else:
        {"translate": lambda: translate(int(args[0]) if args else None), "build": build, "check": check}[cmd]()
