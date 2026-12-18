"""Simulated English speech-recognition errors for the Lindvall robustness test (docs/PLAN_V2.md, T4).
Fixed before any noisy result (14 Dec 2026): target word error rate 15%, seed 0, quarter subset
(noisy_subset.json). Speaker tags (D:/P:) and punctuation are kept; only words change.

Per word, with probability P_EVENT one error event:
  50% sound-alike substitution: a CMUdict word with the same pronunciation or one phoneme changed
      (no candidate: the word is dropped instead)
  30% deletion
  20% split or merge: a word that splits into two dictionary words is split ("headache" -> "head ache"),
      otherwise it is merged with the next word ("sore throat" -> "sorethroat")
Splits and merges cost two word errors; P_EVENT was calibrated once so the measured WER is about 15%; the self-check
asserts the measured WER (word-level Levenshtein over the subset) is within 0.14-0.16.
Each excerpt's noise is seeded by its text, so the same excerpt is identical in both tasks.

    python experiments/lindvall/noise_en.py   ->  cache/lindvall/noisy/asr15-{status,detail}.csv
"""
import csv
import hashlib
import json
import random
import re
from functools import lru_cache
from pathlib import Path

import cmudict

ROOT = Path(__file__).resolve().parents[2]
DATA, OUT = ROOT / "cache/lindvall", ROOT / "cache/lindvall/noisy"
SEED, P_EVENT = 0, 0.142  # calibrated once (0.125 gave 13.2%) before any reader saw the text
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
CMU = cmudict.dict()
BY_PRON = {}
for w, prons in CMU.items():
    if w.isalpha():
        for p in prons:
            BY_PRON.setdefault(tuple(re.sub(r"\d", "", x) for x in p), []).append(w)
PHONES = sorted({ph for k in BY_PRON for ph in k})


@lru_cache(maxsize=None)
def sound_alikes(word):
    """Dictionary words that sound the same or differ by one phoneme (substitution)."""
    out = set()
    for p in CMU.get(word.lower(), [])[:1]:
        p = tuple(re.sub(r"\d", "", x) for x in p)
        out.update(BY_PRON.get(p, []))
        for i in range(len(p)):
            for ph in PHONES:
                out.update(BY_PRON.get(p[:i] + (ph,) + p[i + 1:], []))
    out.discard(word.lower())
    return sorted(w for w in out if len(w) > 1)


def split(word):
    w = word.lower()
    for k in range(2, len(w) - 1):
        if w[:k] in CMU and w[k:] in CMU and len(w[k:]) > 1:
            return w[:k] + " " + w[k:]
    return None


def noisy(text, seed=SEED):
    rng = random.Random(f"{seed}:{hashlib.sha256(text.encode()).hexdigest()}")
    out_lines = []
    for line in text.split("\n"):
        tag, sep, body = line.partition(": ") if re.match(r"^[DP]: ", line) else ("", "", line)
        parts = re.split(r"(\s+)", body)
        k = 0
        while k < len(parts):
            tok = parts[k]
            m = WORD.search(tok)
            if not m or rng.random() >= P_EVENT:
                k += 1
                continue
            w, op = m.group(), rng.random()
            if op < 0.5:
                cands = sound_alikes(w)
                parts[k] = tok.replace(w, rng.choice(cands), 1) if cands else tok.replace(w, "", 1)
            elif op < 0.8:
                parts[k] = tok.replace(w, "", 1)
            else:
                s = split(w)
                if s:
                    parts[k] = tok.replace(w, s, 1)
                elif k + 2 < len(parts) and WORD.search(parts[k + 2]):
                    parts[k] = tok + parts[k + 2]
                    parts[k + 1] = parts[k + 2] = ""
                    k += 2
            k += 1
        new = re.sub(r"[ \t]{2,}", " ", "".join(parts)).strip()
        out_lines.append(tag + sep + new)
    return "\n".join(out_lines)


def words(text):
    return [w.lower() for w in WORD.findall(text)]


def wer_counts(ref, hyp):
    """(edits, reference words) by word-level Levenshtein distance."""
    r, h = words(ref), words(hyp)
    prev = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        cur = [i] + [0] * len(h)
        for j in range(1, len(h) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
        prev = cur
    return prev[-1], len(r)


def main():
    sub = json.loads((ROOT / "experiments/lindvall/noisy_subset.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    edits = n = 0
    for task in ("status", "detail"):
        rows = list(csv.DictReader(open(DATA / f"{task}_data.csv", encoding="utf-8")))
        keep = sub[f"{task}_rows"]
        with open(OUT / f"asr15-{task}.csv", "w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["i", "text", "source", "label"])
            wr.writeheader()
            for i in keep:
                r = rows[i]
                t = noisy(r["text"])
                if task == "status":
                    e, m = wer_counts(r["text"], t)
                    edits, n = edits + e, n + m
                wr.writerow({"i": i, "text": t, "source": r["source"], "label": r["label"]})
    wer = edits / n
    print(f"measured WER on the {len(sub['status_rows'])} task-1 excerpts: {wer:.4f} ({edits} edits / {n} words)")
    assert 0.14 <= wer <= 0.16, wer
    (OUT / "asr15-wer.json").write_text(json.dumps({"wer": wer, "edits": edits, "words": n, "seed": SEED,
                                                     "p_event": P_EVENT}, indent=1))


if __name__ == "__main__":
    assert noisy("D: Any fever?\nP: No.") == noisy("D: Any fever?\nP: No.")  # deterministic per text
    assert wer_counts("a b c d", "a x c") == (2, 4)
    assert "rash" not in sound_alikes("rash") and sound_alikes("rash")
    main()
