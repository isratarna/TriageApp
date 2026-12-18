"""T24 (4), issue #19: sound-alike spellings of symptom words, learned only from generated calls read aloud and recognised.

Each source turn is aligned word by word with the recogniser's text of it. A heard spelling is listed for a symptom word
(single-word `present` cues, configs/bangla.yaml) when, fixed before any dev result:
  - it stands for that word at least 3 times (issue #19);
  - at least half of all its occurrences in the recognised text stand for that word, so ordinary words are left alone;
  - the layer does not already read it as a symptom word;
  - it is not a Bangla word with another meaning (REAL, picked by hand from the list: khichuri, a food, must never become
    khichuni, convulsions).
It is marked ambiguous (lower confidence) when the same spelling also occurs in the source text, i.e. it is a real word.

Usage: PYTHONPATH=src python experiments/asr_spellings.py <source sample.jsonl> <recognised pool.jsonl> [--write]
       --write adds them to `asr_variants` in configs/bangla.yaml; keep that only if the rule of issue #19 holds on dev-B.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from triage.bangla import nfc, resources

YAML = Path(__file__).resolve().parents[1] / "configs/bangla.yaml"
BN = re.compile(r"[\u0980-\u09ff\u200c\u200d]+")

# names, food, "knot", "alliance", "burn", "decrease", "ration", "juice" ...: compared after spelling folds
REAL = ["জয়", "জট", "জোট", "চর", "জো", "জ্বল", "রেশন", "হ্রাস", "রশ", "রস", "খিচুড়ি"]


def words(s):
    return BN.findall(nfc(s or ""))


def pairs(a, b):
    """Aligned (source word, heard word) pairs of the cheapest word alignment."""
    d = [[i + j if not i * j else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (x != y))
    i, j, out = len(a), len(b), []
    while i and j:
        if d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            i, j = i - 1, j - 1
            out.append((a[i], b[j]))
        elif d[i][j] == d[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return out


def main(src, heard, write=False):
    r = resources()
    cues = {}  # folded single-word cue -> the word as the lexicon spells it
    for c in re.findall(r"present: \[(.*?)\]", YAML.read_text(encoding="utf-8").split("asr_variants:")[0], re.S):
        for w in (x.split("#")[0].strip() for x in c.replace("\n", ",").split(",")):
            if BN.fullmatch(w):
                cues.setdefault(r.fold(w), nfc(w))
    starts = tuple(r.fold(w[:-1]) for w in re.findall(r"[\u0980-\u09ff]+\*", YAML.read_text(encoding="utf-8").split("asr_variants:")[0]))
    real_words = {r.fold(w) for w in REAL}
    load = lambda p: [json.loads(x) for x in Path(p).read_text(encoding="utf-8").split("\n") if x]
    calls = {c["id"]: c for c in load(src)}
    stands, total, real, said = defaultdict(Counter), Counter(), Counter(), Counter()
    for h in load(heard):
        for s, t in zip(calls[h["source"]]["turns"], h["turns"]):
            a, b = words(s["text"]), words(t["text"])
            real.update(a)
            total.update(b)
            for x, y in pairs(a, b):
                if r.fold(x) in cues:
                    said[cues[r.fold(x)]] += 1
                    if r.fold(y) != r.fold(x):
                        stands[cues[r.fold(x)]][y] += 1
    found = {}
    for cue, c in stands.items():
        for y, n in c.most_common():
            if n >= 3 and n * 2 >= total[y] and r.fold(y) not in cues and r.fold(y) not in r.variants and len(y) > 1 \
                    and r.fold(y) not in real_words and not r.fold(y).startswith(starts):
                found.setdefault((cue, bool(real[y])), []).append((y, n, total[y]))
    print(f"{len(cues)} single-word cues, {sum(said.values())} uses in the source text")
    for (cue, amb), v in sorted(found.items(), key=lambda kv: -sum(n for _, n, _ in kv[1])):
        print(f"{cue} (said {said[cue]}x){' ambiguous' if amb else ''}: " + ", ".join(f"{y} {n}/{t}" for y, n, t in v))
    print(f"{sum(map(len, found.values()))} spellings")
    if write:
        text = YAML.read_text(encoding="utf-8")
        assert "t24_" not in text, "already written"
        block = "".join(
            f"  - id: t24_{k}\n    means: {cue}\n    heard: [{', '.join(y for y, _, _ in v)}]\n    guards: {{}}\n    ambiguous: {str(amb).lower()}\n"
            f"    seen: {sum(n for _, n, _ in v)}\n    source: {{derived_from: experiments/asr_spellings.py on data/train_bn/pool_asrtts.jsonl "
            f"(generated calls only), author: engineer draft, reviewed_by: TODO}}\n    status: PENDING_CLINICIAN_REVIEW\n"
            for k, ((cue, amb), v) in enumerate(sorted(found.items())))
        i = text.index("  - id: jwor\n")
        YAML.write_text(text[:i] + block + text[i:], encoding="utf-8", newline="\n")


if __name__ == "__main__":
    assert pairs(["ক", "খ", "গ"], ["ক", "ঘ", "গ"])[::-1] == [("ক", "ক"), ("খ", "ঘ"), ("গ", "গ")]
    main(sys.argv[1], sys.argv[2], "--write" in sys.argv)
