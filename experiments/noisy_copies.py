"""Noisy training copies of the LLM-written calls: simulated transcription and speaker-split errors.

Following the ASR-robustness augmentation literature (Wang et al., 2020, arXiv 2006.05635: keep the clean text
and add several noisy copies at mixed error rates; realistic confusions beat uniform ones), each train-split call
gets K copies at word-error rates drawn from RATES. The confusion table is deliberately disjoint from the one that
makes the `asr-0.15` evaluation condition (bench.CONFUSIONS), so that condition stays an unseen noise type:
aspirated/unaspirated and voiced/voiceless consonants, dropped hasanta and visarga (pairs chosen by us; Bangla
ASR is still error-prone: arXiv 2507.01931, 2109.13217), split, merged and repeated words. Turn-level errors follow
a diarization error analysis of one-channel interviews (arXiv 2303.15049): two turns run together, a wrong speaker tag, and background speech, a symptom-free
fragment of another generated call (checked by the lexicon) inside a caller turn. Labels are unchanged; statement
turn indices are remapped when turns merge. No model call; deterministic.

Usage: python experiments/noisy_copies.py data/train_bn/pool.jsonl data/train_bn/pool_v2.jsonl \
           data/train_bn/pool_v3.jsonl --out data/train_bn/pool_noisy.jsonl [--k 2] [--seed 0]
"""
import argparse
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from triage.bangla import evidence  # noqa: E402
from triage.config import load_registry  # noqa: E402

RATES = (0.05, 0.10, 0.20)
BN_PAIRS = [("ত", "থ"), ("থ", "ত"), ("দ", "ধ"), ("ধ", "দ"), ("ক", "খ"), ("খ", "ক"), ("গ", "ঘ"), ("ঘ", "গ"),
            ("প", "ফ"), ("ফ", "প"), ("ব", "ভ"), ("ভ", "ব"), ("চ", "ছ"), ("ছ", "চ"), ("জ", "ঝ"), ("ট", "ঠ"),
            ("ড", "ঢ"), ("ক", "গ"), ("ত", "দ"), ("প", "ব"), ("চ", "জ"), ("্", ""), ("ঃ", ""), ("য়", "য"),
            ("ৎ", "ত"), ("ো", "")]
LAT_PAIRS = [("kh", "k"), ("bh", "b"), ("th", "t"), ("dh", "d"), ("ch", "c"), ("o", "u"), ("u", "o"), ("e", "i"),
             ("i", "e"), ("a", "o"), ("ss", "s"), ("w", "o")]
PUNCT = re.compile(r"[,;।!?.]")


def noisy_text(text, rate, rng, latin):
    pairs = LAT_PAIRS if latin else BN_PAIRS
    words = PUNCT.sub(" ", unicodedata.normalize("NFC", text)).split()
    out = []
    for w in words:
        if rng.random() >= rate:
            out.append(w)
            continue
        op = rng.random()
        hits = [(a, b) for a, b in pairs if a in w]
        if op < 0.55 and hits:
            a, b = rng.choice(hits)
            out.append(w.replace(a, b, 1))
        elif op < 0.7 and out:
            out[-1] += w  # two words run together
        elif op < 0.8 and len(w) > 3:
            k = rng.randrange(1, len(w) - 1)
            out += [w[:k], w[k:]]  # a word split
        elif op < 0.9:
            out += [w, w]  # repeated word
        # else: word dropped
    return " ".join(out) or text


def copy_call(call, rate, rng, fragments, k):
    latin = call["variant"].startswith("Banglish")
    turns = [dict(t) for t in call["turns"]]
    where = {f: [list(s) for s in sts] for f, sts in call["statements"].items()}
    if len(turns) > 3 and rng.random() < 0.5:  # two turns run together
        i = rng.randrange(len(turns) - 1)
        turns[i]["text"] += " " + turns.pop(i + 1)["text"]
        for sts in where.values():
            for s in sts:
                s[0] -= s[0] > i
    if rng.random() < 0.3:  # wrong speaker tag on one turn
        t = rng.choice(turns)
        t["speaker"] = "HW" if t["speaker"] == "CG" else "CG"
    pool = fragments["latin" if latin else "bn"]
    cg = [t for t in turns if t["speaker"] == "CG"]
    if cg and pool and rng.random() < 0.4:  # background speech inside a caller turn
        t = rng.choice(cg)
        ws = t["text"].split()
        j = rng.randrange(len(ws) + 1)
        t["text"] = " ".join(ws[:j] + [rng.choice(pool)] + ws[j:])
    for t in turns:
        t["text"] = noisy_text(t["text"], rate, rng, latin)
    return {**call, "id": f"{call['id']}~n{k}", "split": "train", "turns": turns,
            "statements": {f: sorted(sts) for f, sts in where.items()},
            "structures": list(call.get("structures", [])) + ["noisy"], "noise": {"word_rate": rate}}


def symptom_free(calls, choice):
    """Short turn fragments (3-8 words) the lexicon hears no finding in, by script."""
    out = {"bn": [], "latin": []}
    for c in calls:
        said = {t for sts in c["statements"].values() for t, _ in sts}
        for i, t in enumerate(c["turns"]):
            ws = t["text"].split()
            if i in said or len(ws) < 3:
                continue
            frag = " ".join(ws[:8])
            if not any(evidence([{"speaker": "CG", "text": frag}], choice).values()):
                out["latin" if c["variant"].startswith("Banglish") else "bn"].append(frag)
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("pools", nargs="+")
    a.add_argument("--out", required=True)
    a.add_argument("--k", type=int, default=2)
    a.add_argument("--seed", type=int, default=0)
    a = a.parse_args()
    choice = [f for f, d in load_registry().items() if d["answer_type"] == "choice3"]
    calls = [json.loads(line) for p in a.pools for line in open(p, encoding="utf-8") if line.strip()]
    train = [c for c in calls if c["split"] == "train"]
    frags = symptom_free(train, choice)
    rng = random.Random(a.seed)
    out = [copy_call(c, rng.choice(RATES), rng, frags, k) for c in train for k in range(a.k)]
    # self-check: every statement still points at a turn, ids unique, labels untouched
    for c in out:
        assert all(0 <= t < len(c["turns"]) for sts in c["statements"].values() for t, _ in sts), c["id"]
    assert len({c["id"] for c in out}) == len(out)
    Path(a.out).write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in out), encoding="utf-8")
    print(f"{len(train)} train calls -> {len(out)} noisy copies; fragments bn {len(frags['bn'])}, "
          f"latin {len(frags['latin'])}; -> {a.out}")


if __name__ == "__main__":
    main()
