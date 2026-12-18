"""De-identification of real call transcripts (protocol: docs/DEIDENTIFICATION.md).

Layers, in order. Layers 1-4 run on the PI's machine before any text leaves it:
  1. fields - identifying metadata is dropped (experiments/prepare_real.py);
  2. meta   - Bangla-script words of the record's own caller-name and caller-location fields, every mention;
  3. rules  - self-introductions, replaced where they occur: "আমার নাম X", "<place> থেকে <name> বলছি",
              "আমি <name> বলছি"; runs of 8+ digits (phone numbers);
  4. spread - names from the two precise rules ("আমার নাম X", the name slot of "থেকে ... বলছি") are replaced at
              every mention in the same call, which catches the host repeating them;
  5. llm    - a paid model (Azure, never a free tier) lists identifiers left in the layer-4 text. It may only
              POINT at exact strings, which are verified and replaced here; it never rewrites the text;
  6. human  - the PI checks every hand-labelled test call (a column of the labelling sheet).
Protected: no layer replaces a word of the symptom lexicon (configs/bangla.yaml cues), a time or duration word, or
a word with a digit outside a phone number, so de-identification cannot erase evidence. Only counts per layer and
type are kept; removed strings are never stored.
"""
import collections
import re

import yaml

from .config import CONFIG_DIR

TAGS = {"person": "[নাম]", "place": "[স্থান]", "phone": "[ফোন]", "other": "[পরিচয়]"}
BN = re.compile(r"[ঀ-৿]")
DIGIT = re.compile(r"[0-9০-৯]")
VERB = r"(?:বলছি|বলতেছি|বলছিলাম|বলতেছিলাম|বলতাছি)"
# Function words, forms of address and time words a rule's capture can swallow; never treated as identifiers.
STOP = set("""আমি আমার আমরা আপনি আপনার তুমি উনি জি জ্বি জী হ্যাঁ না হচ্ছে যে স্যার ম্যাডাম আপা ভাই ভাইয়া
দাদা দিদি বোন এখন তো একটু আর এই ওই সেই কি কী থেকে নাম নামটা আসসালামু আলাইকুম ওয়ালাইকুম আসসালাম নমস্কার
হ্যালো ডাক্তার সাহেব বাবু আমাদের এলাকা জেলা থানা গ্রাম শহর বাড়ি বাসা কল দিয়েছি ফোন করেছি খুব অনেক কিছু
দিন দিনের মাস মাসের বছর বছরের সপ্তাহ ঘন্টা ঘণ্টা আজ আজকে কাল গতকাল রাত সকাল বিকাল সন্ধ্যা দুপুর
কথা বলুন বলেন হুম উত্তর দক্ষিণ পূর্ব পশ্চিম ফ্রি শুনতে পাচ্ছি প্রশ্ন করতে চাই চাচ্ছি জানতে >>""".split())
# 2026-12-11: the second group was added after a review of the most-removed words over the 354 calls
RULES = [  # (pattern, {group: type}, spread to every mention)
    (re.compile(r"আমার নাম(?:টা)?\s+(\S+(?:\s+\S+)?)"), {1: "person"}, True),
    (re.compile(r"(\S+(?:\s+\S+)?)\s+থেকে\s+((?:\S+\s+){0,3}?)" + VERB), {1: "place", 2: "person"}, False),
    (re.compile(r"থেকে\s+((?:\S+\s+){1,3}?)" + VERB), {1: "person"}, True),
    (re.compile(r"আমি\s+((?:(?!থেকে)\S+\s+){1,3}?)" + VERB), {1: "person"}, False),
]
PHONE = re.compile(r"[0-9০-৯][0-9০-৯ -]{6,}[0-9০-৯]")
_PUNCT = "।,?!.;:\"'()[]"


def protected_words(path=CONFIG_DIR / "bangla.yaml"):
    """(exact words, stems) of the symptom lexicon; a word in either is never replaced."""
    exact, stems = set(), set()
    for cue in yaml.safe_load(path.read_text(encoding="utf-8"))["cues"]:
        for phrase in cue.get("present", []) + cue.get("absent", []):
            for w in str(phrase).split():
                (stems if w.endswith("*") else exact).add(w.rstrip("*").lower())
    return exact, stems


def _ok(word, protect):
    exact, stems = protect
    w = word.strip(_PUNCT).lower()
    return (len(w) > 1 and w not in STOP and w not in exact and not DIGIT.search(w) and not w.startswith("[")
            and not any(w.startswith(s) for s in stems if s))


def _replace_all(text, found, n):
    for s, kind, layer in sorted(found, key=lambda x: (-len(x[0]), x)):  # fixed order: same output every run
        k = text.count(s)
        if k:
            text = text.replace(s, TAGS[kind])
            n[f"{layer}:{kind}"] += k
    return text


def local(text, meta, protect):
    """Layers 2-4 on one transcript -> (text, Counter of "layer:type")."""
    n = collections.Counter()
    found = {(w, kind, "meta") for field, kind in (("caller_name", "person"), ("caller_location", "place"))
             for w in re.split(r"[\s,()]+", meta.get(field) or "") if BN.search(w) and _ok(w, protect)}
    text = _replace_all(text, found, n)
    spans, spread = [], set()
    for rx, groups, wide in RULES:
        for m in rx.finditer(text):
            for g, kind in groups.items():
                for tok in re.finditer(r"\S+", m.group(g) or ""):
                    w = tok.group(0).strip(_PUNCT)
                    if _ok(w, protect):
                        s = m.start(g) + tok.start() + tok.group(0).find(w)
                        spans.append((s, s + len(w), kind))
                        if wide:
                            spread.add((w, kind, "spread"))
    last = len(text) + 1
    for s, e, kind in sorted(set(spans), reverse=True):  # right to left, skipping overlaps
        if e <= last:
            text, last = text[:s] + TAGS[kind] + text[e:], s
            n[f"rules:{kind}"] += 1
    text = _replace_all(text, spread, n)
    text, k = PHONE.subn(TAGS["phone"], text)
    n["rules:phone"] += k
    return text, +n


LLM_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items"], "properties": {"items": {
    "type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["text", "type"],
                               "properties": {"text": {"type": "string"},
                                              "type": {"type": "string", "enum": list(TAGS)}}}}}}
LLM_SYSTEM = (
    "You find identifiers in a Bangla transcript of a public health call-in show, so they can be removed. List "
    "every personal name (callers, patients, relatives, hosts, doctors), every place smaller than a country "
    "(district, town, area, road, village, hospital or clinic name), every phone number and any other detail that "
    "identifies a person. Copy each one exactly as it is written in the transcript, once per spelling. Do not list "
    "symptoms, diseases, medicines, ages, durations, countries, or the placeholders [নাম], [স্থান], [ফোন], "
    "[পরিচয়]. If there is nothing, return an empty list.")


def from_llm(text, items, protect):
    """Layer 5: replace the model's items that occur verbatim and hold no protected word -> (text, Counter)."""
    n = collections.Counter()
    found = set()
    for it in items:
        s = it["text"].strip().strip(_PUNCT)
        if len(s) > 1 and s in text and all(_ok(w, protect) for w in s.split()):
            found.add((s, it["type"], "llm"))
    return _replace_all(text, found, n), +n
