"""Numbers, units and durations are parsed here, in code (protocol rule 3).

A model may only choose which phrase of the call answers a question; it never reads out or
computes a value. Word lists live in configs/lexicon.yaml (pending native-speaker review).
"""
import re
import unicodedata
from functools import lru_cache

from .config import CONFIG_DIR, load_config

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
# Whitespace and punctuation, and a period unless it is a decimal point. Not \w: Python's \w
# does not match Bangla vowel signs, so it would split words apart.
SPLIT = re.compile(r"[\s,;:!?।|()\[\]{}\"'“”‘’/]+|(?<!\d)\.|\.(?!\d)")
DIGITS = re.compile(r"^(\d+(?:\.\d+)?)(.*)$")
DAYS_PER_MONTH = 365.25 / 12
BASE = {"days": ("days", 1), "weeks": ("days", 7), "months": ("months", 1), "years": ("months", 12),
        "seconds": ("seconds", 1), "times": ("count", 1)}


def norm(s):
    return unicodedata.normalize("NFC", s).lower().translate(BN_DIGITS)


@lru_cache(maxsize=None)
def lexicon(path=CONFIG_DIR / "lexicon.yaml"):
    data, _ = load_config(path)
    lx = {i["id"]: i["value"] for i in data["lexicon"]}
    for key in ("number_words", "fraction_words", "half_prefixes"):
        lx[key] = {norm(k): v for k, v in lx[key].items()}
    lx["classifier_suffixes"] = tuple(norm(s) for s in lx["classifier_suffixes"])
    units = [(norm(w), u) for u, ws in lx["unit_words"].items() for w in ws]
    lx["unit_words"] = sorted(units, key=lambda wu: -len(wu[0]))  # longest match first
    return lx


def tokens(text):
    return [t for t in SPLIT.split(text) if t]


def _unit(tok, lx):
    return next((u for w, u in lx["unit_words"] if tok.startswith(w)), None)


def _number(toks, i, lx):
    """(value, tokens used, is_digit, rest of token) for a number starting at toks[i], else None."""
    t = toks[i]
    if t in lx["half_prefixes"] and i + 1 < len(toks):
        nxt = _number(toks, i + 1, lx)
        return nxt and (nxt[0] + lx["half_prefixes"][t], nxt[1] + 1, nxt[2], nxt[3])
    m = DIGITS.match(t)
    if m:
        return float(m[1]), 1, True, m[2]
    if t in lx["fraction_words"]:
        return lx["fraction_words"][t], 1, False, ""
    for w, v in lx["number_words"].items():
        if t == w or (t.startswith(w) and t[len(w):] in lx["classifier_suffixes"]):
            return v, 1, False, ""
        if t.startswith(w) and _unit(t[len(w):], lx):  # unit written joined: একবার, দুইদিন
            return v, 1, False, t[len(w):]
    return None


def phrases(text):
    """[(span, value in base unit, base unit or None)] for each number phrase in `text`.

    A number word counts only with a unit after it; digits always count. Adjacent phrases
    with the same base but different units are summed ("2 years 3 months" -> 27 months).
    """
    return [h[:3] for h in located(text)]


def located(text):
    """phrases() with each phrase's place: (span, value, base, first character, end character)."""
    lx = lexicon()
    cuts = [(0, 0)] + [m.span() for m in SPLIT.finditer(text)] + [(len(text),) * 2]
    at = [(a, b) for (_, a), (b, _) in zip(cuts, cuts[1:]) if b > a]  # the tokens() of text, by position
    orig = [text[a:b] for a, b in at]
    toks = [norm(t) for t in orig]
    out, i = [], 0  # entries: [start, end, value, base, unit]
    while i < len(toks):
        hit = _number(toks, i, lx)
        if not hit:
            i += 1
            continue
        value, used, is_digit, rest = hit
        j = i + used
        unit = _unit(rest, lx) if rest else None
        if unit is None and not rest and j < len(toks) and _unit(toks[j], lx):
            unit, j = _unit(toks[j], lx), j + 1
        if unit or is_digit:
            base, factor = BASE[unit] if unit else (None, 1)
            prev = out[-1] if out else None
            # merge only a smaller unit after a larger one ("2 years 6 months"), so a repeated age is not added up
            if prev and prev[1] == i and base and prev[3] == base and BASE[prev[4]][1] > factor:
                prev[1], prev[2], prev[4] = j, prev[2] + value * factor, unit
            else:
                out.append([i, j, value * factor, base, unit])
        i = j
    return [(" ".join(orig[a:b]), v, base, at[a][0], at[b - 1][1]) for a, b, v, base, _ in out]


def candidates(text):
    """Distinct number phrases in `text`, in order: the options a model may choose between."""
    return list(dict.fromkeys(span for span, _, _ in phrases(text)))


def parse(span, unit):
    """Value of `span` in a finding's unit (configs/findings.yaml), or None if it is not determined.

    A bare number counts as the finding's own unit, except for age, where it is ambiguous
    (years or months).
    # ponytail: no relative dates ("since Friday") or 30-second breath counts; add when needed.
    """
    hits = {(v, base) for _, v, base in phrases(span or "")}
    if not hits and unit == "doses" and span:
        from .bangla import is_denial
        return 0.0 if is_denial(span) else None  # "no vaccine yet" (bangla.quantity_spans offers such a clause)
    if len(hits) != 1:  # none, or phrases that disagree; the same value said twice still counts
        return None
    v, base = hits.pop()
    if unit == "months":
        return v if base == "months" else v / DAYS_PER_MONTH if base == "days" else None
    if unit == "days":
        return v if base in ("days", None) else v * DAYS_PER_MONTH if base == "months" else None
    if unit in ("doses", "breaths_per_minute"):
        return v if base in ("count", None) else None
    raise ValueError(f"unknown unit {unit!r}")
