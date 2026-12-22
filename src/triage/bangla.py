"""Bangla language layer: normalization, clauses, cue matching, negation and hedging, done in code.

Resources live in configs/bangla.yaml (engineer draft, pending native-speaker review). Nothing
here decides triage: it only finds where the call talks about a finding and whether that
statement is affirmed, denied or hedged. The smart reader (smart.py) turns that evidence into
present / absent / not_discussed readings, alone or fused with a model reader.

Why code and not only a model: zero-shot typed-decision models are weak on negation (Laya's own
README, "Honest limits") and readers tend to mark findings that were never mentioned as
"absent". A transparent lexical layer fixes both failure modes and is easy to audit, and every
step is logged as evidence so error analysis can say which word drove a reading.
"""
import re
import unicodedata
from dataclasses import dataclass, field, replace
from functools import lru_cache

from .config import CONFIG_DIR, load_config

PATH = CONFIG_DIR / "bangla.yaml"
BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
# Sentence punctuation ends a clause; a comma too (callers list findings with commas).
CLAUSE_PUNCT = re.compile(r"[,;।!?|\n]+|(?<!\d)\.(?!\d)")
TOKEN_SPLIT = re.compile(r"[\s:()\[\]{}\"'“”‘’/\-–—…]+")
NUKTA_Y = unicodedata.normalize("NFC", "য়")


def nfc(s):
    return unicodedata.normalize("NFC", str(s))


@lru_cache(maxsize=None)
def resources(path=PATH):
    """Parsed, normalized resources from configs/bangla.yaml (cached per path)."""
    data, sha = load_config(path)
    grammar = {g["id"]: g["value"] for g in data["grammar"]}
    folds = {nfc(k): v for k, v in grammar["spelling_folds"].items()}
    folds[NUKTA_Y] = NUKTA_Y  # protect য় from the য -> জ fold
    fold_re = re.compile("|".join(re.escape(k) for k in sorted(folds, key=len, reverse=True)))
    r = Resources(sha=sha, folds=folds, fold_re=fold_re)
    f = r.fold
    neg = grammar["negators"]
    r.neg_after = {f(w) for w in neg["after"]}
    r.neg_before = {f(w) for w in neg["before"]}
    r.neg_verb = re.compile(f(neg["verb_suffix"]))
    r.neg_verb_exceptions = {f(w) for w in neg["verb_suffix_exceptions"]}
    r.max_after = int(neg["max_after"])
    r.collective = {f(w) for w in neg.get("collective", [])}
    r.scope_breaks = {f(w) for w in neg.get("scope_breaks", [])}
    r.hedges = [tuple(r.words(h)) for h in grammar["hedges"]]
    r.yes = {tuple(r.words(w)) for w in grammar["answers"]["affirm"]}
    r.no = {tuple(r.words(w)) for w in grammar["answers"]["deny"]}
    r.breaks = {f(w) for w in grammar["clause_breaks"]}
    r.suffixes = sorted({f(s) for s in grammar["suffixes"]} | {""}, key=len, reverse=True)
    r.raw_suffixes = sorted({nfc(s) for s in grammar["suffixes"]}, key=len, reverse=True)
    for c in data["cues"]:
        r.cues[c["id"]] = {
            "label_bn": c["label_bn"],
            "question_bn": c.get("question_bn"),
            "present": [Cue.parse(p, r) for p in c["present"]],
            "absent": [Cue.parse(p, r) for p in c["absent"]],
            "exclude": {f(w) for w in c["exclude"]},
            "denied_with": list(c.get("denied_with", [])),
        }
    for q in data["quantity_context"]:
        r.quantity_context[q["id"]] = {"base": set(q["base"]), "words": [Cue.parse(w, r) for w in q["words"]],
                                       "implies": q.get("implies"), "question_bn": q.get("question_bn"),
                                       "zero_after": [Cue.parse(w, r) for w in q.get("zero_if_denied_after", [])]}
    for v in data.get("asr_variants", []):
        g = dict(v.get("guards") or {})
        for k in ("next_in", "not_next", "not_prev"):
            if k in g:
                g[k] = {f(w) for w in g[k]}
        for heard in v["heard"]:
            r.variants[f(heard)] = {"id": v["id"], "means": nfc(v["means"]), "guards": g,
                                    "ambiguous": bool(v.get("ambiguous"))}
    r.params = {p["id"]: p["value"] for p in data["parameters"]}
    r.pending = [f"bangla.yaml:{sec}:{i.get('id')}" for sec, items in data.items() if isinstance(items, list)
                 for i in items if i.get("status") != "APPROVED"]
    return r


@dataclass
class Resources:
    sha: str
    folds: dict
    fold_re: re.Pattern
    neg_after: set = field(default_factory=set)
    neg_before: set = field(default_factory=set)
    neg_verb: re.Pattern = None
    neg_verb_exceptions: set = field(default_factory=set)
    max_after: int = 3
    collective: set = field(default_factory=set)
    scope_breaks: set = field(default_factory=set)
    hedges: list = field(default_factory=list)
    yes: set = field(default_factory=set)
    no: set = field(default_factory=set)
    breaks: set = field(default_factory=set)
    suffixes: list = field(default_factory=list)
    raw_suffixes: list = field(default_factory=list)
    cues: dict = field(default_factory=dict)
    quantity_context: dict = field(default_factory=dict)
    variants: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    pending: list = field(default_factory=list)

    def fold(self, s):
        """NFC, lower case, ASCII digits, and spelling folds (জ্বর ~ জর, শ ~ স ~ ষ, ী ~ ি ...)."""
        s = nfc(s).lower().translate(BN_DIGITS)
        return self.fold_re.sub(lambda m: self.folds[m.group(0)], s)

    def words(self, text):
        return [w for w in TOKEN_SPLIT.split(self.fold(text)) if w]

    def is_negator(self, w):
        if w in self.neg_after:
            return True
        return len(w) > 2 and w not in self.neg_verb_exceptions and bool(self.neg_verb.search(w))

    def word_match(self, cue_word, word, wildcard):
        if wildcard:
            return word.startswith(cue_word)
        if not word.startswith(cue_word):
            return False
        return word[len(cue_word):] in self.suffixes


@dataclass(frozen=True)
class Cue:
    text: str
    words: tuple
    wild: tuple

    @staticmethod
    def parse(phrase, r):
        ws = r.words(phrase)
        return Cue(phrase, tuple(w.rstrip("*") for w in ws), tuple(w.endswith("*") for w in ws))


MAX_GAP = 2


def match_cue(cue, words, r, start=0):
    """All (start, end) spans where `cue` occurs in `words` (end exclusive), in order, with at most
    MAX_GAP other words between consecutive cue words."""
    spans = []
    for i in range(start, len(words)):
        if not r.word_match(cue.words[0], words[i], cue.wild[0]):
            continue
        k, ok = i, True
        for cw, wild in zip(cue.words[1:], cue.wild[1:]):
            nxt = next((j for j in range(k + 1, min(len(words), k + 2 + MAX_GAP))
                        if r.word_match(cw, words[j], wild)), None)
            if nxt is None:
                ok = False
                break
            k = nxt
        if ok:
            spans.append((i, k + 1))
    return spans


def _is_number(word):
    from .numbers import lexicon, norm
    w, lx = norm(word), lexicon()
    return bool(re.fullmatch(r"\d+(?:\.\d+)?", w)) or w in lx["number_words"] or w in lx["fraction_words"]


def _guards_ok(g, words, k, r):
    prev = r.fold(words[k - 1]) if k else None
    nxt = r.fold(words[k + 1]) if k + 1 < len(words) else None
    return not ((g.get("alone") and len(words) != 1)
                or (g.get("only_last") and k != len(words) - 1)
                or (g.get("after_number") and not (k and _is_number(words[k - 1])))
                or (g.get("before_number") and not (nxt is not None and _is_number(words[k + 1])))
                or ("next_in" in g and nxt not in g["next_in"])
                or (nxt is not None and nxt in g.get("not_next", ()))
                or (prev is not None and prev in g.get("not_prev", ())))


def _variant(tok, r):
    """(variant, suffix) for a heard spelling, bare or inflected (পেইনও -> ব্যথাও); (None, "") for a
    word already spelled as the lexicon spells it (মাস folds like মাশ but needs no repair)."""
    tok = nfc(tok)
    for suffix in [""] + r.raw_suffixes:
        if suffix and not (tok.endswith(suffix) and len(tok) > len(suffix)):
            continue
        stem = tok[:len(tok) - len(suffix)] if suffix else tok
        v = r.variants.get(r.fold(stem))
        if not v or (suffix and v["ambiguous"]):  # ambiguous spellings: the exact word only (জোরে = loudly)
            continue
        if stem == v["means"]:  # already the lexicon's word, literally (numbers.py does not fold spellings)
            return None, ""
        return v, suffix
    return None, ""


def repair(text, r=None):
    """Speech-recognition spellings rewritten to the words the layer reads (configs/bangla.yaml
    asr_variants): (text, [{"id", "heard", "means", "ambiguous"}]). Whole words, inside a clause,
    under each variant's context guards, repeated until nothing changes, so a guard sees a neighbour
    that was itself repaired (ওর বয় সাদ বছোর -> ওর বয়স সাত বছর). Text without a listed spelling comes back unchanged."""
    r = r or resources()
    if not r.variants:
        return text, []
    repairs = []
    parts = re.split(f"({CLAUSE_PUNCT.pattern})", nfc(text))
    for pi in range(0, len(parts), 2):  # even items are clauses, odd ones the punctuation between them
        toks = re.split(r"(\s+)", parts[pi])
        idx = [i for i, x in enumerate(toks) if x and not x.isspace()]
        for _ in range(4):  # until nothing changes: a guard may need a neighbour repaired first
            words, before = [toks[i] for i in idx], len(repairs)
            for k, i in enumerate(idx):
                v, tail = _variant(toks[i], r)
                if v and _guards_ok(v["guards"], words, k, r):
                    repairs.append({"id": v["id"], "heard": toks[i], "means": v["means"] + tail, "ambiguous": v["ambiguous"]})
                    toks[i] = words[k] = v["means"] + tail
            if len(repairs) == before:
                break
        parts[pi] = "".join(toks)
    return "".join(parts), repairs


def repair_turns(turns, r=None, ambiguous=True):
    """(turns with repaired text, [{"turn", "id", "heard", "means", "ambiguous"}]). A repaired turn
    also carries `asr_flagged`: the folded words that came from an ambiguous rewrite.
    ambiguous=False leaves out the rewrites whose heard word is also a real word."""
    r = r or resources()
    if not ambiguous:
        r = replace(r, variants={k: v for k, v in r.variants.items() if not v["ambiguous"]})
    out, log = [], []
    for pos, t in enumerate(turns):
        text, reps = repair(t["text"], r)
        if not reps:
            out.append(t)
            continue
        out.append({**t, "text": text, "asr_flagged": sorted({r.fold(x["means"]) for x in reps if x["ambiguous"]})})
        log += [{"turn": t.get("i", pos), **x} for x in reps]
    return out, log


def clause_spans(text, r=None):
    """[(original clause text, folded words)]: punctuation splits, then conjunctions (speech
    recognition rarely writes the danda). Empty clauses are dropped."""
    r = r or resources()
    out = []
    for part in CLAUSE_PUNCT.split(nfc(text)):
        orig, cur = [], []
        for tok in (x for x in TOKEN_SPLIT.split(part) if x):
            ws = r.words(tok)
            if len(ws) == 1 and ws[0] in r.breaks:
                if cur:
                    out.append((" ".join(orig), cur))
                orig, cur = [], []
                continue
            orig.append(tok)
            cur += ws
        if cur:
            out.append((" ".join(orig), cur))
    return out


def clauses(text, r=None):
    """Folded words of each clause (see clause_spans)."""
    return [w for _, w in clause_spans(text, r)]


def _hedged(words, r):
    """(hedged?, indices of words that belong to a hedge phrase: their না is not a negation)."""
    used = set()
    for h in r.hedges:
        for a, b in match_cue(Cue(" ".join(h), h, (False,) * len(h)), words, r):
            used.update(range(a, b))
    return bool(used), used


@dataclass
class Evidence:
    finding: str
    turn: int
    clause: int
    polarity: str          # present | absent
    kind: str              # direct | hedged | linked_answer | asr_variant (rests on an ambiguous ASR rewrite)
    cue: str
    text: str              # the clause, folded words joined
    said: str = ""         # the clause as spoken (for display and error analysis)

    def as_dict(self):
        return dict(self.__dict__)


def _matches_in_clause(words, r, fids):
    """[(finding, kind, start, end, cue)] for every cue match in a clause, nested matches of the
    same finding removed (the longest wins: পানি খেতে পারছে না beats খেতে পারছে)."""
    found = []
    for fid in fids:
        spec = r.cues.get(fid)
        if spec is None or (spec["exclude"] and any(any(r.word_match(e, w, False) for e in spec["exclude"])
                                                     for w in words)):
            continue
        hits = [(kind, a, b, c) for kind in ("present", "absent") for c in spec[kind]
                for a, b in match_cue(c, words, r)]
        for kind, a, b, cue in hits:
            inside = any((a2 <= a and b <= b2) and (b2 - a2) > (b - a) for _, a2, b2, _ in hits)
            if not inside:
                found.append((fid, kind, a, b, cue))
    best = {}
    for m in found:  # one match per finding and start: the longest
        k = (m[0], m[2])
        if k not in best or m[3] > best[k][3]:
            best[k] = m
    return sorted(best.values(), key=lambda m: (m[2], -m[3], m[0]))


def _polarity(kind, words, a, b, next_start, r, hedge_idx, cue):
    """Polarity of a cue match: negation after it (verb-final Bangla) within the clause and
    before the next cue, a negated verb matched by a stem cue (উঠ* -> উঠেনি), or an English
    negator just before it, flips it."""
    stop = min(len(words), b + r.max_after, next_start)
    stop = next((j for j in range(b, stop) if words[j] in r.scope_breaks), stop)
    negated = any(r.is_negator(words[j]) for j in range(b, stop) if j not in hedge_idx)
    negated = negated or (cue.wild[-1] and words[b - 1] != cue.words[-1] and r.is_negator(words[b - 1]))
    negated = negated or any(words[j] in r.neg_before for j in range(max(0, a - 2), a) if j not in hedge_idx)
    pol = "present" if kind == "present" else "absent"
    if negated:
        pol = "absent" if pol == "present" else "present"
    return pol


def _bare_answer(words, r):
    t = tuple(words)
    if t in r.yes:
        return "present"
    if t in r.no:
        return "absent"
    return None


def _phrases(text):
    from .numbers import phrases
    return phrases(text)


def evidence(turns, fids, r=None, phrases_fn=_phrases):
    """Evidence for each finding from caregiver turns, in call order.

    `turns`: [{"speaker": "HW"|"CG", "text": ...}] (an "i" key, if any, is kept as the turn id).
    A caregiver clause that is only a yes/no answer applies to the findings the health worker's
    last turn asked about (linked_answer). Health-worker turns are never evidence themselves.
    """
    r = r or resources()
    out = {f: [] for f in fids}
    asked = []
    for pos, t in enumerate(turns):
        tid = t.get("i", pos)
        spans = clause_spans(t["text"], r)
        cls = [w for _, w in spans]
        flagged = set(t.get("asr_flagged") or ())
        if t["speaker"] == "HW":
            asked = sorted({m[0] for c in cls for m in _matches_in_clause(c, r, fids)})
            continue
        for ci, words in enumerate(cls):
            matches = _matches_in_clause(words, r, fids)
            hedged, hedge_idx = _hedged(words, r)
            if not matches:
                ans, targets = _bare_answer(words, r), asked
                if ans is None and asked:  # "how many days of fever?" -> "five days" affirms the fever
                    bases = {b for _, _, b in phrases_fn(t["text"])}
                    targets = [f for f in asked if any(q["implies"] == f and q["base"] & bases
                                                       for q in r.quantity_context.values())]
                    ans = "present" if targets else None
                if ans and targets:
                    kind = "asr_variant" if flagged & set(words) else "linked_answer"
                    for fid in targets:
                        out[fid].append(Evidence(fid, tid, ci, ans, kind, " ".join(words),
                                                 " ".join(words), spans[ci][0]))
                continue
            starts = [m[2] for m in matches]
            pols = []
            for k, (fid, kind, a, b, cue) in enumerate(matches):
                nxt = next((s for s in starts[k + 1:] if s >= b), len(words))
                pols.append(_polarity(kind, words, a, b, nxt, r, hedge_idx, cue))
            for k in range(len(matches) - 2, -1, -1):  # collective denial: কাশি সর্দি কিছুই নাই
                fid, kind, a, b, _ = matches[k]
                later = [m for m in matches[k + 1:] if m[2] >= b]
                if kind == "present" and later and later[0][2] == b and pols[matches.index(later[0])] == "absent" \
                        and any(w in r.collective for w in words[later[0][3]:later[0][3] + r.max_after]):
                    pols[k] = "absent"
            ev_kind = "asr_variant" if flagged & set(words) else "hedged" if hedged else "direct"
            for (fid, kind, a, b, cue), pol in zip(matches, pols):
                out[fid].append(Evidence(fid, tid, ci, pol, ev_kind, cue.text,
                                         " ".join(words), spans[ci][0]))
        asked = []  # a caregiver turn answers the question; a later bare "না" is not linked to it
    for fid in fids:  # entailed denials (configs/bangla.yaml `denied_with`)
        for src in r.cues.get(fid, {}).get("denied_with", []):
            for e in out.get(src) or (evidence(turns, [src], r)[src] if src not in out else []):
                if e.polarity == "absent":
                    out[fid].append(Evidence(fid, e.turn, e.clause, "absent", e.kind, f"denied with {src}", e.text,
                                             e.said))
        out[fid].sort(key=lambda e: (e.turn, e.clause))
    return out


def asked_findings(turns, fids, r=None):
    """Findings the health worker's turns mention, each with the index of the caregiver turn that
    answered it (None if not answered yet): {finding: answer turn id}."""
    r = r or resources()
    out, pending = {}, []
    for pos, t in enumerate(turns):
        tid = t.get("i", pos)
        if t["speaker"] == "HW":
            pending = sorted({m[0] for c in clauses(t["text"], r) for m in _matches_in_clause(c, r, fids)})
            for f in pending:
                out.setdefault(f, None)
        else:
            for f in pending:
                out[f] = tid
            pending = []
    return out


def lexical_reading(items, r=None):
    """3-state distribution from a finding's evidence: the latest statement wins (self-corrections
    and late disclosures), with confidence by evidence kind (configs/bangla.yaml parameters)."""
    r = r or resources()
    conf = r.params["lexical_confidence"]
    if not items:
        c = conf["no_evidence_nd"]
        return {"present": (1 - c) / 2, "absent": (1 - c) / 2, "not_discussed": c}
    last = items[-1]
    c = conf[last.kind]
    other = "absent" if last.polarity == "present" else "present"
    return {last.polarity: c, other: (1 - c) * 0.6, "not_discussed": (1 - c) * 0.4}


def is_denial(text, r=None):
    """A clause that is a bare "no" or holds a negator ("জি না", "টিকা দেওয়া হয়নি")."""
    r = r or resources()
    ws = r.words(text)
    return bool(ws) and (tuple(ws) in r.no or any(r.is_negator(w) for w in ws))


def _denied_span(part, ctx, hw_ctx, r):
    """The words of `part` that deny the quantity's subject, verbatim, else None: the whole clause
    if it is a bare "no" to a question about it, or a context word up to the negation that follows
    it ("টিকাটা এখনো দেওয়া হয় নাই"; not "টিকা নেওয়ার পর থেকে কোনো অসুবিধা নেই", nor "কি না")."""
    words = r.words(part)
    if hw_ctx and tuple(words) in r.no:
        return part.strip()
    raw = [w for w in TOKEN_SPLIT.split(nfc(part)) if w]
    if len(raw) != len(words):  # folding changed the word count: no verbatim span
        return None
    _, hedge_idx = _hedged(words, r)
    for c in ctx["words"]:
        for a, b in match_cue(c, words, r):
            stop = min(len(words), b + r.max_after + 2)  # room for a verb phrase: দেওয়া হয় নাই
            stop = next((j for j in range(b, stop) if words[j] in r.scope_breaks), stop)
            j = next((j for j in range(b, stop) if j not in hedge_idx and r.is_negator(words[j])
                      and words[j - 1] not in ("কি", "কী")), None)
            if j is not None:
                return " ".join(raw[a:j + 1])
    return None


def quantity_spans(turns, fid, phrases_fn, r=None):
    """Number phrases (from numbers.phrases) that fit a quantity finding: the right base unit, and
    a context word in the same clause or in the health worker's question just before. Latest
    first. `phrases_fn(text) -> [(span, value, base)]`."""
    r = r or resources()
    ctx = r.quantity_context.get(fid)
    if not ctx:
        return []
    hits, hw_ctx, zero_ok = [], False, False
    for t in turns:
        has_ctx = lambda text: any(match_cue(c, r.words(text), r) for c in ctx["words"])  # noqa: E731
        zero_ok = zero_ok or any(match_cue(c, r.words(t["text"]), r) for c in ctx["zero_after"])
        if t["speaker"] == "HW":
            hw_ctx = has_ctx(t["text"])
            continue
        for part in CLAUSE_PUNCT.split(nfc(t["text"])):
            n = len(hits)
            for span, _, base in phrases_fn(part):
                if base in ctx["base"] or (base is None and hw_ctx):
                    hits.append((span, has_ctx(part) or hw_ctx))
            if zero_ok and len(hits) == n and (z := _denied_span(part, ctx, hw_ctx, r)):
                hits.append((z, True))  # "no" to "was the vaccine given?": 0, by numbers.parse
        hw_ctx = False
    hits.reverse()
    return [s for s, ok in hits if ok] + [s for s, ok in hits if not ok]


def normalize_transcript(text):
    """Light clean-up of a speech-recognition transcript before it is stored or read: NFC,
    collapsed whitespace, Bangla digits kept as spoken. (Spelling folds are matching-only and
    never change the stored text.)"""
    return " ".join(nfc(text).split())
