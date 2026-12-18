"""Synthetic labelled Bangla calls for fine-tuning a reader:  python -m triage synth

Calls are composed from data/synth/grammar_v1.yaml. The generator chooses what is true and then
writes words for it, so every label is known by construction: no label comes from the Bangla
lexicon (bangla.py) or from a model, and the lexicon can be evaluated on this data fairly.

Held-out generalization. Every phrase, question, answer, opener and connector is put in the
train or held-out bucket by a hash of its text (about 30% held out, at least one per list).
Train and dev calls use only train-bucket text; test calls use only held-out text where a list
has any, so the test split measures phrasings the model never saw. The hand-written probes
(data/bench/) are a further, independent held-out set and are never generated or trained on.

Each call carries:
  turns:  [{speaker, text}]
  labels: {finding: present | absent} for every finding stated (latest statement wins;
          unlisted findings are not_discussed), after the grammar's entailments
  quantities: {finding: value in the finding's unit}
  structures, variant, split, seed
"""
import hashlib
import json
import random
from pathlib import Path

import yaml

from .cache import ROOT

GRAMMAR = ROOT / "data" / "synth" / "grammar_v1.yaml"
OUT = ROOT / "data" / "synth"
HELD_OUT_SHARE = 0.3
VARIANTS = ("bangla", "banglish", "codemixed", "asr")
STRUCTURES = ("complaint", "qa_short", "qa_full", "qa_multi", "correction", "distractor", "hedged", "quantity")


def _h(text, salt="v1"):
    return int(hashlib.sha256(f"{salt}:{text}".encode("utf-8")).hexdigest()[:12], 16)


def bucket(items):
    """{'train': [...], 'test': [...]} for one list: the ~30% with the lowest hash are held out.
    A one-item list is shared by both (recorded as `shared`)."""
    items = list(items)
    if len(items) < 2:
        return {"train": items, "test": items, "shared": True}
    ranked = sorted(items, key=_h)
    k = max(1, round(HELD_OUT_SHARE * len(items)))
    return {"train": [x for x in items if x not in ranked[:k]], "test": ranked[:k], "shared": False}


class Grammar:
    def __init__(self, path=GRAMMAR):
        self.path = Path(path)
        raw = self.path.read_bytes()
        self.sha = hashlib.sha256(raw).hexdigest()
        self.g = yaml.safe_load(raw)
        self._b = {}

    def pick(self, rng, split, *keys):
        """A random item from the list at g[keys...] restricted to the split's bucket."""
        node = self.g
        for k in keys:
            node = node[k]
        key = tuple(keys)
        if key not in self._b:
            self._b[key] = bucket(node)
        b = self._b[key]
        return rng.choice(b["test" if split == "test" else "train"])

    def has(self, fid, key):
        return bool(self.g["findings"][fid].get(key))


def _variant_keys(variant, rng):
    """(phrase family suffix, question family) for a variant."""
    if variant == "banglish":
        return "rom", "ask_rom"
    if variant == "codemixed":
        return ("cm" if rng.random() < 0.6 else "bn"), "ask_bn"
    return "bn", "ask_bn"


class Call:
    def __init__(self, gram, rng, split, variant):
        self.G, self.rng, self.split, self.variant = gram, rng, split, variant
        self.turns, self.labels, self.quantities, self.structures = [], {}, {}, []
        self.statements = {}  # finding -> [[caregiver turn index, state], ...] in call order
        self.lang = "rom" if variant == "banglish" else "bn"
        # one way of naming the child per call, used at most once per caregiver turn
        self.subject = gram.pick(rng, split, "subjects", self.lang) if rng.random() < 0.6 else ""
        self.subject_used = False

    def say(self, speaker, text):
        self.turns.append({"speaker": speaker, "text": text.strip()})
        self.subject_used = False

    def label(self, fid, state):
        turn = len(self.turns) - 1  # labels are set right after the caregiver turn that states them
        for f, st in [(fid, state)] + list(self.G.g.get("implies", {}).get(fid, {}).get(state, {}).items()):
            self.labels[f] = st
            self.statements.setdefault(f, []).append([turn, st])

    def clause(self, fid, state):
        fam, _ = _variant_keys(self.variant, self.rng)
        key = f"{fam}_{state}"
        if not self.G.has(fid, key):
            key = f"bn_{state}"
        text = self.G.pick(self.rng, self.split, "findings", fid, key)
        subj = "" if self.subject_used else self.subject
        self.subject_used = self.subject_used or "{S}" in text
        return text.replace("{S}", subj)

    def ask(self, fid):
        _, q = _variant_keys(self.variant, self.rng)
        if not self.G.has(fid, q):
            q = "ask_bn"
        return self.G.pick(self.rng, self.split, "findings", fid, q)

    def opener(self):
        return self.G.pick(self.rng, self.split, "openers", self.lang)


def _join(call, parts):
    lang = call.lang
    text = parts[0][0]
    for (_, prev_state), (t, state) in zip(parts, parts[1:]):
        kind = f"contrast_{lang}" if state != prev_state else lang
        text += call.G.pick(call.rng, call.split, "connectors", kind) + t
    return text + ("।" if lang == "bn" and not text.endswith(("।", "?", "!")) else "")


def _findings(call, k, avoid=()):
    pool = [f for f in call.G.g["findings"] if f not in avoid]
    return call.rng.sample(pool, k)


def s_complaint(call):
    fids = _findings(call, call.rng.choice([1, 2, 2, 3]))
    parts = [(call.clause(f, s), s) for f in fids
             for s in [call.rng.choices(["present", "absent"], [0.7, 0.3])[0]]]
    call.say("HW", "বাচ্চার কী সমস্যা?" if call.lang == "bn" else "baccha r ki somossa?")
    call.say("CG", call.opener() + _join(call, parts))
    for f, (_, s) in zip(fids, parts):
        call.label(f, s)


def s_qa_short(call):
    f = _findings(call, 1)[0]
    s = call.rng.choice(["present", "absent"])
    call.say("HW", call.ask(f))
    call.say("CG", call.G.pick(call.rng, call.split, "answers", f"{'yes' if s == 'present' else 'no'}_{call.lang}"))
    call.label(f, s)


def s_qa_full(call):
    f = _findings(call, 1)[0]
    s = call.rng.choice(["present", "absent"])
    call.say("HW", call.ask(f))
    prefix = ""
    if call.rng.random() < 0.5:
        prefix = ("হ্যাঁ, " if s == "present" else "না, ") if call.lang == "bn" else ("ha, " if s == "present" else "na, ")
    call.say("CG", prefix + _join(call, [(call.clause(f, s), s)]))
    call.label(f, s)


def s_qa_multi(call):
    a, b = _findings(call, 2)
    sa, sb = call.rng.choice(["present", "absent"]), call.rng.choice(["present", "absent"])
    call.say("HW", f"{call.ask(a)} {call.ask(b)}")
    call.say("CG", _join(call, [(call.clause(a, sa), sa), (call.clause(b, sb), sb)]))
    call.label(a, sa)
    call.label(b, sb)


def s_correction(call):
    f = _findings(call, 1)[0]
    first = call.rng.choice(["present", "absent"])
    last = "absent" if first == "present" else "present"
    call.say("HW", call.ask(f))
    call.say("CG", _join(call, [(call.clause(f, first), first)]))
    call.label(f, first)
    call.say("HW", "ঠিক তো?" if call.lang == "bn" else "thik to?")
    fix = "না, ভুল বলেছি, " if call.lang == "bn" else "na, vul bolsi, "
    call.say("CG", fix + _join(call, [(call.clause(f, last), last)]))
    call.label(f, last)


def s_distractor(call):
    call.say("HW", "আর কিছু?" if call.lang == "bn" else "ar kichu?")
    call.say("CG", call.G.pick(call.rng, call.split, "distractors", call.lang))


def s_hedged(call):
    f = _findings(call, 1)[0]
    call.say("HW", call.ask(f))
    call.say("CG", call.G.pick(call.rng, call.split, "hedges", call.lang) + _join(call, [(call.clause(f, "present"), "present")]))
    call.label(f, "present")


def s_quantity(call):
    if call.lang != "bn":
        return s_qa_full(call)
    fid = call.rng.choice(list(call.G.g["quantities"]))
    word, n = call.rng.choice(list(call.G.g["numbers_bn"].items()))
    tmpl = call.G.pick(call.rng, call.split, "quantities", fid, "bn")
    call.say("HW", call.G.pick(call.rng, call.split, "quantities", fid, "ask_bn"))
    call.say("CG", tmpl.replace("{n}", word) + "।")
    unit = "মাস" in tmpl
    call.quantities[fid] = n if fid != "age" else (n if unit else n * 12)
    if fid == "fever_days":
        call.label("fever", "present")


FUNCS = {"complaint": s_complaint, "qa_short": s_qa_short, "qa_full": s_qa_full, "qa_multi": s_qa_multi,
         "correction": s_correction, "distractor": s_distractor, "hedged": s_hedged, "quantity": s_quantity}


def generate(n, split, seed=0, gram=None, variants=VARIANTS):
    """n calls of one split. Deterministic in (split, seed, grammar)."""
    from .bench import asr_noise
    gram = gram or Grammar()
    calls = []
    for i in range(n):
        rng = random.Random(f"{gram.sha}:{split}:{seed}:{i}")
        variant = rng.choice(variants)
        call = Call(gram, rng, split, "bangla" if variant == "asr" else variant)
        for _ in range(rng.choice([1, 2, 2, 3, 4])):
            name = rng.choice(STRUCTURES)
            call.structures.append(name)
            FUNCS[name](call)
        turns = call.turns
        if variant == "asr":
            turns = [{**t, "text": asr_noise(t["text"], 0.12, rng)} for t in turns]
        calls.append({"id": f"synth-{split}-{seed}-{i:05d}", "split": split, "variant": variant,
                      "structures": call.structures, "turns": turns, "labels": call.labels,
                      "quantities": call.quantities, "statements": call.statements,
                      "grammar_sha256": gram.sha})
    return calls


def write(n_train=6000, n_dev=600, n_test=1200, seed=0, out=OUT):
    """Write train/dev/test JSONL plus a manifest; returns the manifest."""
    gram = Grammar()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split, n in (("train", n_train), ("dev", n_dev), ("test", n_test)):
        calls = generate(n, split, seed, gram)
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for c in calls:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        counts[split] = {"calls": n, "labels": sum(len(c["labels"]) for c in calls),
                         "present": sum(v == "present" for c in calls for v in c["labels"].values()),
                         "absent": sum(v == "absent" for c in calls for v in c["labels"].values())}
    leak = overlap(out)
    manifest = {"grammar": str(GRAMMAR.relative_to(ROOT)), "grammar_sha256": gram.sha, "seed": seed,
                "held_out_share": HELD_OUT_SHARE, "counts": counts, "caregiver_text_overlap_test_train": leak,
                "note": "Synthetic, engineer-written grammar; labels by construction. Not clinical data."}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


def overlap(out=OUT):
    """Share of test caregiver turns whose exact text also occurs in train (leakage check)."""
    def cg(split):
        with open(Path(out) / f"{split}.jsonl", encoding="utf-8") as f:
            return [t["text"] for line in f for t in json.loads(line)["turns"] if t["speaker"] == "CG"]
    train, test = set(cg("train")), cg("test")
    return round(sum(t in train for t in test) / max(1, len(test)), 4)


def load(split, out=OUT):
    with open(Path(out) / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]
