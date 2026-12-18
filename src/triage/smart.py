"""Smart reader: the Bangla language layer (bangla.py) around a typed-decision model.

    read(turns, finding_ids) -> (readings, call_records)      # same interface as ModelExtractor

Pipeline for one read:
1. Evidence. Code finds, per finding, the caregiver clauses that talk about it, with polarity
   (affirmed, denied: negation words, negated verbs, yes/no answers to the last question) and
   hedging. A finding with no evidence that no health-worker question asked about is "not
   discussed" without asking a model (gating), which stops a reader from turning one denial into
   "absent" for findings nobody mentioned. A finding the health worker asked about always goes to
   the model, so paraphrased answers the lexicon misses can still be read.
2. Focus. The model sees a short state: only the health-worker questions and caregiver clauses
   that carry evidence, not the whole call. Short states fit Laya's context and run faster.
3. Debiased questions. Each finding is asked with opaque option keys (A/B/C, Laya's README advises
   against boolean-word keys) under every rotation of the option order, all in one request;
   probabilities are averaged per option (Laya README "Option order": position bias).
4. Fusion. The model's distribution and the lexical one are pooled geometrically,
   p ∝ p_model^w · p_lex^(1-w), with w per backend from configs/bangla.yaml (to be refit on
   training data). With no backend (or w = 0) the reader is the lexicon alone.
Focus (smart-v2 option, `focus="finding"`): each finding is asked on its OWN focused state (its
evidence turns and the health-worker question before each), and findings with identical states
share one request. A finding's state then stays byte-identical until new evidence about it
arrives, so in a live call only the findings the last utterance touched miss the cache. The
default (`focus="shared"`, smart-v1) asks all findings on one state holding every evidence turn.
Quantities: code keeps proposing the number phrases (rule 3). Phrases are filtered by unit and
context; a single context-confirmed phrase is taken directly, otherwise the model chooses.

Everything a reading was based on is returned in the call record (`evidence`), so error
analysis can see which words drove it. Invariant 4 holds: the output is validated by
safety.validate_extraction like every other reader.
"""
import json
import math
import time

from . import bangla
from .adapters import transcript
from .cache import cached_call
from .numbers import candidates, phrases
from .safety import STATES, validate_extraction

KEYS = ("A", "B", "C")


def rotations(n):
    return [[(i + r) % n for i in range(n)] for r in range(n)]


def pool(p_model, p_lex, w):
    """Geometric pool of two 3-state distributions (weights w and 1 - w), renormalized."""
    z = {s: math.exp(w * math.log(max(p_model[s], 1e-6)) + (1 - w) * math.log(max(p_lex[s], 1e-6)))
         for s in STATES}
    total = sum(z.values())
    return {s: v / total for s, v in z.items()}


class SmartExtractor:
    """`backend`: a Laya or Jev backend (adapters.py), or None for the lexicon alone."""

    def __init__(self, backend, registry, prompts, rotate=True, gate=True, weight=None, offline=False,
                 resources=None, focus="shared", repair=True):
        if focus not in ("shared", "finding"):
            raise ValueError(f"focus must be shared or finding, not {focus!r}")
        self.backend, self.registry, self.p, self.offline = backend, registry, prompts, offline
        self.r = resources or bangla.resources()
        self.rotate, self.gate, self.focus, self.repair = rotate, gate, focus, repair
        weights = self.r.params["fusion_weight_model"]
        bname = backend.name if backend else None
        self.weight = 0.0 if backend is None else (
            weight if weight is not None else weights.get(bname, weights["default"]))
        self.name = f"{bname}-smart" if backend else "lexical"
        self.remote = bool(backend and backend.remote)

    # ------------------------------------------------------------ questions

    def _choice_question(self, fid, order):
        f, cue = self.registry[fid], self.r.cues.get(fid, {})
        label = cue.get("label_bn")
        bn = f" ({label})" if label else ""
        crit = {s: self.p["criteria"][s].format(en=f["en"], examples="") for s in STATES}
        keyed = [(KEYS[i], crit[s]) for i, s in enumerate(STATES)]
        return {"type": "choice", "instructions": self.p["instructions"].format(en=f["en"], bn=bn),
                "criteria": {keyed[i][0]: keyed[i][1] for i in order}}

    def _focus_state(self, turns, used):
        """The HW questions and CG turns that carry evidence for any asked finding, in call order."""
        keep = set()
        for i, t in enumerate(turns):
            if t.get("i", i) in used:
                keep.add(i)
                if i and turns[i - 1]["speaker"] == "HW":
                    keep.add(i - 1)
        return transcript([t for i, t in enumerate(turns) if i in keep])

    def plan(self, turns, choice):
        """(evidence, answered, findings to ask the model, focused state): the same choices
        `read` makes, exposed so fine-tuning trains on exactly the inputs used at inference."""
        turns, _ = bangla.repair_turns(turns, self.r) if self.repair else (turns, None)
        ev = bangla.evidence(turns, choice, self.r)
        answered = {f: t for f, t in bangla.asked_findings(turns, choice, self.r).items() if t is not None}
        ask = [f for f in choice if ev[f] or f in answered or not self.gate]
        used = {e.turn for f in ask for e in ev[f]} | {answered[f] for f in ask if f in answered}
        return ev, answered, ask, self._focus_state(turns, used) or transcript(turns[-1:])

    # ------------------------------------------------------------ read

    def read(self, turns, fids):
        t0 = time.perf_counter()
        turns, repairs = bangla.repair_turns(turns, self.r) if self.repair else (turns, [])  # ASR spellings (logged)
        choice = [f for f in fids if self.registry[f]["answer_type"] == "choice3"]
        ev = bangla.evidence(turns, choice, self.r)
        lex = {f: bangla.lexical_reading(ev[f], self.r) for f in choice}
        answered = {f: t for f, t in bangla.asked_findings(turns, choice, self.r).items() if t is not None}
        # A finding goes to the model when the caregiver said something about it (lexical
        # evidence) or answered a health-worker question about it (paraphrases the lexicon misses).
        ask = [f for f in choice if ev[f] or f in answered or not self.gate]
        readings, records, questions, options = {}, [], {}, {}

        for fid in fids:
            if self.registry[fid]["answer_type"] == "choice3":
                continue
            fitting = bangla.quantity_spans(turns, fid, phrases, self.r)
            cg_text = "\n".join(t["text"] for t in turns if t["speaker"] == "CG")
            if self.backend is None or (len(set(fitting)) == 1 and fitting):
                readings[fid] = {"span": fitting[0] if fitting else None}
            elif found := (list(dict.fromkeys(fitting)) or candidates(cg_text))[:20]:
                keys = [chr(ord("A") + i) for i in range(len(found))]
                crit = {k: f"“{c}”" for k, c in zip(keys, found)}
                crit["none"] = self.p["quantity_none"]
                questions[fid] = {"type": "choice", "criteria": crit, "instructions":
                                  self.p["quantity_instructions"].format(en=self.registry[fid]["en"])}
                options[fid] = dict(zip(keys, found))
            else:
                readings[fid] = {"span": None}

        model_p = {}
        choice_q = {}
        if self.backend is not None and self.weight > 0:
            for fid in ask:
                orders = rotations(3) if self.rotate else [[0, 1, 2]]
                for k, order in enumerate(orders):
                    choice_q[f"{fid}@{k}"] = self._choice_question(fid, order)
        groups = []  # (state, questions): one model request each
        if self.focus == "shared":
            questions.update(choice_q)
            if questions:
                used = {e.turn for f in ask for e in ev[f]} | {answered[f] for f in ask if f in answered}
                if options:
                    used |= {t.get("i", i) for i, t in enumerate(turns) if t["speaker"] == "CG"
                             and any(s in t["text"] for o in options.values() for s in o.values())}
                groups.append((self._focus_state(turns, used) or transcript(turns[-1:]), questions))
        else:
            by_state = {}
            for fid in (ask if choice_q else []):
                used = {e.turn for e in ev[fid]} | ({answered[fid]} if fid in answered else set())
                state = self._focus_state(turns, used) or transcript(turns[-1:])
                key = json.dumps(state, ensure_ascii=False, sort_keys=True)  # a state may be a turn list
                by_state.setdefault(key, (state, {}))[1].update({q: v for q, v in choice_q.items() if q.split("@")[0] == fid})
            if questions:  # quantity questions: the caregiver turns holding the candidate phrases
                used = {t.get("i", i) for i, t in enumerate(turns) if t["speaker"] == "CG"
                        and any(s in t["text"] for o in options.values() for s in o.values())}
                state = self._focus_state(turns, used) or transcript(turns[-1:])
                key = json.dumps(state, ensure_ascii=False, sort_keys=True)
                by_state.setdefault(key, (state, {}))[1].update(questions)
            groups = list(by_state.values())
        answers = {}
        for state, qs in groups:
            rec = cached_call(self.backend.name, {"version": self.backend.version, "state": state,
                                                  "questions": qs, "reader": "smart-v1" if self.focus == "shared"
                                                  else "smart-v2"},
                              self.backend, offline=self.offline)
            records.append(rec)
            answers.update(rec["raw_output"]["answers"])
        if groups:
            for fid, opts in options.items():
                readings[fid] = {"span": opts.get(answers[fid]["choice"])}
            for fid in ask:
                rows = [answers[q]["probabilities"] for q in answers if q.split("@")[0] == fid and "@" in q]
                if rows:
                    avg = {s: sum(row[KEYS[i]] for row in rows) / len(rows) for i, s in enumerate(STATES)}
                    total = sum(avg.values())
                    model_p[fid] = {s: v / total for s, v in avg.items()}

        for fid in choice:
            if fid not in model_p:
                readings[fid] = lex[fid]
            elif not ev[fid]:  # asked, but the lexicon heard nothing: it has no information to pool
                readings[fid] = model_p[fid]
            else:
                readings[fid] = pool(model_p[fid], lex[fid], self.weight)

        meta = {"backend": self.name, "model_version": self.version, "input_tokens": sum(
            r.get("input_tokens") or 0 for r in records), "latency_ms": (time.perf_counter() - t0) * 1000,
                "cost_usd": sum((r.get("cost_usd") or 0) for r in records if not r.get("cache_hit")),
                "cache_hit": bool(records) and all(r.get("cache_hit") for r in records),
                "context_truncated": any(r.get("context_truncated") for r in records),
                "asked": ask, "gated": [f for f in choice if f not in ask],
                "evidence": {f: [e.as_dict() for e in ev[f]] for f in choice if ev[f]},
                "model_calls": len(records), "lexicon_sha256": self.r.sha, "asr_repairs": repairs}
        return validate_extraction(readings, self.registry), [meta]

    @property
    def version(self):
        v = self.backend.version if self.backend else None
        if isinstance(v, dict):  # Laya: checkpoint@sha or repo/subfolder@revision
            v = (f"{v['checkpoint']}@{v['weights_sha256'][:12]}" if "checkpoint" in v
                 else f"{v['repo']}/{v['subfolder']}@{v['revision'][:8]}")
        tag = "smart-v1" if self.focus == "shared" else "smart-v2"
        return f"{tag} lexicon={self.r.sha[:8]} w={self.weight:g}" + (f" + {v}" if v else "")
