"""Evaluation harnesses (spec EVALUATION): (i) fixed replay of a dialogue, one utterance at a
time; (ii) interactive simulation where the system picks questions and a simulated caregiver
answers. Both write a trace: one record per caregiver turn with the readings, findings table,
decision, escalation, next question and call metadata, used for metrics and error analysis.
"""
import math
import time
from dataclasses import asdict

from .cache import CacheMiss
from .config import ConfigError
from .data import assert_shareable
from .safety import STATES
from .state import CallState

CALL_FIELDS = ("backend", "input_hash", "model_version", "input_tokens", "output_tokens", "latency_ms", "load_ms",
               "cost_usd", "cache_hit", "context_truncated")


def _calls(records):
    return [{k: r.get(k) for k in CALL_FIELDS} for r in records]


def recalibrate(p, temperature):
    """Temperature scaling of a 3-state reading: softmax(log p / T)."""
    logits = {s: math.log(max(p[s], 1e-12)) / temperature for s in STATES}
    top = max(logits.values())
    z = {s: math.exp(v - top) for s, v in logits.items()}
    total = sum(z.values())
    return {s: v / total for s, v in z.items()}


class Pipeline:
    """The system under study: a reader extracts findings, code and approved rules decide."""

    def __init__(self, name, make_reader, engine, registry, params, window=None, selector=None, temperature=None):
        self.name, self.make_reader, self.engine, self.registry = name, make_reader, engine, registry
        self.params, self.window, self.selector, self.temperature = params, window, selector, temperature

    @property
    def remote(self):
        return getattr(self.reader, "remote", False)

    def new_call(self, dialogue=None, card=None):
        self.reader = self.make_reader(dialogue, card)
        self.state, self.asked = CallState(self.registry, self.params, self.window), set()

    def add_turn(self, speaker, text, t=None):
        self.state.add_turn(speaker, text, t)

    def mark_asked(self, fid):
        self.asked.add(fid)
        if hasattr(self.reader, "reveal"):
            self.reader.reveal(fid)

    def after_caregiver_turn(self):
        t0 = time.perf_counter()
        window = self.state.window()
        readings, records = self.reader.read(window, list(self.registry))
        if self.temperature:
            readings = {f: recalibrate(r, self.temperature) if "present" in r else r for f, r in readings.items()}
        changes = self.state.update(readings)
        d = self.engine.decide(self.state.findings, self.state.quantities)
        escalate = self.state.escalation(self.engine)
        nq, scores = self.selector.next(self.state.findings, self.state.quantities, self.asked) if self.selector else (None, {})
        return {"decision": asdict(d), "escalate": escalate, "readings": readings,
                "window": [window[0]["i"], window[-1]["i"]],
                "findings": {f: v["state"] for f, v in self.state.findings.items()},
                "quantities": dict(self.state.quantities), "changes": changes,
                "next_question": nq, "voi": {f: list(v) for f, v in scores.items()},
                "calls": _calls(records), "system_ms": (time.perf_counter() - t0) * 1000}


class LLMSystem:
    """RQ2 comparator (a): the LLM reads the call (rolling window or full) and decides itself."""

    def __init__(self, triage, window=None, name=None):
        self.name, self.triage, self.window, self.remote = name or triage.name, triage, window, True

    def new_call(self, dialogue=None, card=None):
        self.turns = []

    def add_turn(self, speaker, text, t=None):
        self.turns.append({"i": len(self.turns), "speaker": speaker, "text": text, "t": t})

    def after_caregiver_turn(self):
        t0 = time.perf_counter()
        window = self.turns[-self.window:] if self.window else self.turns
        d, escalate, record = self.triage.decide(window)
        return {"decision": asdict(d), "escalate": ["llm requested escalation"] if escalate else [],
                "window": [window[0]["i"], window[-1]["i"]], "calls": _calls([record]),
                "system_ms": (time.perf_counter() - t0) * 1000}


def _step(system):
    """One decision; a failed model call is recorded (and counted), never silently skipped.
    Pending configuration and offline cache misses stop the run instead."""
    try:
        return system.after_caregiver_turn()
    except (ConfigError, CacheMiss, PermissionError):
        raise
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def replay(dialogue, system):
    """Mode (i): feed the dialogue one utterance at a time."""
    system.new_call(dialogue=dialogue)  # builds the reader; nothing is sent yet
    if system.remote:
        assert_shareable(dialogue)
    records = []
    for i, turn in enumerate(dialogue["turns"]):
        system.add_turn(turn["speaker"], turn["text"], turn.get("t"))
        if turn["speaker"] == "CG":
            records.append({"turn": i, "t": turn.get("t"), **_step(system)})
    return {"dialogue_id": dialogue["id"], "card_id": dialogue["card_id"], "variant": dialogue["variant"],
            "source": dialogue["source"], "system": system.name, "mode": "replay", "records": records}


def interactive(card, variant, system, caregiver, max_questions):
    """Mode (ii): the system picks each question; the simulated caregiver answers from the card."""
    system.new_call(card=card)
    records, asked, stopped_by = [], [], "max_questions"

    def feed(turns):
        for turn in turns:
            system.add_turn(turn["speaker"], turn["text"])
        records.append({"turn": len(system.state.turns) - 1, "t": None, "asked": asked[-1] if asked else None,
                        "hw": turns[0]["text"], "cg": turns[-1]["text"], **_step(system)})

    feed(caregiver.opening()[0])
    while len(asked) < max_questions:
        fid = records[-1].get("next_question")
        if fid is None:
            stopped_by = "error" if "error" in records[-1] else "stopping_rule"
            break
        asked.append(fid)
        system.mark_asked(fid)
        feed(caregiver.ask(fid)[0])
    return {"dialogue_id": f"{card['id']}__{variant}__interactive", "card_id": card["id"], "variant": variant,
            "source": "synthetic", "system": system.name, "mode": "interactive", "asked": asked,
            "questions_asked": len(asked), "stopped_by": stopped_by, "records": records}
