"""Model adapters (spec B). Every reader has one interface:

    read(turns, finding_ids) -> (readings, call_records)

`readings` is validated by safety.validate_extraction: a probability over present / absent /
not_discussed per choice3 finding, and {"span": phrase or None} per quantity finding. The phrase
is always one found by code (numbers.candidates); a model only chooses among them. Code never
lets a reader output a diagnosis or a disposition (invariant 4).

Laya and TypeSafe Jev share one wire format: Laya's README ("Self-Hosting: HTTP Server
(Jev-compatible)") states its answer payload is schema-identical to Jev's, so one question
builder serves both.
"""
import json
import os
import re
import time
import urllib.error
from pathlib import Path
import urllib.request

from .bangla import quantity_spans
from .cache import cached_call, provider_error
from .config import _unfilled, require
from .llm import complete_json
from .numbers import candidates, lexicon, norm, phrases, tokens
from .safety import STATES, URGENCY, Decision, validate_extraction

UNIT_WORD = {"months": "months", "days": "days", "doses": "times", "breaths_per_minute": ""}
CLAUSE = re.compile(r"[,;।!?]|\.(?!\d)")  # a negation cue only applies within its clause


def transcript(turns):
    return [f"{t['speaker']}: {t['text']}" for t in turns]


class Questions:
    """Typed questions from the registry and configs/prompts.yaml `extraction` templates."""

    def __init__(self, registry, prompts, qtype="choice", examples=True):
        self.registry, self.p, self.qtype, self.examples = registry, prompts, qtype, examples

    def finding(self, fid):
        f, p = self.registry[fid], self.p
        bn = "" if _unfilled(f["bn"]) else p["bn"].format(bn=f["bn"])
        syn = f["synonyms_bn"]
        ex = p["examples"].format(examples=", ".join(syn)) if self.examples and isinstance(syn, list) and syn else ""
        if self.qtype == "noul":
            return {"type": "noul", "instructions": p["noul_instructions"].format(en=f["en"], bn=bn)}
        return {"type": "choice", "instructions": p["instructions"].format(en=f["en"], bn=bn),
                "criteria": {s: p["criteria"][s].format(en=f["en"], examples=ex) for s in STATES}}

    def quantity(self, fid, phrases_):
        keys = [chr(ord("A") + i) for i in range(len(phrases_))]
        crit = {k: f"“{c}”" for k, c in zip(keys, phrases_)}
        crit["none"] = self.p["quantity_none"]
        q = {"type": "choice", "instructions": self.p["quantity_instructions"].format(en=self.registry[fid]["en"]),
             "criteria": crit}
        return q, dict(zip(keys, phrases_))


class Laya:
    """Local Laya checkpoint. API per the laya 0.3.11 README "Single-Model Mode (Direct SDK)":
    `laya.load(path, subfolder=..., device=...)`, `agent.predict(state, questions)` ->
    {"answers", "usage": {"input_tokens"}}. `laya.load` takes no revision, so the checkpoint is
    pinned by downloading that commit with `huggingface_hub.snapshot_download(repo_id, revision,
    allow_patterns)` and loading the local path (laya/agent.py: a local path is not re-downloaded).
    Context limit (README "Honest limits"): multilingual max_len 1024 with head_max_len 256, about
    768 tokens for the state, and a list state is truncated from the left. Truncation is logged.
    """
    name, remote = "laya", False

    def __init__(self, repo="convaiinnovations/laya", subfolder="multilingual",
                 revision="aa8c91ca088ec597df95a0d1c76b3063cb2ae5e8", package_version="0.3.11", device=None,
                 path=None):
        """`path`: a local checkpoint directory (a fine-tuned model from `python -m triage finetune`).
        It is pinned by the sha256 of its weights, read from its training_manifest.json and checked
        against the file at load time. `device`: default $TRIAGE_LAYA_DEVICE, else cpu (GPU benches)."""
        self.device = device or os.environ.get("TRIAGE_LAYA_DEVICE") or "cpu"
        self._agent, self.path = None, path
        if path:
            self.name = "laya-ft"
            manifest = json.loads((Path(path) / "training_manifest.json").read_text(encoding="utf-8"))
            self.manifest = manifest
            self.version = {"checkpoint": Path(path).name, "weights_sha256": manifest["weights_sha256"],
                            "laya": package_version}
            if os.environ.get("TRIAGE_LAYA_QUANT"):  # part of the cache key: quantised outputs never replay fp32 ones
                self.version["quant"] = os.environ["TRIAGE_LAYA_QUANT"]
        else:
            self.version = {"repo": repo, "subfolder": subfolder, "revision": revision, "laya": package_version}

    def _load(self):
        import laya
        import torch
        # torch defaults to the physical-core count (4 on the dev laptop); all logical cores measured
        # 1.3-1.9x faster on an i5-1145G7 (2026-10-04). Thread count does not change the numerics.
        torch.set_num_threads(int(os.environ.get("TRIAGE_TORCH_THREADS") or os.cpu_count() or 1))
        v = self.version
        if self.path:
            from .finetune import sha256_file
            if laya.__version__ != v["laya"]:
                raise RuntimeError(f"laya {laya.__version__} installed, {v['laya']} pinned")
            if sha256_file(Path(self.path) / "model.safetensors") != v["weights_sha256"]:
                raise RuntimeError(f"{self.path}: weights do not match training_manifest.json")
            self._agent = laya.load(str(self.path), device=self.device)
            quant = os.environ.get("TRIAGE_LAYA_QUANT")
            if quant in ("int8", "int8-mlp"):  # T12: dynamic int8 on the encoder's Linear layers (or its MLPs only), CPU
                m = self._agent.model  # encoder = 306M of 321M; the 14M head reads .weight directly, so it stays fp32
                spec = {torch.nn.Linear} if quant == "int8" else {
                    n: torch.ao.quantization.default_dynamic_qconfig for n, mod in m.encoder.named_modules()
                    if ".mlp." in f".{n}." and isinstance(mod, torch.nn.Linear)}
                m.encoder = torch.ao.quantization.quantize_dynamic(m.encoder, spec, dtype=torch.qint8)
            return self._agent
        from huggingface_hub import snapshot_download
        if laya.__version__ != v["laya"]:
            raise RuntimeError(f"laya {laya.__version__} installed, {v['laya']} pinned")
        path = snapshot_download(v["repo"], revision=v["revision"], allow_patterns=[
            f"{v['subfolder']}/{n}" for n in ("rl_agent_config.json", "model.safetensors", "tokenizer/*", "encoder/*")])
        self._agent = laya.load(path, subfolder=v["subfolder"], device=self.device)
        return self._agent

    def __call__(self, request):
        t0 = time.perf_counter()
        agent = self._agent or self._load()
        load_ms = (time.perf_counter() - t0) * 1000  # one-off model load, excluded from latency metrics
        from laya.common import serialize_state  # the serializer predict() itself uses (laya/common.py)
        n_state = len(agent.tok(serialize_state(request["state"]), add_special_tokens=False)["input_ids"])
        budget = agent.cfg.get("max_len", 512) - agent.cfg.get("head_max_len", 192)
        res = agent.predict(request["state"], request["questions"])
        v = self.version
        mv = (f"laya=={v['laya']} {v['checkpoint']}@{v['weights_sha256'][:12]}" if self.path
              else f"laya=={v['laya']} {v['repo']}/{v['subfolder']}@{v['revision']}")
        return res, {"model": self.name, "model_version": mv,
                     "input_tokens": res["usage"]["input_tokens"], "output_tokens": 0, "cost_usd": 0.0,
                     "state_tokens": n_state, "context_truncated": n_state > budget, "load_ms": load_ms}


class Jev:
    """TypeSafe Jev, reached directly or through OpenRouter; both speak TypeSafe's wire format.

    typesafe (docs.typesafe.ai "API reference", "Models"): POST https://api.typesafe.ai/v1/systemone,
      `Authorization: Bearer` from TYPESAFE_API_KEY, body {state, model, questions}; response
      {model, answers, usage: {input_tokens, output_tokens}}; retry 429/529 with backoff. Pin a
      versioned id (`jev-1.13.0`), not an alias; $0.042 per million input tokens, output free.
    openrouter (openrouter.ai/docs "Submit a System One request", "Jev SDK for TypeScript and
      Python"): POST https://openrouter.ai/api/v1/systemone, Bearer OPENROUTER_API_KEY, same body;
      response adds `id`, `provider`, `usage.cost`, and `model` is the dated build that served it.
      `provider: {only: [typesafe], allow_fallbacks: false}` (ProviderPreferences) keeps any other
      provider from answering.
    A response from any build other than the pinned one is rejected.
    """
    name, remote = "jev", True
    USD_PER_INPUT_TOKEN = 0.042 / 1e6
    ROUTES = {
        "typesafe": {"url": "https://api.typesafe.ai/v1/systemone", "key_env": "TYPESAFE_API_KEY",
                     "model": "jev-1.13.0", "served": "jev-1.13.0", "extra": {}},
        "openrouter": {"url": "https://openrouter.ai/api/v1/systemone", "key_env": "OPENROUTER_API_KEY",
                       "model": "typesafe/jev-1.13", "served": "typesafe/jev-1.13-20260917",
                       "extra": {"provider": {"only": ["typesafe"], "allow_fallbacks": False}}},
    }

    def __init__(self, via="typesafe"):
        self.route = self.ROUTES[via]
        self.model = self.route["model"]
        self.version = f"{self.route['served']} via {via}"

    def __call__(self, request):
        r = self.route
        key = os.environ.get(r["key_env"])
        if not key:
            raise RuntimeError(f"{r['key_env']} is not set")
        body = json.dumps({"state": request["state"], "model": self.model, "questions": request["questions"],
                           **r["extra"]}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(r["url"], data=body, method="POST", headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=120) as http:
                    resp = json.load(http)
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 529) and attempt < 5:
                    time.sleep(float(e.headers.get("retry-after") or 2 ** attempt))
                    continue
                raise RuntimeError(f"Jev HTTP {e.code}: {provider_error(e.read())}") from None
        if resp["model"] != r["served"]:
            raise RuntimeError(f"Jev answered with {resp['model']}, {r['served']} pinned")
        u = resp["usage"]
        return resp, {"model": "jev", "model_version": resp["model"], "provider": resp.get("provider"),
                      "request_id": resp.get("id"), "input_tokens": u["input_tokens"],
                      "output_tokens": u["output_tokens"],
                      "cost_usd": u.get("cost", u["input_tokens"] * self.USD_PER_INPUT_TOKEN),
                      "context_truncated": False}


class ModelExtractor:
    """Reads findings with a typed-decision backend (Laya or Jev)."""

    def __init__(self, backend, registry, prompts, qtype="choice", examples=True, group_size=None, offline=False):
        self.backend, self.registry, self.offline = backend, registry, offline
        self.q = Questions(registry, prompts, qtype, examples)
        self.group_size = group_size
        self.remote = backend.remote

    def read(self, turns, fids):
        questions, options, readings = {}, {}, {}
        text = "\n".join(t["text"] for t in turns)
        for fid in fids:
            if self.registry[fid]["answer_type"] == "choice3":
                questions[fid] = self.q.finding(fid)
            elif (fit := quantity_spans(turns, fid, phrases)) and not phrases(fit[0]):
                readings[fid] = {"span": fit[0]}  # the latest statement is a denial ("no vaccine yet"): 0, by code
            elif found := self.offered(turns, fid, text)[:26]:
                questions[fid], options[fid] = self.q.quantity(fid, found)
            else:
                readings[fid] = {"span": None}
        ids, records = list(questions), []
        size = self.group_size or max(1, len(ids))
        for k in range(0, len(ids), size):
            group = {i: questions[i] for i in ids[k:k + size]}
            rec = cached_call(self.backend.name, {"version": self.backend.version, "state": transcript(turns),
                                                  "questions": group}, self.backend, offline=self.offline)
            records.append(rec)
            for fid, ans in rec["raw_output"]["answers"].items():
                readings[fid] = self._parse(ans, options.get(fid))
        return validate_extraction(readings, self.registry), records

    def offered(self, turns, fid, text):
        """The number phrases the model may choose from for quantity `fid`."""
        return candidates(text)

    @staticmethod
    def _parse(ans, options):
        if options is not None:
            return {"span": options.get(ans["choice"])}
        if ans["type"] == "noul":  # ablation: a yes/no answer cannot say "not discussed"
            return {"present": ans["noul"], "absent": 1 - ans["noul"], "not_discussed": 0.0}
        total = sum(ans["probabilities"][s] for s in STATES)  # answers are rounded; renormalize
        return {s: ans["probabilities"][s] / total for s in STATES}


def _one_hot(label):
    return {s: float(s == label) for s in STATES}


def _span(value, unit):
    return f"{value:g} {UNIT_WORD[unit]}".strip()


class OracleExtractor:
    """Upper bound: gold labels read perfectly (spec B). `gold` maps turn index -> {finding: label},
    labels as annotated per utterance; a reading is the latest labelled statement in the window."""
    name, remote = "oracle", False

    def __init__(self, registry, gold):
        self.registry, self.gold = registry, gold

    def read(self, turns, fids):
        latest = {}
        for t in turns:
            latest.update(self.gold.get(t["i"], {}))
        out = {}
        for fid in fids:
            f, v = self.registry[fid], latest.get(fid)
            if f["answer_type"] == "choice3":
                out[fid] = _one_hot(v or "not_discussed")
            else:
                out[fid] = {"span": None if v is None else _span(v, f["unit"])}
        return validate_extraction(out, self.registry), []


class CardOracle(OracleExtractor):
    """Interactive upper bound: a finding's card truth is read perfectly once it has been asked."""

    def __init__(self, registry, card):
        super().__init__(registry, {})
        self.card, self.asked = card, set()

    def reveal(self, fid):
        self.asked.add(fid)

    def read(self, turns, fids):
        truth = dict(self.card["true_findings"], age=self.card["age_months"])
        known = {f: truth[f] for f in self.asked if f in truth}
        self.gold = {turns[-1]["i"]: known} if turns else {}
        return super().read(turns[-1:], fids)


class ChecklistExtractor:
    """RQ2 comparator (b): a fixed checklist matched by keywords, no model. A finding is present
    when a clinician synonym occurs in a caregiver turn, absent when a negation cue follows
    within `window` tokens; the latest mention wins. Quantities: the latest phrase with the
    finding's unit. Needs clinician synonyms and reviewed negation cues (configs)."""
    name, remote = "checklist", False

    def __init__(self, registry, negation_cues=None, window=3):
        self.registry, self.window = registry, window
        cues = negation_cues if negation_cues is not None else require(
            lexicon()["negation_cues"], "negation_cues in configs/lexicon.yaml")
        self.cues = {norm(c) for c in cues}
        self.terms = {}
        for fid, f in registry.items():
            if f["answer_type"] == "choice3":
                self.terms[fid] = [norm(s) for s in require(f["synonyms_bn"], f"synonyms_bn of {fid}")]

    def read(self, turns, fids):
        out = {}
        cg = [t for t in turns if t["speaker"] == "CG"]
        for fid in fids:
            f = self.registry[fid]
            if f["answer_type"] != "choice3":
                base = {"months": "months", "days": "days", "doses": "count", "breaths_per_minute": "count"}[f["unit"]]
                spans = [s for t in cg for s, _, b in phrases(t["text"]) if b == base]
                out[fid] = {"span": spans[-1] if spans else None}
                continue
            label = "not_discussed"
            for clause in (c for t in cg for c in CLAUSE.split(t["text"])):
                toks = [norm(x) for x in tokens(clause)]
                joined = " ".join(toks)
                for term in self.terms[fid]:
                    at = joined.find(term)
                    if at < 0:
                        continue
                    k = joined[:at].count(" ") + term.count(" ") + 1  # token index after the term
                    label = "absent" if self.cues & set(toks[k:k + self.window]) else "present"
            out[fid] = _one_hot(label)
        return validate_extraction(out, self.registry), []


BASELINE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["isolate", "p_isolate", "urgency", "p_urgency", "escalate"],
    "properties": {
        "isolate": {"type": "boolean"}, "p_isolate": {"type": "number"},
        "urgency": {"type": "string", "enum": list(URGENCY)},
        "p_urgency": {"type": "object", "additionalProperties": False, "required": list(URGENCY),
                      "properties": {u: {"type": "number"} for u in URGENCY}},
        "escalate": {"type": "boolean"},
    },
}


class LLMTriage:
    """RQ2 comparator (a): an LLM reads the call and outputs the disposition itself. This is the
    design the study compares against, so invariants are deliberately NOT applied to it."""
    remote = True

    def __init__(self, provider, model, prompts, effort=None, offline=False):
        self.name = f"llm-{model}"
        self.provider, self.model, self.p, self.effort, self.offline = provider, model, prompts, effort, offline

    def decide(self, turns):
        out, rec = complete_json(self.provider, self.model, self.p["system"],
                                 self.p["user"].format(transcript="\n".join(transcript(turns))),
                                 BASELINE_SCHEMA, effort=self.effort, offline=self.offline)
        total = sum(max(0.0, out["p_urgency"][u]) for u in URGENCY)
        p_urgency = {u: max(0.0, out["p_urgency"][u]) / total for u in URGENCY}
        p_isolate = min(1.0, max(0.0, out["p_isolate"]))
        return Decision(p_isolate, out["isolate"], p_urgency, out["urgency"]), out["escalate"], rec
