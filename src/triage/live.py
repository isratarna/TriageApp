"""Live-testing server:  python -m triage live [--open]

A local research demo, not a clinical tool. The browser transcribes Bangla speech (Web Speech
API); after each utterance the page sends the call so far here, and a reader (Jev or Laya)
scores every finding. ISOLATE / URGENCY / NEXT_QUESTION / ESCALATE are computed only when the
clinical rules and parameters in configs/ are filled in; until then the reason is returned.

Security model (local research tool):
- Binds to loopback only. The page needs a secure context for the microphone, which browsers
  grant to http://localhost; API keys stay in this process and never reach the browser.
- Host allow-list (DNS rebinding), same-origin checks on POST (a web page elsewhere cannot spend
  API credit), JSON-only bodies with a size cap, strict request schemas, a rate limit, and a
  Content-Security-Policy that allows only this origin.
- Scoring requires the operator's attestation that the session contains no patient data
  (protocol rule 8): spoken text is sent to the reader and cached on disk (cache/live-*/, kept
  TRIAGE_CACHE_HOURS hours, default 12); logs/ hold no transcript text.
"""
import importlib.util
import json
import logging
import os
import shutil
import threading
import time
import uuid
import webbrowser
from pathlib import Path
from typing import Literal

import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .adapters import Jev, Laya, ModelExtractor
from .bangla import normalize_transcript, repair_turns
from .bangla import resources as bangla_resources
from .cache import LIVE_PREFIX, ROOT, purge_expired
from .smart import SmartExtractor
from .config import CONFIG_DIR, ConfigError, _unfilled, load_config, load_params, load_registry, load_rules
from .numbers import parse
from .safety import STATES

log = logging.getLogger("triage.live")
STATIC = Path(__file__).parent / "live_static"  # hw.html: the health-worker page, at /; index.html: the researcher workbench, at /lab
LOOPBACK = ("127.0.0.1", "localhost")
MAX_BODY = 256 * 1024
MAX_AUDIO = 10 * 1024 * 1024  # one utterance of 16 kHz WAV is ~32 kB/s
MAX_UPLOAD = 100 * 1024 * 1024  # one recording, any supported format
UPLOADS = ROOT / "runs" / "live-uploads"  # git-ignored; one folder per recording, deleted from the page
MAX_TURNS, MAX_TEXT = 200, 2000
CONFIG_FILES = ("findings.yaml", "rules.yaml", "analysis.yaml", "prompts.yaml", "lexicon.yaml")
RULES_FILE = CONFIG_DIR / "rules.yaml"  # editable from the page (Settings > Clinical rules)
FINDINGS_FILE = CONFIG_DIR / "findings.yaml"  # editable from the page too (safety classes, wording)
UPLOAD_ID = r"^[0-9a-f]{32}$"
SPEND_FILE = ROOT / "logs" / "spend.json"  # today's (UTC) remote spend, kept across restarts


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    speaker: Literal["HW", "CG"]
    text: str = Field(min_length=1, max_length=MAX_TEXT)
    t: float | None = Field(default=None, ge=0, le=24 * 3600)

    @field_validator("text")
    @classmethod
    def clean(cls, v):
        v = normalize_transcript(v)  # NFC + collapsed whitespace: browsers differ in Bangla composition
        if not v:
            raise ValueError("empty after trimming")
        return v


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reader: Literal["bert", "jev", "laya", "jev-smart", "laya-smart", "laya-smart-fast", "lexical"]
    window: int | None = Field(default=None, ge=1, le=MAX_TURNS)  # None = the whole call
    turns: list[Turn] = Field(min_length=1, max_length=MAX_TURNS)
    no_patient_data: Literal[True]  # operator attestation, required on every request
    seq: int = Field(default=0, ge=0)


class RulesUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=MAX_BODY // 2)
    file: Literal["rules", "findings"] = "rules"


class PieceRequest(BaseModel):
    """Transcribe seconds [start, end] of an uploaded recording."""
    model_config = ConfigDict(extra="forbid")
    start: float = Field(ge=0, le=24 * 3600)
    end: float = Field(ge=0, le=24 * 3600)
    engine: str
    bias: bool = True
    no_patient_data: Literal[True]


class DeleteUploads(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str | None = Field(default=None, pattern=UPLOAD_ID)  # None = every uploaded recording


class RateLimiter:
    """Token bucket for the whole process (one operator): caps API spend from a runaway page."""

    def __init__(self, per_minute):
        self.capacity = self.tokens = float(per_minute)
        self.rate, self.last, self.lock = per_minute / 60.0, time.monotonic(), threading.Lock()

    def take(self):
        with self.lock:
            now = time.monotonic()
            self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
            self.last = now
            if self.tokens < 1:
                return (1 - self.tokens) / self.rate
            self.tokens -= 1
            return 0.0


class LockedReader:
    """Serializes calls to a reader that is not thread-safe (a local model)."""

    def __init__(self, reader, lock, version=None):
        """version: put it and the time on each record, for a reader that reports neither (BertReader)."""
        self.reader, self.lock, self.remote, self.version = reader, lock, reader.remote, version

    def read(self, turns, fids):
        with self.lock:
            t0 = time.perf_counter()
            # The model knows only real spellings (যর is not জ্বর to it). Unambiguous repairs only: an
            # ambiguous one can turn a wrong word into a finding. dev-A: one more answer right, none lost net.
            turns, repairs = repair_turns(turns, ambiguous=False) if self.version else (turns, [])
            readings, records = self.reader.read(turns, fids)
            if self.version:
                ms = round((time.perf_counter() - t0) * 1000, 1)
                records = [{"model_version": self.version, "latency_ms": ms, "asr_repairs": repairs, **r} for r in records]
            return readings, records


def fired_rules(rules, findings, quantities):
    """Rules whose every condition holds on the committed findings and parsed numbers, for the page's
    "because". An unknown number means not fired. The decision itself comes from the engine, not from here."""
    from .engine import OPS

    def holds(fid, cond):
        if isinstance(cond, str):
            return findings.get(fid) == cond
        (op, value), = cond.items()
        x = quantities.get(fid)
        return x is not None and OPS[op](x, value)
    return [{"id": r["id"], "then": r.get("then"), "source": r.get("source")}
            for r in rules["isolate_rules"] + rules["urgency_rules"]
            if all(holds(f, c) for f, c in r["when"].items())]


def load_scripts(registry, path=CONFIG_DIR / "live_scripts.yaml"):
    """Scripts for reading aloud, checked against the registry at startup (fail fast)."""
    data, _ = load_config(path)
    for s in data["scripts"]:
        for line in s["lines"]:
            if line["speaker"] not in ("HW", "CG") or not line["text"].strip():
                raise ConfigError(f"script {s['id']}: bad line {line}")
            for fid, v in line.get("expect", {}).items():
                f = registry.get(fid)
                ok = f and (v in ("present", "absent") if f["answer_type"] == "choice3" else type(v) in (int, float))
                if not ok:
                    raise ConfigError(f"script {s['id']}: bad expectation {fid}: {v!r}")
    return [{k: s[k] for k in ("id", "title", "variant", "tags", "lines")} for s in data["scripts"]]


class LiveService:
    def __init__(self, use_laya=True, rate_per_minute=60, laya_checkpoint=None, bert_checkpoint=None):
        self.laya_checkpoint = laya_checkpoint or os.environ.get("TRIAGE_LAYA_CHECKPOINT") or None
        self.bert_checkpoint = bert_checkpoint or os.environ.get("TRIAGE_BERT_CHECKPOINT") or None
        self.started = time.time()
        self._purged = 0.0
        self.purge_cache()
        self.registry = load_registry()
        self.prompts = yaml.safe_load((CONFIG_DIR / "prompts.yaml").read_text(encoding="utf-8"))
        self.scripts = load_scripts(self.registry)
        self.limiter = RateLimiter(rate_per_minute)
        self.cap_usd = float(os.environ.get("TRIAGE_DAILY_CAP_USD", "1.00"))
        self._spend_lock = threading.Lock()
        self.readers, self.reader_state = {}, {}
        self._setup_lexical()
        self._setup_jev()
        self._setup_laya(use_laya)
        self._setup_bert()
        self._study, self._study_key, self._study_lock = None, None, threading.Lock()

    # ------------------------------------------------------------ readers

    def _setup_lexical(self):
        try:
            reader = SmartExtractor(None, self.registry, self.prompts["extraction"])
        except (ConfigError, KeyError) as e:
            self.reader_state["lexical"] = {"status": "error", "detail": f"configs/bangla.yaml: {e}"}
            return
        self.readers["lexical"] = reader
        self.reader_state["lexical"] = {"status": "ready", "detail": f"Bangla language layer only ({reader.version})"}

    def _setup_jev(self):
        via = "openrouter" if os.environ.get("OPENROUTER_API_KEY") else (
            "typesafe" if os.environ.get("TYPESAFE_API_KEY") else None)
        if via is None:
            for name in ("jev", "jev-smart"):
                self.reader_state[name] = {"status": "unavailable",
                                           "detail": "set OPENROUTER_API_KEY (or TYPESAFE_API_KEY) and restart"}
            return
        backend = Jev(via=via)
        backend.name = LIVE_PREFIX + backend.name  # own cache folder, purged by age (research replays use cache/jev/)
        self.readers["jev"] = ModelExtractor(backend, self.registry, self.prompts["extraction"])
        self.reader_state["jev"] = {"status": "ready", "detail": f"{backend.version}"}
        smart = SmartExtractor(backend, self.registry, self.prompts["extraction"])
        self.readers["jev-smart"] = smart
        self.reader_state["jev-smart"] = {"status": "ready", "detail": smart.version}

    def _setup_laya(self, use_laya):
        def mark(status, detail):
            for name in ("laya", "laya-smart", "laya-smart-fast"):
                self.reader_state[name] = {"status": status, "detail": detail, **(
                    {"fine_tuned": Path(self.laya_checkpoint).name} if self.laya_checkpoint else {})}
        if not use_laya:
            mark("unavailable", "disabled (--no-laya)")
            return
        if importlib.util.find_spec("laya") is None:
            mark("unavailable", 'laya is not installed (pip install -e ".[laya]")')
            return
        try:
            backend = Laya(path=self.laya_checkpoint) if self.laya_checkpoint else Laya()
        except (OSError, KeyError, ValueError) as e:
            mark("error", f"checkpoint {self.laya_checkpoint}: {e}")
            return
        mark("loading", "loading the checkpoint on CPU")

        def warm():
            try:
                backend._load()
                lock = threading.Lock()  # one model, shared by both readers
                self.readers["laya"] = LockedReader(
                    ModelExtractor(backend, self.registry, self.prompts["extraction"]), lock)
                # Fast: one option order instead of three rotations. Probe v2: accuracy on stated
                # findings 0.911 vs 0.889, median 0.7 s vs 1.8 s (runs/bench/baseline-probe-v2).
                self.readers["laya-smart-fast"] = LockedReader(
                    SmartExtractor(backend, self.registry, self.prompts["extraction"], rotate=False), lock)
                self.readers["laya-smart"] = LockedReader(
                    SmartExtractor(backend, self.registry, self.prompts["extraction"]), lock)
                v = backend.version
                mark("ready", f"fine-tuned {v['checkpoint']} sha256 {v['weights_sha256'][:12]} (laya=={v['laya']})"
                     if self.laya_checkpoint else f"laya=={v['laya']} {v['subfolder']}@{v['revision'][:8]}")
            except Exception as e:  # reported on the page; the server keeps running with other readers
                log.exception("Laya failed to load")
                mark("error", f"{type(e).__name__}: {e}")
        threading.Thread(target=warm, name="laya-warmup", daemon=True).start()

    def _setup_bert(self):
        """The final model: a plain encoder (mmBERT-small) fine-tuned by `bert-train`."""
        ckpt, label = self.bert_checkpoint, {}

        def mark(status, detail):
            self.reader_state["bert"] = {"status": status, "detail": detail, **label}
        if not ckpt:
            mark("unavailable", "start with --bert-checkpoint DIR (or set TRIAGE_BERT_CHECKPOINT)")
            return
        try:
            m = json.loads(Path(ckpt, "training_manifest.json").read_text(encoding="utf-8"))
            label["fine_tuned"], base = m["name"], m["base"]
            label["numbers"] = bool(m.get("quantities"))  # trained with --numbers
            if not Path(ckpt, "model.pt").is_file():
                raise OSError("no model.pt in this folder")
        except (OSError, KeyError, ValueError) as e:
            mark("error", f"checkpoint {ckpt}: {type(e).__name__}: {e}")
            return
        mark("loading", "loading the checkpoint")

        def warm():
            try:
                from .bert_baseline import BertReader
                from .finetune import sha256_file
                reader = BertReader(ckpt)
                sha = sha256_file(Path(ckpt, "model.pt"))[:12]  # the manifest holds no weights hash
                # shortcut: BertReader does not say when it cut the start of a long call, so the page cannot
                # warn; pass context_truncated through once its records carry it.
                self.readers["bert"] = LockedReader(reader, threading.Lock(), f"{m['name']} sha256 {sha} ({base})")
                mark("ready", f"fine-tuned {m['name']} sha256 {sha} ({base})")
            except Exception as e:  # reported on the page; the server keeps running with other readers
                log.exception("the BERT checkpoint failed to load")
                mark("error", f"{type(e).__name__}: {e}")
        threading.Thread(target=warm, name="bert-warmup", daemon=True).start()

    def purge_cache(self):
        """Retention for call text in cache/live-*: at start, then at most every ten minutes."""
        self._purged = time.time()
        purge_expired()

    def reader(self, name):
        if time.time() - self._purged > 600:  # one cheap directory walk every ten minutes, not per call
            self.purge_cache()
        state = self.reader_state.get(name, {})
        if name not in self.readers:
            raise HTTPException(503, f"reader {name} is {state.get('status', 'unknown')}: {state.get('detail', '')}")
        return self.readers[name]

    # ------------------------------------------------------------ decisions (need clinical config)

    def study(self):
        """(Study, None) when rules and parameters are usable, else (None, reason). Rebuilt when a
        config file changes, so approving configs takes effect without a restart."""
        key = tuple((CONFIG_DIR / f).stat().st_mtime_ns for f in CONFIG_FILES)
        with self._study_lock:
            if key != self._study_key:
                from .experiment import Study
                try:
                    self._study = (Study(final=False), None)
                except ConfigError as e:
                    self._study = (None, str(e))
                self._study_key = key
            return self._study

    def save_rules(self, text, file="rules"):
        """Write rules.yaml or findings.yaml from the page, only if the pair still passes the checks
        a run applies (format, source/status on every item, rule conditions against the registry)."""
        target = RULES_FILE if file == "rules" else FINDINGS_FILE
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_bytes(text.encode("utf-8"))
        try:
            registry = load_registry(tmp) if file == "findings" else self.registry
            if file == "findings" and set(registry) != set(self.registry):
                raise ConfigError("finding ids cannot be added or removed here (readers and the lexicon use them)")
            load_rules(registry, RULES_FILE if file == "findings" else tmp)
            load_params(RULES_FILE if file == "findings" else tmp)
        except (ConfigError, yaml.YAMLError, AttributeError, KeyError, TypeError) as e:
            tmp.unlink()
            raise HTTPException(422, f"not saved: {e}") from None
        os.replace(tmp, target)
        if file == "findings":
            self.registry = load_registry(FINDINGS_FILE)
        study, reason = self.study()
        return {"saved": True, "decisions": {"available": study is not None, "reason": reason}}

    def decisions(self, turns, reader, window):
        study, reason = self.study()
        if study is None:
            return {"available": False, "reason": reason}
        if not study.rules["isolate_rules"] and not study.rules["urgency_rules"]:
            return {"available": False, "reason": "no decision rules in configs/rules.yaml yet"}
        from .harness import Pipeline, replay
        from .voi import Selector
        bare = lambda s: normalize_transcript(s).strip(" ?।.")  # speech recognition may end a question with "।"
        question_of = {bare(f["question_bn"]): f["id"] for f in self.status()["findings"] if f["question_bn"]}

        class Live(Pipeline):
            def add_turn(self, speaker, text, t=None):  # a suggested question that was put to the caregiver is not suggested again
                super().add_turn(speaker, text, t)
                if speaker == "HW" and bare(text) in question_of:
                    self.mark_asked(question_of[bare(text)])

        system = Live("live", lambda d, c: reader, study.engine, study.registry, study.params, window,
                          Selector(study.engine, study.registry, study.params, "voi", "voi", study.seed, groups=True))
        dialogue = {"id": "live", "card_id": None, "variant": "live", "source": "live",
                    "deidentified": True, "deidentified_by": "operator attestation: no patient data",
                    "turns": turns}
        replayed = replay(dialogue, system)["records"]
        # decisions() re-reads the whole call per caregiver turn: those remote calls are paid too
        self._charge(reader, [c for r in replayed for c in r.get("calls", [])])
        records = [r for r in replayed if "decision" in r]
        if not records:
            return {"available": False, "reason": "no caregiver turn scored yet"}
        last = records[-1]
        groups = system.selector.groups
        voi = sorted(({"finding": f, "voi": round(float(v), 4), "p_change": round(float(c), 4),
                       "members": groups.get(f)} for f, (v, c) in last["voi"].items()), key=lambda x: -x["voi"])
        threshold = study.params.get("voi_stop_threshold")
        if last["next_question"] in groups and last["decision"]["urgency"] != "GO_NOW":
            why = "danger signs are asked first, one at a time, until the call is urgent"
        elif last["next_question"] is not None:
            why = ("highest value of information" if any(x["p_change"] >= threshold for x in voi)
                   else "a danger sign is still open (the stopping rule never skips one)")
        elif not voi:
            why = "no open finding is used by any rule"
        else:
            why = (f"no single question can change ISOLATE or URGENCY with probability >= {threshold} "
                   f"(best {max(x['p_change'] for x in voi):.3f})")
        el_iso, el_urg = study.engine.option_losses(last["decision"]["p_isolate"], last["decision"]["p_urgency"])
        return {"available": True, **last["decision"], "escalate": last["escalate"],
                "expected_loss": {"isolate": el_iso, "urgency": el_urg},
                "next_question": last["next_question"], "next_question_reason": why, "voi": voi[:8],
                # still unanswered, in the order of the rules file: the page asks the first one
                "next_question_members": [f for f in groups.get(last["next_question"], [])
                                          if last["findings"].get(f) == "not_discussed" and f not in system.asked],
                "findings": last["findings"],
                "fired": fired_rules(study.rules, last["findings"], last["quantities"]),
                "timeline": [{"turn": r["turn"], "urgency": r["decision"]["urgency"],
                              "isolate": r["decision"]["isolate"], "p_isolate": r["decision"]["p_isolate"],
                              "p_urgency": r["decision"]["p_urgency"], "next_question": r["next_question"]}
                             for r in records]}

    # ------------------------------------------------------------ spending cap

    def _spend_today(self):
        """Today's (UTC) remote spend from SPEND_FILE; a new day starts at zero. Caller holds _spend_lock."""
        today = time.strftime("%Y-%m-%d", time.gmtime())
        try:
            data = json.loads(SPEND_FILE.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return 0.0
        return float(data["usd"]) if data["date"] == today else 0.0

    def _check_cap(self):
        with self._spend_lock:
            spent = self._spend_today()
        if spent >= self.cap_usd:
            raise HTTPException(402, f"daily spending cap reached: ${spent:.2f} of ${self.cap_usd:.2f} spent today "
                                     "(UTC). Raise TRIAGE_DAILY_CAP_USD in .env and restart, or wait until tomorrow.")

    def _charge(self, reader, calls):
        """Add the cost of new (uncached) remote calls to today's spend; cached replays cost nothing."""
        if not reader.remote:
            return
        usd = sum(c.get("cost_usd") or 0 for c in calls if not c.get("cache_hit"))
        with self._spend_lock:
            total = self._spend_today() + usd
            SPEND_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = SPEND_FILE.with_name(SPEND_FILE.name + ".tmp")
            tmp.write_text(json.dumps({"date": time.strftime("%Y-%m-%d", time.gmtime()), "usd": total}),
                           encoding="utf-8")
            os.replace(tmp, SPEND_FILE)

    # ------------------------------------------------------------ scoring

    def score(self, req: ScoreRequest):
        t0 = time.perf_counter()
        reader = self.reader(req.reader)
        if reader.remote:
            self._check_cap()
        turns = [{"i": i, "speaker": t.speaker, "text": t.text, "t": t.t} for i, t in enumerate(req.turns)]
        window = turns[-req.window:] if req.window else turns
        try:
            readings, records = reader.read(window, list(self.registry))
        except RuntimeError as e:  # upstream failure (HTTP error, pinning mismatch): report, do not crash
            log.warning("reader %s failed: %s", req.reader, e)
            if "HTTP 401" in str(e) or "HTTP 403" in str(e):  # a bad key will not fix itself: say so on the card
                for name in ("jev", "jev-smart"):
                    if name in self.reader_state:
                        self.reader_state[name] = {"status": "error", "detail":
                                                   "the API key was rejected (HTTP 401/403): set a valid "
                                                   "OPENROUTER_API_KEY or TYPESAFE_API_KEY in .env and restart"}
            raise HTTPException(502, f"{req.reader} call failed: {e}") from None
        self._charge(reader, records)
        reader_ms = (time.perf_counter() - t0) * 1000
        quantities = {}
        for fid, r in readings.items():
            # A bert checkpoint without the number head: the number is left out ("not read"), never null ("not stated").
            if "span" in r and (req.reader != "bert" or self.reader_state["bert"].get("numbers")):
                unit = self.registry[fid]["unit"]
                quantities[fid] = {"span": r["span"], "value": parse(r["span"], unit) if r["span"] else None,
                                   "unit": unit}
        choice = {f: {s: round(r[s], 4) for s in STATES} for f, r in readings.items() if "present" in r}
        t1 = time.perf_counter()
        decision = self.decisions(turns, reader, req.window)
        decision_ms = (time.perf_counter() - t1) * 1000
        return {"seq": req.seq, "reader": req.reader, "window": [window[0]["i"], window[-1]["i"]],
                "readings": choice, "quantities": quantities, "decision": decision,
                "calls": [{k: r.get(k) for k in ("model_version", "input_tokens", "latency_ms", "load_ms",
                                                 "cost_usd", "cache_hit", "context_truncated", "model_calls")}
                          for r in records],
                "evidence": {f: [{k: e[k] for k in ("polarity", "kind", "cue", "said", "turn")} for e in items]
                             for r in records for f, items in (r.get("evidence") or {}).items()},
                "asr_repairs": [x for r in records for x in (r.get("asr_repairs") or [])],
                "server_ms": round((time.perf_counter() - t0) * 1000, 1),
                "timing_ms": {"reader": round(reader_ms, 1), "decisions": round(decision_ms, 1)}}

    def stt_status(self):
        from .speech import ENGINES
        from .localasr import missing
        keys = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}

        def state(provider):
            if provider == "local":
                why = missing()
                return f"unavailable: {why}" if why else "ready"
            return "ready" if os.environ.get(keys[provider]) else f"unavailable: set {keys[provider]} in .env"
        return {e: state(s["provider"]) for e, s in ENGINES.items()}

    def upload(self, body):
        """Store one recording as 16 kHz mono WAV and cut it at pauses. Nothing is kept if that fails."""
        from . import localasr
        uid = uuid.uuid4().hex
        folder = UPLOADS / uid
        folder.mkdir(parents=True)
        try:
            (folder / "original").write_bytes(body)
            seconds = localasr.decode(folder / "original", folder / "audio.wav")
            (folder / "original").unlink()
            segments = localasr.cuts(folder / "audio.wav")
        except (RuntimeError, ValueError) as e:
            shutil.rmtree(folder, ignore_errors=True)
            raise HTTPException(503 if isinstance(e, RuntimeError) else 422, str(e)) from None
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return {"id": uid, "seconds": round(seconds, 2), "segments": segments}

    def upload_audio(self, uid):
        path = UPLOADS / uid / "audio.wav"
        if not path.is_file():
            raise HTTPException(404, "this recording is no longer on the computer: upload it again")
        return path

    def delete_uploads(self, uid=None):
        folders = [UPLOADS / uid] if uid else list(UPLOADS.glob("*")) if UPLOADS.is_dir() else []
        folders = [f for f in folders if f.is_dir()]
        for f in folders:
            shutil.rmtree(f, ignore_errors=True)
        left = sum(f.exists() for f in folders)
        if left:  # Windows refuses to delete a file that is still being played
            raise HTTPException(409, f"{left} recording(s) could not be deleted: stop playback and try again")
        return {"deleted": len(folders)}

    def stt(self, audio, engines, bias):
        """Transcribe one utterance with each engine (in parallel); a failing engine is reported, not hidden."""
        from concurrent.futures import ThreadPoolExecutor
        from .speech import transcribe

        def one(engine):
            try:
                return transcribe(audio, engine=engine, bias=bias, cache_prefix=LIVE_PREFIX)
            except (RuntimeError, ValueError) as e:
                log.warning("stt %s failed: %s", engine, e)
                return {"engine": engine, "error": str(e)}
        t0 = time.perf_counter()
        with ThreadPoolExecutor(len(engines)) as ex:
            results = list(ex.map(one, engines))
        return {"results": results, "server_ms": round((time.perf_counter() - t0) * 1000, 1)}

    def status(self):
        study, reason = self.study()
        try:
            lang = bangla_resources()
            labels = {k: v["label_bn"] for k, v in lang.cues.items()}
            questions = {k: v["question_bn"] for k, v in {**lang.cues, **lang.quantity_context}.items() if v.get("question_bn")}
        except (ConfigError, KeyError):
            labels, questions = {}, {}
        findings = [{"id": fid, "en": f["en"], "bn": None if _unfilled(f["bn"]) else f["bn"],
                     "label_bn": labels.get(fid), "question_bn": questions.get(fid),  # engineer draft wording
                     "answer_type": f["answer_type"], "unit": f.get("unit")} for fid, f in self.registry.items()]
        from .experiment import pending_items
        with self._spend_lock:
            spent = self._spend_today()
        return {"readers": self.reader_state, "findings": findings, "stt": self.stt_status(),
                "decisions": {"available": study is not None, "reason": reason},
                "pending_config_items": pending_items(),
                "spend": {"today_usd": round(spent, 4), "cap_usd": self.cap_usd},
                "limits": {"max_turns": MAX_TURNS, "max_text": MAX_TEXT, "per_minute": self.limiter.capacity}}


def create_app(service, port):
    app = FastAPI(title="Fever-rash triage: live test", docs_url=None, redoc_url=None, openapi_url=None)
    origins = {f"http://{h}:{port}" for h in LOOPBACK}

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "POST"):
            return JSONResponse({"error": "method not allowed"}, status_code=405)
        if request.method == "POST":
            origin = request.headers.get("origin")
            site = request.headers.get("sec-fetch-site")
            if (origin is not None and origin not in origins) or site not in (None, "same-origin", "none"):
                return JSONResponse({"error": "cross-origin request refused"}, status_code=403)
            kind, limit = {"/api/stt": ("audio/wav", MAX_AUDIO), "/api/upload": ("application/octet-stream", MAX_UPLOAD),
                           }.get(request.url.path, ("application/json", MAX_BODY))
            if not request.headers.get("content-type", "").startswith(kind):
                return JSONResponse({"error": f"{'JSON' if kind == 'application/json' else kind} body required"},
                                    status_code=415)
            length = request.headers.get("content-length")
            if length is None or not length.isdigit():
                return JSONResponse({"error": "Content-Length required"}, status_code=411)
            if int(length) > limit:
                return JSONResponse({"error": "request too large"}, status_code=413)
        response = await call_next(request)
        response.headers.update({
            "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
                                       "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; "
                                       "frame-ancestors 'none'; form-action 'none'",
            "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
            "Permissions-Policy": "microphone=(self), camera=(), geolocation=()",
            "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Resource-Policy": "same-origin",
        })
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(LOOPBACK))  # outermost: DNS rebinding

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        msgs = [f"{'.'.join(str(p) for p in e['loc'][1:])}: {e['msg']}" for e in exc.errors()][:10]
        return JSONResponse({"error": "invalid request", "details": msgs}, status_code=422)

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code, headers=exc.headers)

    @app.exception_handler(Exception)
    async def crash(request, exc):
        log.exception("unhandled error on %s", request.url.path)
        return JSONResponse({"error": "internal error (see the server log)"}, status_code=500)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "hw.html")

    @app.get("/lab")
    def lab():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health():  # liveness/readiness probe: no model call, no config parsing beyond what is cached
        ready = [n for n, st in service.reader_state.items() if st.get("status") == "ready"]
        return {"ok": bool(ready), "readers_ready": ready, "uptime_s": round(time.time() - service.started, 1)}

    @app.get("/api/status")
    def status():
        return service.status()

    @app.get("/api/scripts")
    def scripts():
        return {"scripts": service.scripts}

    @app.post("/api/score")
    def score(req: ScoreRequest):  # sync: runs in the threadpool, model calls block
        wait = service.limiter.take()
        if wait:
            raise HTTPException(429, "rate limit reached, slow down", headers={"Retry-After": str(int(wait) + 1)})
        return service.score(req)

    @app.get("/api/rules")
    def rules(file: Literal["rules", "findings"] = "rules"):
        return {"text": (RULES_FILE if file == "rules" else FINDINGS_FILE).read_text(encoding="utf-8")}

    @app.post("/api/rules")
    def save_rules(req: RulesUpdate):
        return service.save_rules(req.text, req.file)

    @app.post("/api/stt")
    async def stt(request: Request, engine: str, compare: str | None = None, bias: bool = True):
        from starlette.concurrency import run_in_threadpool
        from .speech import ENGINES
        if request.headers.get("x-no-patient-data") != "true":  # same attestation as scoring (rule 8)
            raise HTTPException(400, "confirm the session contains no patient data first")
        engines = list(dict.fromkeys(e for e in (engine, compare) if e))
        if any(e not in ENGINES for e in engines):
            raise HTTPException(422, f"unknown engine; one of {sorted(ENGINES)}")
        audio = await request.body()
        if audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
            raise HTTPException(422, "not a WAV file")
        wait = service.limiter.take()
        if wait:
            raise HTTPException(429, "rate limit reached, slow down", headers={"Retry-After": str(int(wait) + 1)})
        return await run_in_threadpool(service.stt, audio, engines, bias)

    @app.post("/api/upload")
    async def upload(request: Request):
        from starlette.concurrency import run_in_threadpool
        if request.headers.get("x-no-patient-data") != "true":
            raise HTTPException(400, "confirm the recording contains no patient data first")
        return await run_in_threadpool(service.upload, await request.body())

    @app.get("/api/uploads/{uid}/audio")
    def upload_audio(uid: str = PathParam(pattern=UPLOAD_ID)):
        return FileResponse(service.upload_audio(uid), media_type="audio/wav")

    @app.post("/api/uploads/{uid}/stt")
    def upload_stt(req: PieceRequest, uid: str = PathParam(pattern=UPLOAD_ID)):
        from .localasr import piece
        from .speech import ENGINES
        if req.engine not in ENGINES:
            raise HTTPException(422, f"unknown engine; one of {sorted(ENGINES)}")
        if not 0 < req.end - req.start <= 60:
            raise HTTPException(422, "a piece must be 0 to 60 seconds long")
        wait = 0 if ENGINES[req.engine]["provider"] == "local" else service.limiter.take()
        if wait:
            raise HTTPException(429, "rate limit reached, slow down", headers={"Retry-After": str(int(wait) + 1)})
        return service.stt(piece(service.upload_audio(uid), req.start, req.end), [req.engine], req.bias)

    @app.post("/api/uploads/delete")
    def delete_uploads(req: DeleteUploads):
        return service.delete_uploads(req.id)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def serve(port=8765, use_laya=True, rate_per_minute=60, open_browser=False, laya_checkpoint=None, host="127.0.0.1",
          bert_checkpoint=None):
    import uvicorn
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = create_app(LiveService(use_laya, rate_per_minute, laya_checkpoint, bert_checkpoint), port)
    # 127.0.0.1, not localhost: on Windows "localhost" tries IPv6 (::1) first and the server listens
    # on IPv4 only, which cost 0.2-2 s per new connection (measured 2026-10-04). Both are secure
    # contexts for the microphone.
    url = f"http://127.0.0.1:{port}/"
    print(f"Live test: {url}  (Chrome or Edge; Ctrl+C to stop)")
    if open_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    # Loopback only by default. host=0.0.0.0 is for the container image, whose port must still be
    # published to the host's loopback (docker run -p 127.0.0.1:8765:8765): the Host allow-list
    # keeps refusing any other name.
    uvicorn.run(app, host=host, port=port, log_level="info", server_header=False, proxy_headers=False)
