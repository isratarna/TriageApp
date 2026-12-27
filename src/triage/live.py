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
- On a public host (Render sets RENDER_EXTERNAL_HOSTNAME) every page and API call needs the password in
  TRIAGE_PASSWORD (HTTP Basic, any user name); the server refuses to start there without one.
- No consent step (removed 22 Dec 2026 for the demo). Spoken text is sent to the reader and cached on disk (cache/live-*/, kept
  TRIAGE_CACHE_HOURS hours, default 12); logs/ hold no transcript text.
"""
import base64
import importlib.util
import json
import re
import logging
import os
import secrets
import shutil
import threading
import time
import uuid
import webbrowser
from pathlib import Path
from typing import Literal

import yaml
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .adapters import Jev, Laya, ModelExtractor
from .bangla import CLAUSE_PUNCT, match_cue, nfc, normalize_transcript, repair_turns
from .bangla import resources as bangla_resources
from .cache import LIVE_PREFIX, ROOT, purge_expired
from .smart import SmartExtractor
from .config import CONFIG_DIR, ConfigError, _unfilled, load_config, load_params, load_registry, load_rules, load_yaml
from .numbers import located, parse
from .safety import STATES

log = logging.getLogger("triage.live")
STATIC = Path(__file__).parent / "live_static"  # hw/: the health-worker page at / (built from web/); index.html: the researcher workbench, at /lab
LOOPBACK = ("127.0.0.1", "localhost")
MAX_BODY = 256 * 1024
MAX_AUDIO = 10 * 1024 * 1024  # one utterance of 16 kHz WAV is ~32 kB/s
MAX_UPLOAD = 100 * 1024 * 1024  # one recording, any supported format
# engine=auto (22 Dec 2026): Gemini first. On real calls Groq was 2-4x faster but lost symptom words (জ্বর -> "জোজ")
AUTO_STT = ("gemini-transcribe", "groq-whisper-v3")
AUTO_WAIT_S = 8.0   # main engine slower than this: the backup gets the same audio
AUTO_REST_S = 60.0  # after the main engine fails or is late, it is skipped this long
# real calls with names and places cut out (scripts/cut_identity.py); never point this at the raw dataset
DEMO_CALLS = ROOT / "data" / "real" / "calls"
DEMO_GROUPS = ("Dengue", "Measles", "Seasonal_Fever", "Other_Fever")  # the dataset repo's own grouping
CALL_ID = r"^[A-Za-z0-9_-]{6,20}_[0-9]{2}$"
# Two-person call rooms (B12): in memory only, so a restart ends every call; nothing is written to disk
ROOM_CODE, ROOM_TOKEN = r"^[0-9]{4}$", r"^[0-9a-f]{32}$"
ROOM_MAX, ROOM_IDLE_S, ROOM_EVENTS = 20, 3 * 3600, 3000
UPLOADS = ROOT / "runs" / "live-uploads"  # git-ignored; one folder per recording, deleted from the page
MAX_TURNS, MAX_TEXT = 200, 4000  # the longest line in the real calls has 3,385 characters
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
    no_patient_data: bool | None = None  # ignored: consent step removed 22 Dec 2026; still accepted from older pages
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
    no_patient_data: bool | None = None  # ignored, as in ScoreRequest


class RoomCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["HW", "CG"]


class RoomSend(BaseModel):
    """One message into a two-person call room: WebRTC set-up (signal), a transcribed turn, or leaving."""
    model_config = ConfigDict(extra="forbid")
    token: str = Field(pattern=ROOM_TOKEN)
    kind: Literal["signal", "turn", "leave"]
    data: dict | None = None  # signal: {type: offer | answer | ice, ...}
    text: str | None = Field(default=None, max_length=MAX_TEXT)  # turn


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


# Medicine-only gate. "নাপার সিরাপটা খাওয়ানো যাচ্ছে না, বমি করে দিচ্ছে" (a real call) was read as
# "vomits everything" and "unable to drink": two danger signs, so GO_NOW. When the caregiver talks
# about medicine and never about food or drink, these readings are moved to "not discussed": the
# danger sign stays open and the health worker is told to ask about it. Never moved to "absent".
# shortcut: plain word lists, engineer draft pending clinician review; move them to configs/bangla.yaml when reviewed.
MEDICINE_WORDS = ("সিরাপ", "ওষুধ", "ঔষধ", "নাপা", "প্যারাসিটামল", "ট্যাবলেট", "সাপোজিটরি", "সাপোর্জিটরি",
                  "medicine", "syrup")
FOOD_WORDS = ("খাবার", "ভাত", "পানি", "দুধ", "স্যালাইন", "যা খায়", "যা খাচ্ছে", "কিছুই", "কিছু খা",
              "food", "water", "milk")
NEVER_MENTIONED = 0.95  # engineer's value, not clinical: P(not discussed) in the whole call that drops a recorded sign
MEDICINE_ONLY = ("vomits_everything", "persistent_vomiting", "unable_to_drink_or_breastfeed")


def medicine_only(turns):
    """True if the caregiver mentions medicine and never food or drink."""
    cg = " " + re.sub(r"[^\w\u0980-\u09FF]+", " ", " ".join(t["text"] for t in turns if t["speaker"] == "CG").lower())
    said = lambda w: f" {w}" in cg  # noqa: E731 -- at a word start: পানি is in কোম্পানির (company's), not water
    return any(map(said, MEDICINE_WORDS)) and not any(map(said, FOOD_WORDS))


class MedicineGate:
    """A reader whose vomiting / not-drinking readings are held open when only medicine was talked about."""

    def __init__(self, reader):
        self.reader, self.moved = reader, {}  # moved: {finding: P(present) as read}

    def __getattr__(self, name):
        return getattr(self.reader, name)

    def read(self, turns, fids):
        readings, records = self.reader.read(turns, fids)
        self.moved = {f: readings[f]["present"] for f in MEDICINE_ONLY
                      if readings.get(f, {}).get("present")} if medicine_only(turns) else {}
        if self.moved:
            readings = {**readings, **{f: {"present": 0.0, "absent": readings[f]["absent"],
                                           "not_discussed": readings[f]["not_discussed"] + readings[f]["present"]}
                                       for f in self.moved}}
        return readings, records


# Which question a number answers. "20 দিন", said when asked how long the fever has lasted, was also read as the
# child's age: 0.7 months, and a feverish child under 3 months is GO_NOW. So the reader is only offered a number for
# the question it belongs to: by the words around it, else by what the health worker had just asked.
# shortcut: plain word lists, engineer draft pending clinician review; move them to configs/bangla.yaml when reviewed.
TIME_WORDS = ("দিন", "মাস", "বছর")  # units, not subjects: "মাস" near a number does not make it an age
CHILD = nfc(r"(?:বাচ্চা|বাবু|বেবি|শিশু|নবজাতক|ছেলে|মেয়ে|baby)")
CHILD_SAID = re.compile(rf"(?:^|\s){CHILD}(?:টা|টি)?(?=\s|$)")  # "বাচ্চা ২০ দিনের", not "বাচ্চার ২০ দিনের জ্বর"
CHILD_NEXT = re.compile(rf"\s*((?:\S+\s+){{0,2}}?){CHILD}")      # "২০ দিনের (ছোট) বাচ্চার জ্বর"
BORN = re.compile(nfc(rf"জন্ম|{CHILD}(?:টা|টি)?\s+(?:হইছে|হয়েছে|হলো)(?=\s|$)"))  # "আমার বেবি হইছে আজকে চার দিন"
AGE_NEAR = re.compile(nfc(r"(?:বয়স|বয়েস|এজ)\S*\s+(?:\S+\s+){0,2}$"))  # right before the number: "বয়স হচ্ছে নয় দিন"
LASTED = re.compile(r"\s*(?:ধরে|ধইরা|যাবত|যাবৎ|থেকে|আগে|পর|পরে)(?=\s|$)")  # "২ মাস ধরে": a duration, not an age
ASKS_HOW_LONG = re.compile(nfc(r"(?:কত|কয়)\s*দিন|(?:মাস|বছর)\s*(?:ধরে|যাবত|যাবৎ|থেকে)"))
FEVER_DAYS_MAX = 60  # a number without a unit above this is a temperature (102), not days of fever


def number_subjects(turns):
    """[(phrase, value, base unit, quantities it is about, may be an age, days are talked about)] for each number.
    No quantity: neither the words around the number nor the question before it say what it is."""
    r = bangla_resources()
    cues = {f: [c for c in ctx["words"] if not c.text.startswith(TIME_WORDS)] for f, ctx in r.quantity_context.items()}

    def named(text):
        words = r.words(text)
        return {f for f, cs in cues.items() if any(match_cue(c, words, r) for c in cs)} | (
            {"age"} if AGE_NEAR.search(text + " ") or BORN.search(text) else set())
    out, asked, asked_days, last, first = [], set(), False, None, False
    for t in turns:
        text, hw = nfc(t["text"]).lower(), t["speaker"] == "HW"
        if hw:
            if last != "HW":  # several health-worker turns in a row are one question
                asked, asked_days = set(), False
            about = named(text) or ({"age"} if CHILD_SAID.search(text) and re.search(r"(?:দিন|মাস)ের", text) else
                                    {"fever_days"} if ASKS_HOW_LONG.search(text) else set())
            asked, asked_days, first = asked | about, asked_days or "দিন" in text, True
        last = t["speaker"]
        stops = [0, *(x for m in CLAUSE_PUNCT.finditer(text) for x in m.span()), len(text)]
        for span, value, base, a, b in located(text):  # its clause; "পাঁচ বছর, চার মাস" is one age across a comma
            start, end = max(x for x in stops[::2] if x <= a), min(x for x in stops[1::2] if x >= b)
            part, before, after = text[start:end], text[start:a], text[b:end]
            if base is None and re.match(r"\s*দিন", after):  # "১৫-২০ দিন": the parser takes the 15 without its unit
                base = "days"
            about, child, near = named(part), CHILD_NEXT.match(after), AGE_NEAR.search(before)
            near = near and not located(near[0])  # "বয়স ১১ বছর দুইদিন ধরে": the age is the 11 years
            lasted = bool(LASTED.match(after)) and not BORN.search(part)
            from_question = sure = False
            if near and lasted:
                about = about | {"age", "fever_days"}
            elif near or (span.endswith("ের") and ((child and not named(child[1]))
                                                 or (not about and CHILD_SAID.search(before)))):
                about, sure = {"age"}, True
            elif lasted:
                about = about - {"age"}
            elif base == "days" and about == {"age"} and not BORN.search(part):
                about = {"age", "fever_days"}  # "বয়স ছয় বছর আজকে পাঁচ দিন অসুস্থ": the age is some other number
            if not hw and (not about or (first and not sure and not named(before))):  # the answer opens with it: "২৮ বছর, ..."
                from_question = not about and bool(asked)
                about = about | (asked - {"age"} if lasted else asked)
            if not hw:
                first = False
            may_be_age = "age" in about or (base == "months" and not lasted and not from_question)
            if hw and not about:  # an unexplained number of the health worker's is a repeated age or advice
                about = {"age"}
            if may_be_age or about != {"age"}:
                out.append((span, value, base, about, may_be_age, "দিন" in part or (asked_days and not hw)))
    return out


class LiveExtractor(ModelExtractor):
    """The reader of the health-worker page: a number is offered only for the question it can answer."""

    def offered(self, turns, fid, text):
        def fits(span, value, base, about, may_be_age, days):
            if fid == "age":  # days or weeks are a newborn's age only when the call says so
                return may_be_age
            if fid not in about and (about or base in (None, "count")):  # it is about something else, or 120 of nothing
                return False
            if fid == "fever_days" and base is None:
                return days and value <= FEVER_DAYS_MAX
            return parse(span, self.registry[fid]["unit"]) is not None
        return list(dict.fromkeys(n[0] for n in number_subjects(turns) if fits(*n)))


def urgency_doubts(rules, record):
    """The unrecorded findings the reader doubted most (at most three): what raised the urgency when no rule fired."""
    used = {f for r in rules["urgency_rules"] for f in r["when"]}
    p = {f: r["present"] for f, r in record["readings"].items()
         if f in used and "present" in r and record["findings"][f] != "present"}
    top = sorted(p, key=p.get, reverse=True)[:3]
    return top[:1] + [f for f in top[1:] if p[f] >= 0.05]


def symptom_heard(record):
    """Was any symptom talked about by this turn: recorded, or more likely mentioned than not in the latest reading?
    Before that ("হ্যালো", "হ্যাঁ") a reader's small doubts about every danger sign can add up to GO_NOW."""
    return (any(s != "not_discussed" for s in record["findings"].values())
            or any(r.get("not_discussed", 1) < 0.5 for r in record["readings"].values()))


class LiveService:
    def __init__(self, use_laya=True, rate_per_minute=60, laya_checkpoint=None, bert_checkpoint=None):
        self.laya_checkpoint = laya_checkpoint or os.environ.get("TRIAGE_LAYA_CHECKPOINT") or None
        self.bert_checkpoint = bert_checkpoint or os.environ.get("TRIAGE_BERT_CHECKPOINT") or None
        self.started = time.time()
        self._purged = 0.0
        self.purge_cache()
        self.registry = load_registry()
        self.prompts = load_yaml((CONFIG_DIR / "prompts.yaml").read_text(encoding="utf-8"))
        self.scripts = load_scripts(self.registry)
        self.limiter = RateLimiter(rate_per_minute)
        self.auto_rest_until = 0.0  # engine=auto: the main speech engine is skipped until then
        self._demo, self._demo_key = {}, None  # real-call library (B11), reread when demo_labels.jsonl changes
        self._rooms, self._rooms_lock = {}, threading.Lock()  # two-person call rooms (B12)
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
        self.readers["jev"] = LiveExtractor(backend, self.registry, self.prompts["extraction"])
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
        from .state import CallState
        from .voi import Selector
        bare = lambda s: normalize_transcript(s).strip(" ?।.")  # speech recognition may end a question with "।"
        question_of = {bare(q): f for f, q in self.questions().items()}

        class WholeCallState(CallState):
            """state.py keeps a recorded sign because its words may have left the window. Here every reading covers the
            whole call, so a sign read as never mentioned was a misreading ("হ্যাঁ আমরা" as convulsions): drop it.
            A number the latest reading no longer finds goes too: the page shows "not stated", so no rule may use it."""
            def update(self, readings):
                for f, r in readings.items():
                    if (r.get("not_discussed", 0) >= NEVER_MENTIONED and f not in reader.moved
                            and self.findings[f]["state"] == "present"):
                        self.findings[f] = {"state": "not_discussed", "p": dict(r)}
                    if f in self.quantities and r["span"] is None:
                        self.quantities[f] = None
                return super().update(readings)

        class Live(Pipeline):
            def new_call(self, dialogue=None, card=None):
                super().new_call(dialogue, card)
                if window is None:
                    self.state = WholeCallState(self.registry, self.params)

            def add_turn(self, speaker, text, t=None):  # a suggested question that was put to the caregiver is not suggested again
                super().add_turn(speaker, text, t)
                if speaker == "HW" and bare(text) in question_of:
                    self.mark_asked(question_of[bare(text)])

            def after_caregiver_turn(self):  # what unsure_about needs to know as of this turn
                return {**super().after_caregiver_turn(), "asked": set(self.asked), "moved": dict(reader.moved)}

        def unsure_about(r):
            """The sign to ask about when only doubt says GO_NOW: no urgency rule met, no danger sign recorded. None once that
            sign was asked about and is still in doubt: then GO_NOW stands."""
            if (r["decision"]["urgency"] != "GO_NOW" or any(o.startswith("go_now:") for o in r["decision"]["overrides"])
                    or any(x["then"] for x in fired_rules(study.rules, r["findings"], r["quantities"]))):
                return None
            # a sign said about medicine only (MedicineGate) comes before any doubt: the caregiver did speak of it
            spoken = [f for f, p in r["moved"].items() if p >= study.params.get("danger_commit_threshold")]
            top = next((f for f in [*spoken, *urgency_doubts(study.rules, r)] if r["findings"][f] == "not_discussed"), None)
            return top if top not in r["asked"] else None

        system = Live("live", lambda d, c: reader, study.engine, study.registry, study.params, window,
                          Selector(study.engine, study.registry, study.params, "voi", "voi", study.seed, groups=True))
        dialogue = {"id": "live", "card_id": None, "variant": "live", "source": "live",
                    "deidentified": True, "deidentified_by": "live demo (no consent step since 22 Dec 2026)",
                    "turns": turns}
        replayed = replay(dialogue, system)["records"]
        # decisions() re-reads the whole call per caregiver turn: those remote calls are paid too
        self._charge(reader, [c for r in replayed for c in r.get("calls", [])])
        records = [r for r in replayed if "decision" in r]
        if not records:
            return {"available": False, "heard": False, "reason": "no caregiver turn scored yet"}
        last = records[-1]
        groups = system.selector.groups
        voi = sorted(({"finding": f, "voi": round(float(v), 4), "p_change": round(float(c), 4),
                       "members": groups.get(f)} for f, (v, c) in last["voi"].items()), key=lambda x: -x["voi"])
        threshold = study.params.get("voi_stop_threshold")
        next_question = last["next_question"]
        members = [f for f in groups.get(next_question, [])
                   if last["findings"].get(f) == "not_discussed" and f not in system.asked]
        doubted = unsure_about(last)
        if doubted:
            next_question, members = doubted, []
            why = "the reader suspects this sign but is not sure"
        elif last["next_question"] in groups and last["decision"]["urgency"] != "GO_NOW":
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
        overrides = [*last["decision"]["overrides"], *(f"medicine_only:{f}" for f in reader.moved)]
        return {"available": True, "heard": symptom_heard(last), **last["decision"], "overrides": overrides, "escalate": last["escalate"],
                "expected_loss": {"isolate": el_iso, "urgency": el_urg},
                "next_question": next_question, "next_question_reason": why, "voi": voi[:8],
                # still unanswered, in the order of the rules file: the page asks the first one
                "next_question_members": members,
                "findings": last["findings"],
                "unsure_about": doubted,  # the page shows "Not sure yet" and this sign instead of GO_NOW
                "doubts": urgency_doubts(study.rules, last),
                "fired": fired_rules(study.rules, last["findings"], last["quantities"]),
                "timeline": [{"turn": r["turn"], "urgency": r["decision"]["urgency"],
                              "isolate": r["decision"]["isolate"], "p_isolate": r["decision"]["p_isolate"],
                              "p_urgency": r["decision"]["p_urgency"], "next_question": r["next_question"],
                              "heard": symptom_heard(r), "unsure_about": unsure_about(r)}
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
        reader = MedicineGate(self.reader(req.reader))
        if reader.remote:
            self._check_cap()
        # The page's own question in the caregiver's name was the health worker's voice in the other laptop's
        # microphone (or the wrong button): "বাচ্চার কি খিঁচুনি হয়েছে?" was read as convulsions, so GO_NOW.
        key = lambda s: " ".join(bangla_resources().words(CLAUSE_PUNCT.sub(" ", s)))  # noqa: E731
        ours = {key(q) for q in self.questions().values()}
        turns = [{"i": i, "speaker": "HW" if key(t.text) in ours else t.speaker, "text": t.text, "t": t.t}
                 for i, t in enumerate(req.turns)]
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

    def demo_calls(self):
        """{id: row} of demo_labels.jsonl (written by scripts/cut_identity.py) whose audio is on disk, best first
        within each region and disease group."""
        d = DEMO_CALLS
        f = d / "demo_labels.jsonl"
        if not f.is_file():
            return {}
        st = f.stat()
        if self._demo_key != (st.st_mtime_ns, st.st_size):
            rows = {}
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    rows[r["id"]] = r  # a rerun may append a newer row for the same call
            order = lambda r: (r["region"] != "BD", DEMO_GROUPS.index(r["category"]) if r["category"] in DEMO_GROUPS else 9,
                               -r["score"], -r.get("turns", 0), -r["duration_sec"])  # noqa: E731
            self._demo = {r["id"]: r for r in sorted(rows.values(), key=order)}
            self._demo_key = (st.st_mtime_ns, st.st_size)
        return {k: r for k, r in self._demo.items() if (d / r["audio_file"]).is_file()}  # audio may still be downloading

    def demo_audio(self, cid):
        r = self.demo_calls().get(cid)
        if not r:
            raise HTTPException(404, "no such demo call (or its audio is not downloaded)")
        d = DEMO_CALLS.resolve()
        path = (d / r["audio_file"]).resolve()
        if d not in path.parents:
            raise HTTPException(404, "no such demo call")
        return path

    def _room(self, code, token=None):
        """The room, and the role `token` holds in it. Caller holds _rooms_lock."""
        self._room_gc()
        room = self._rooms.get(code)
        if room is None:
            raise HTTPException(404, "no such room (it may have ended)")
        if token is not None and token not in room["tokens"]:
            raise HTTPException(403, "not a member of this room")
        room["last"] = time.monotonic()
        return room, room["tokens"].get(token)

    def _room_event(self, room, **ev):
        if len(room["events"]) >= ROOM_EVENTS:
            raise HTTPException(429, "this call is too long; start a new room")
        room["events"].append({"n": len(room["events"]), "t": round(time.monotonic() - room["started"], 1), **ev})

    def room_create(self, role):
        with self._rooms_lock:
            self._room_gc()
            if len(self._rooms) >= ROOM_MAX:
                raise HTTPException(429, "too many open rooms; wait for one to end")
            code = next(c for c in (f"{secrets.randbelow(10000):04d}" for _ in range(1000)) if c not in self._rooms)
            token = secrets.token_hex(16)
            self._rooms[code] = {"tokens": {token: role}, "events": [], "last": time.monotonic(),
                                 "started": time.monotonic(), "creator": role}
            return {"code": code, "token": token, "role": role, "creator": role}

    def _room_gc(self):
        now = time.monotonic()
        for c in [c for c, r in self._rooms.items() if now - r["last"] > ROOM_IDLE_S]:
            del self._rooms[c]

    def room_join(self, code, role):
        with self._rooms_lock:
            room, _ = self._room(code)
            if role in room["tokens"].values():
                raise HTTPException(409, f"the {role} role in this room is taken")
            token = secrets.token_hex(16)
            room["tokens"][token] = role
            self._room_event(room, kind="join", **{"from": role})
            return {"code": code, "token": token, "role": role, "creator": room["creator"]}

    def room_send(self, code, req):
        with self._rooms_lock:
            room, role = self._room(code, req.token)
            if req.kind == "turn":
                text = " ".join((req.text or "").split())
                if not text:
                    raise HTTPException(422, "empty turn")
                self._room_event(room, kind="turn", text=text, **{"from": role})  # the speaker is the sender's role
            elif req.kind == "signal":
                if not req.data:
                    raise HTTPException(422, "signal without data")
                self._room_event(room, kind="signal", data=req.data, **{"from": role})
            else:
                self._room_event(room, kind="leave", **{"from": role})
            return {"n": len(room["events"])}

    def room_events(self, code, token, after):
        with self._rooms_lock:
            room, role = self._room(code, token)
            return {"role": role, "creator": room["creator"], "roles": sorted(set(room["tokens"].values())),
                    "events": room["events"][after:], "n": len(room["events"])}

    def stt_order(self):
        """The engines engine=auto tries, in order: those with a key, the main one last while it rests."""
        state = self.stt_status()
        order = [e for e in AUTO_STT if state.get(e) == "ready"]
        if time.monotonic() < self.auto_rest_until and len(order) > 1:
            order = order[1:] + order[:1]
        return order

    def stt_auto(self, audio, bias):
        """engine=auto: Gemini first; Groq Whisper when Gemini fails, runs out of keys or takes longer than
        AUTO_WAIT_S. After that the main engine rests AUTO_REST_S, so the next turns do not wait on it again."""
        from concurrent.futures import ThreadPoolExecutor
        from concurrent.futures import TimeoutError as Late
        from .speech import transcribe
        t0 = time.perf_counter()
        order, tried = self.stt_order(), []
        if not order:
            return {"results": [{"engine": "auto", "error": "no speech-to-text key: set GEMINI_API_KEY or GROQ_API_KEY in .env"}],
                    "server_ms": 0.0}
        ex = ThreadPoolExecutor(len(order))  # no with-block: a late engine finishes in the background, unused
        try:
            for i, engine in enumerate(order):
                fut = ex.submit(transcribe, audio, engine=engine, bias=bias, cache_prefix=LIVE_PREFIX)
                try:
                    r = fut.result(timeout=None if i == len(order) - 1 else AUTO_WAIT_S)
                    return {"results": [r], "skipped": tried, "server_ms": round((time.perf_counter() - t0) * 1000, 1)}
                except Late:
                    tried.append({"engine": engine, "error": f"slower than {AUTO_WAIT_S:g} s"})
                except (RuntimeError, ValueError) as e:
                    log.warning("stt %s failed: %s", engine, e)
                    tried.append({"engine": engine, "error": str(e)})
                if engine == AUTO_STT[0]:
                    self.auto_rest_until = time.monotonic() + AUTO_REST_S
        finally:
            ex.shutdown(wait=False)
        return {"results": [tried[-1]], "skipped": tried[:-1], "server_ms": round((time.perf_counter() - t0) * 1000, 1)}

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

    def questions(self):
        """{finding: the question the page suggests for it}, engineer draft wording."""
        try:
            lang = bangla_resources()
        except (ConfigError, KeyError):
            return {}
        return {k: v["question_bn"] for k, v in {**lang.cues, **lang.quantity_context}.items() if v.get("question_bn")}

    def status(self):
        study, reason = self.study()
        questions = self.questions()
        try:
            labels = {k: v["label_bn"] for k, v in bangla_resources().cues.items()}
        except (ConfigError, KeyError):
            labels = {}
        findings = [{"id": fid, "en": f["en"], "bn": None if _unfilled(f["bn"]) else f["bn"],
                     "label_bn": labels.get(fid), "question_bn": questions.get(fid),  # engineer draft wording
                     "answer_type": f["answer_type"], "unit": f.get("unit")} for fid, f in self.registry.items()]
        from .experiment import pending_items
        with self._spend_lock:
            spent = self._spend_today()
        order = self.stt_order()
        return {"readers": self.reader_state, "findings": findings, "stt": self.stt_status(),
                "stt_auto": {"order": list(AUTO_STT), "active": order[0] if order else None},
                "decisions": {"available": study is not None, "reason": reason},
                "pending_config_items": pending_items(),
                "spend": {"today_usd": round(spent, 4), "cap_usd": self.cap_usd},
                "limits": {"max_turns": MAX_TURNS, "max_text": MAX_TEXT, "per_minute": self.limiter.capacity}}


def password_ok(header, password):
    """Does this Authorization header (HTTP Basic, any user name) carry the password?"""
    try:
        sent = base64.b64decode(header.removeprefix("Basic "))
    except ValueError:
        return False
    return secrets.compare_digest(sent.partition(b":")[2], password.encode())


def create_app(service, port, lan_ip=None, public_host=None, password=None):
    if public_host and not password:
        raise SystemExit("set TRIAGE_PASSWORD: a public server without a password lets anyone spend the API keys")
    app = FastAPI(title="Fever-rash triage: live test", docs_url=None, redoc_url=None, openapi_url=None)
    hosts = [*LOOPBACK, *([lan_ip] if lan_ip else [])]  # --lan: this laptop's Wi-Fi address too (B13)
    origins = {f"{scheme}://{h}:{port}" for h in hosts for scheme in ("http", "https")}
    if public_host:  # HTTPS on the default port, ended by the hosting service
        hosts.append(public_host)
        origins.add(f"https://{public_host}")

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if (password and request.url.path != "/api/health"  # the hosting service's probe sends no password
                and not password_ok(request.headers.get("authorization", ""), password)):
            return JSONResponse({"error": "password required"}, status_code=401,
                                headers={"WWW-Authenticate": 'Basic realm="triage", charset="UTF-8"'})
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

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)  # outermost: DNS rebinding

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
        return FileResponse(STATIC / "hw" / "index.html", headers={"Cache-Control": "no-cache"})  # a new build shows on reload

    @app.get("/lab")
    def lab():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health():  # liveness/readiness probe: no model call, no config parsing beyond what is cached
        ready = [n for n, st in service.reader_state.items() if st.get("status") == "ready"]
        return {"ok": bool(ready), "readers_ready": ready, "uptime_s": round(time.time() - service.started, 1)}

    # the address laptop B opens
    lan_url = f"https://{public_host}/" if public_host else f"https://{lan_ip}:{port}/" if lan_ip else None

    @app.get("/api/status")
    def status():
        return {**service.status(), "lan_url": lan_url}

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
        engines = list(dict.fromkeys(e for e in (engine, compare) if e))
        if engine == "auto" and not compare:
            engines = []
        elif any(e not in ENGINES for e in engines):
            raise HTTPException(422, f"unknown engine; one of {sorted(ENGINES)}")
        audio = await request.body()
        if audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
            raise HTTPException(422, "not a WAV file")
        wait = service.limiter.take()
        if wait:
            raise HTTPException(429, "rate limit reached, slow down", headers={"Retry-After": str(int(wait) + 1)})
        if not engines:
            return await run_in_threadpool(service.stt_auto, audio, bias)
        return await run_in_threadpool(service.stt, audio, engines, bias)

    @app.post("/api/room")
    def room_create(req: RoomCreate):
        return service.room_create(req.role)

    @app.post("/api/room/{code}/join")
    def room_join(req: RoomCreate, code: str = PathParam(pattern=ROOM_CODE)):
        return service.room_join(code, req.role)

    @app.post("/api/room/{code}/send")
    def room_send(req: RoomSend, code: str = PathParam(pattern=ROOM_CODE)):
        return service.room_send(code, req)

    @app.get("/api/room/{code}/events")
    def room_events(token: str = Query(pattern=ROOM_TOKEN), after: int = Query(default=0, ge=0),
                    code: str = PathParam(pattern=ROOM_CODE)):
        return service.room_events(code, token, after)

    @app.get("/api/calls")
    def demo_calls():
        listing = [{k: v for k, v in r.items() if k != "lines"} for r in service.demo_calls().values()]
        return {"calls": listing, "configured": DEMO_CALLS.is_dir()}

    @app.get("/api/calls/{cid}")
    def demo_call(cid: str = PathParam(pattern=CALL_ID)):
        r = service.demo_calls().get(cid)
        if not r:
            raise HTTPException(404, "no such demo call (or its audio is not downloaded)")
        return r

    @app.get("/api/calls/{cid}/audio")
    def demo_call_audio(cid: str = PathParam(pattern=CALL_ID)):
        return FileResponse(service.demo_audio(cid), media_type="audio/mpeg")  # Range requests: the player can seek

    @app.post("/api/upload")
    async def upload(request: Request):
        from starlette.concurrency import run_in_threadpool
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


def wifi_ip():
    """This laptop's address on the local network. A UDP connect sends no packet; it only picks the route."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sk:
        sk.connect(("10.255.255.255", 1))
        return sk.getsockname()[0]


def tls_files(ip):
    """A self-signed certificate for 127.0.0.1 and `ip`, made once with openssl into runs/tls/ (git-ignored).
    Chrome allows the microphone on another computer's address only over HTTPS."""
    folder = ROOT / "runs" / "tls"
    cert, key = folder / f"cert-{ip}.pem", folder / f"key-{ip}.pem"
    if cert.exists() and key.exists():
        return cert, key
    git = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git"
    tool = shutil.which("openssl") or next((str(p) for p in (git / "usr" / "bin" / "openssl.exe",
                                                             git / "mingw64" / "bin" / "openssl.exe") if p.exists()), None)
    if not tool:
        raise SystemExit("--lan needs openssl to make a certificate (it comes with Git for Windows)")
    folder.mkdir(parents=True, exist_ok=True)
    import subprocess
    subprocess.run([tool, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "365", "-keyout", str(key),
                    "-out", str(cert), "-subj", "/CN=triage-demo",
                    "-addext", f"subjectAltName=IP:{ip},IP:127.0.0.1,DNS:localhost"], check=True, capture_output=True)
    return cert, key


def serve(port=8765, use_laya=True, rate_per_minute=60, open_browser=False, laya_checkpoint=None, host="127.0.0.1",
          bert_checkpoint=None, lan=False):
    import uvicorn
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ip = wifi_ip() if lan else None
    app = create_app(LiveService(use_laya, rate_per_minute, laya_checkpoint, bert_checkpoint), port, lan_ip=ip,
                     public_host=os.environ.get("RENDER_EXTERNAL_HOSTNAME"), password=os.environ.get("TRIAGE_PASSWORD"))
    if lan:  # two-person call on the same Wi-Fi: HTTPS on every address of this laptop
        cert, key = tls_files(ip)
        print(f"Two-person call: laptop A opens https://127.0.0.1:{port}/ ; laptop B opens https://{ip}:{port}/\n"
              "  (a self-signed certificate: accept the browser warning once; Ctrl+C to stop)")
        uvicorn.run(app, host="0.0.0.0", port=port, log_level="info", server_header=False, proxy_headers=False,
                    ssl_certfile=str(cert), ssl_keyfile=str(key))
        return
    # 127.0.0.1, not localhost: on Windows "localhost" tries IPv6 (::1) first and the server listens
    # on IPv4 only, which cost 0.2-2 s per new connection (measured 2026-10-04). Both are secure
    # contexts for the microphone.
    url = f"http://127.0.0.1:{port}/"
    print(f"Live test: {url}  (Chrome or Edge; Ctrl+C to stop)")
    if open_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    # Loopback only by default. host=0.0.0.0 is for the container image: run locally, its port must still be
    # published to the host's loopback (docker run -p 127.0.0.1:8765:8765); on Render, the Host allow-list
    # admits only the service's own name, behind the password.
    uvicorn.run(app, host=host, port=port, log_level="info", server_header=False, proxy_headers=False)
