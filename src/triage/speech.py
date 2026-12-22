"""Hosted speech to text (live page, ASR round-trip benchmark) and text to speech (round trip).

API references, read 2026-10-04 (no parameter here is from memory):
- Groq Whisper, console.groq.com/docs/speech-to-text ("Audio Transcriptions"):
  POST https://api.groq.com/openai/v1/audio/transcriptions, `Authorization: Bearer`, multipart form:
  file, model (whisper-large-v3 | whisper-large-v3-turbo), language (ISO-639-1), prompt ("guide the
  model's style or specify how to spell unfamiliar words", at most 224 tokens), response_format
  (json | verbose_json | text), temperature (default 0). verbose_json segments carry avg_logprob,
  no_speech_prob and compression_ratio. Groq's Cloudflare front refuses urllib's default
  User-Agent (HTTP 403 "error code: 1010", seen 2026-10-04), so one is always sent.
- Gemini Transcribe, ai.google.dev/gemini-api/docs/generate-content/transcribe (model
  gemini-3.5-transcribe): POST .../v1beta/models/gemini-3.5-transcribe:generateContent, header
  `x-goog-api-key`; generationConfig.audioTranscriptionConfig {languageCodes (BCP-47),
  customVocabulary (up to 1,000 terms, "best results typically achieved with up to 100"), mode
  VERBATIM (default) | SMART}. Text in candidates[0].content.parts[].audioTranscription.text.
  VERBATIM is kept on purpose: SMART "resolves spoken corrections", and a caregiver correcting
  themselves is evidence here. The guide's examples upload through the Files API; inlineData
  (base64) works for short clips (checked 2026-10-04).
- Gemini TTS, ai.google.dev/gemini-api/docs/speech-generation: POST .../v1beta/interactions,
  {model: gemini-3.8-flash-tts, input: [{type: user_input, content: [{type: text, text}]}],
  response_format: {type: audio, mime_type: audio/wav}, generation_config: {speech_config:
  [{voice}]}}; WAV, 24 kHz mono 16-bit, base64 in steps[].content[].data. Bangla is listed.

Every transcription goes through cache.cached_call (keyed by the audio's sha256 and the full
config), so a benchmark re-runs bit-identically and every call is logged. Audio is sent to a
hosted service: only synthetic speech or attested no-patient-data sessions (protocol rule 8).
"""
import base64
import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.request
import uuid
import wave

import numpy as np

from .cache import ROOT, cached_call, provider_error

UA = "triage-research/0.3 (+local research prototype)"
GEMINI = "https://generativelanguage.googleapis.com/v1beta"
ENGINES = {
    "groq-whisper-v3": {"provider": "groq", "model": "whisper-large-v3"},
    "groq-whisper-v3-turbo": {"provider": "groq", "model": "whisper-large-v3-turbo"},
    "gemini-transcribe": {"provider": "gemini", "model": "gemini-3.5-transcribe"},
    "local-conformer": {"provider": "local", "model": "bangla-asr-conformer-120m-dialects int8"},  # localasr.py
}
TTS_MODEL = "gemini-3.8-flash-tts"
# Same Gemini TTS family, older request format (generateContent, responseModalities AUDIO, PCM in
# candidates[0].content.parts[0].inlineData); its own free-tier quota.
GENERATE_CONTENT_TTS = {"gemini-2.5-flash-preview-tts"}
TTS_CACHE = ROOT / "cache" / "tts"
MAX_AUDIO_BYTES = 10 * 1024 * 1024  # Groq allows 25 MB, Gemini 20 MB per request; utterances are far smaller


def _keys(name):
    """The keys in env var `name`: one key, or several separated by commas (each one adds free quota)."""
    keys = [k.strip() for k in os.environ.get(name, "").split(",") if k.strip()]
    if not keys:
        raise RuntimeError(f"{name} is not set (put it in .env or the environment and restart)")
    return keys


_first = {}  # env var -> index of the key that last worked, tried first next time
NEXT_KEY = ("HTTP 401", "HTTP 403", "HTTP 429", "daily quota")  # this key is bad or out of quota: another may work


def _key(name):
    keys = _keys(name)
    return keys[_first.get(name, 0) % len(keys)]


def _with_key(name, send):
    """send(key, retry_429) with each key in turn, from the one that last worked, until one is accepted."""
    keys = _keys(name)
    start = _first.get(name, 0)
    for i in range(len(keys)):
        j = (start + i) % len(keys)
        try:
            out = send(keys[j], len(keys) == 1)  # with spare keys, move on at once instead of waiting out a 429
        except RuntimeError as e:
            if i == len(keys) - 1 or not any(m in str(e) for m in NEXT_KEY):
                raise
            continue
        _first[name] = j
        return out


def _http(url, body, headers, timeout=120, retries=5, retry_429=True):
    """POST with retry on 429/5xx (Retry-After honoured). Returns parsed JSON."""
    req = urllib.request.Request(url, data=body, method="POST", headers={"User-Agent": UA, **headers})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            body = e.read()
            if e.code == 429 and (b"PerDay" in body or b"per day" in body.lower()):  # a daily quota will not clear by retrying
                raise RuntimeError(f"daily quota exhausted at {url.split('/')[2]} (free tier: Gemini Transcribe "
                                   "25 requests/day, TTS 10/day per model); it resets daily") from None
            if e.code in (429, 500, 502, 503, 529) and attempt < retries and (retry_429 or e.code != 429):
                time.sleep(min(60.0, float(e.headers.get("retry-after") or 2 ** (attempt + 1))))
                continue
            raise RuntimeError(f"HTTP {e.code} from {url.split('/')[2]}: {provider_error(body)}") from None
        except urllib.error.URLError as e:
            if attempt < retries:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"cannot reach {url.split('/')[2]}: {e.reason}") from None


def _multipart(fields, audio, filename="audio.wav", mime="audio/wav"):
    b = uuid.uuid4().hex
    out = [f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items()]
    out.append(f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
               f"Content-Type: {mime}\r\n\r\n".encode() + audio + b"\r\n")
    out.append(f"--{b}--\r\n".encode())
    return b"".join(out), f"multipart/form-data; boundary={b}"


def vocabulary(limit=100):
    """Domain terms for speech biasing, derived from configs/bangla.yaml (cue words in Bangla script
    and number/unit words), so the list is versioned with the lexicon instead of written twice."""
    from . import bangla
    from .numbers import lexicon
    r, terms = bangla.resources(), []
    for cue in r.cues.values():
        for c in cue["present"][:3]:
            if any("ঀ" <= ch <= "৿" for ch in c.text) and "*" not in c.text:
                terms.append(c.text)
    for unit_words in lexicon()["unit_words"]:
        if any("ঀ" <= ch <= "৿" for ch in unit_words[0]):
            terms.append(unit_words[0])
    return list(dict.fromkeys(terms))[:limit]


def whisper_prompt(max_chars=90):
    """A short Bangla spelling guide for Whisper's `prompt` (224-token cap; Bangla costs about one
    token per character or two, so the prompt stays under ~100 characters)."""
    out = ""
    for t in vocabulary():
        if len(out) + len(t) + 2 > max_chars:
            break
        out += ("" if not out else ", ") + t
    return out + "।"


def transcribe(audio, engine="gemini-transcribe", language="bn", bias=True, mime="audio/wav", offline=False,
               cache_prefix=""):
    """{text, engine, model, latency_ms, cache_hit, quality} for one utterance of audio bytes."""
    if engine not in ENGINES:
        raise ValueError(f"unknown STT engine {engine!r}; one of {sorted(ENGINES)}")
    if len(audio) > MAX_AUDIO_BYTES:
        raise ValueError("audio too long for one utterance")
    spec = ENGINES[engine]
    if spec["provider"] == "local":  # never cached: the audio and its text stay out of cache/ and logs/
        from . import localasr
        t0 = time.perf_counter()
        return {"text": localasr.transcribe(audio), "engine": engine, "model": spec["model"],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "cache_hit": False, "quality": {}}
    if spec["provider"] == "groq":
        config = {"model": spec["model"], "language": language, "response_format": "verbose_json",
                  "temperature": "0", **({"prompt": whisper_prompt()} if bias else {})}
    else:
        tc = {"languageCodes": ["bn-BD" if language == "bn" else language], "mode": "VERBATIM"}
        if bias:
            tc["customVocabulary"] = vocabulary()
        config = {"model": spec["model"], "audioTranscriptionConfig": tc}
    request = {"engine": engine, "audio_sha256": hashlib.sha256(audio).hexdigest(), "mime": mime, "config": config}

    def call(_req):
        if spec["provider"] == "groq":
            body, ctype = _multipart(config, audio, mime=mime)
            raw = _with_key("GROQ_API_KEY", lambda k, r429: _http(
                "https://api.groq.com/openai/v1/audio/transcriptions", body,
                {"Authorization": f"Bearer {k}", "Content-Type": ctype}, retry_429=r429))
        else:
            body = json.dumps({"contents": [{"parts": [{"inlineData": {"mimeType": mime,
                                                                       "data": base64.b64encode(audio).decode()}}]}],
                               "generationConfig": {"audioTranscriptionConfig": config["audioTranscriptionConfig"]}})
            raw = _with_key("GEMINI_API_KEY", lambda k, r429: _http(
                f"{GEMINI}/models/{spec['model']}:generateContent", body.encode(),
                {"x-goog-api-key": k, "Content-Type": "application/json"}, retry_429=r429))
        return raw, {"model": engine, "model_version": raw.get("modelVersion", spec["model"]),
                     "input_tokens": (raw.get("usageMetadata") or {}).get("promptTokenCount"), "output_tokens": None,
                     "cost_usd": None, "context_truncated": False}

    rec = cached_call(f"{cache_prefix}stt-{engine}", request, call, offline=offline)
    raw = rec["raw_output"]
    if spec["provider"] == "groq":
        text = raw.get("text", "")
        segs = raw.get("segments") or []
        quality = {"avg_logprob": min((s["avg_logprob"] for s in segs), default=None),
                   "no_speech_prob": max((s["no_speech_prob"] for s in segs), default=None)}
    else:
        parts = (raw.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
        text = " ".join(p["audioTranscription"]["text"] for p in parts if "audioTranscription" in p)
        quality = {}
    return {"text": text.strip(), "engine": engine, "model": rec.get("model_version"),
            "latency_ms": rec.get("latency_ms"), "cache_hit": rec.get("cache_hit"), "quality": quality}


def synthesize(text, voice="Kore", model=TTS_MODEL, style=None):
    """WAV bytes of `text` spoken by Gemini TTS, cached on disk by (model, voice, style, text).
    Free tier: about 10 requests per day per TTS model (HTTP 429 text, 2026-10-04), so callers batch
    many lines into one request (roundtrip.py)."""
    key = [model, voice, text] if style is None else [model, voice, style, text]
    h = hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()
    path = TTS_CACHE / f"{h}.wav"
    if path.exists():
        return path.read_bytes()
    if model in GENERATE_CONTENT_TTS:  # older TTS models: generateContent, raw PCM back (checked 2026-10-04)
        body = {"contents": [{"parts": [{"text": text}]}],
                "generationConfig": {"responseModalities": ["AUDIO"],
                                     "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}}}
        raw = _http(f"{GEMINI}/models/{model}:generateContent", json.dumps(body, ensure_ascii=False).encode(),
                    {"x-goog-api-key": _key("GEMINI_API_KEY"), "Content-Type": "application/json"}, timeout=180)
        part = raw["candidates"][0]["content"]["parts"][0]["inlineData"]  # audio/L16;codec=pcm;rate=24000
        rate = int(part["mimeType"].split("rate=")[1]) if "rate=" in part["mimeType"] else 24000
        pcm = np.frombuffer(base64.b64decode(part["data"]), dtype="<i2").astype(np.float32) / 32768
        wav = write_wav(pcm, rate)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(wav)
        return wav
    content = {"type": "text", "text": text}
    if style:  # speech_metadata annotation, docs "speech-generation": steers delivery, not wording
        content["annotations"] = [{"type": "speech_metadata", "style": style}]
    body = {"model": model, "input": [{"type": "user_input", "content": [content]}],
            "response_format": {"type": "audio", "mime_type": "audio/wav"},
            "generation_config": {"speech_config": [{"voice": voice}]}}
    raw = _http(f"{GEMINI}/interactions", json.dumps(body, ensure_ascii=False).encode(),
                {"x-goog-api-key": _key("GEMINI_API_KEY"), "Content-Type": "application/json"}, timeout=180)
    data = next((c["data"] for s in raw.get("steps", []) for c in (s.get("content") or [])
                 if isinstance(c, dict) and c.get("data")), None)
    if not data:
        raise RuntimeError(f"TTS returned no audio: {json.dumps(raw)[:300]}")
    wav = base64.b64decode(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(wav)
    return wav


# ---------------------------------------------------------------- audio helpers (stdlib wave + numpy)

def read_wav(wav):
    with wave.open(io.BytesIO(wav)) as w:
        if w.getsampwidth() != 2:
            raise ValueError("16-bit PCM WAV expected")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(axis=1)
        return x, w.getframerate()


def write_wav(x, rate):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def phone_channel(wav, snr_db=20.0, seed=0):
    """Narrowband telephone simulation: 300-3400 Hz band, 8 kHz sampling, additive white noise at
    `snr_db`. The triage calls are phone calls; TTS audio is studio-clean and flatters every engine.
    # ponytail: no codec (AMR/GSM) artefacts or packet loss; add a real codec if recordings show them.
    """
    from scipy.signal import butter, resample_poly, sosfilt
    x, rate = read_wav(wav)
    y = resample_poly(x, 8000, rate)
    y = sosfilt(butter(6, [300, 3400], btype="bandpass", fs=8000, output="sos"), y)
    rms = float(np.sqrt(np.mean(y ** 2))) or 1e-6
    y = y + np.random.default_rng(seed).normal(0, rms / (10 ** (snr_db / 20)), len(y))
    return write_wav(y / max(1.0, float(np.abs(y).max())), 8000)


# ---------------------------------------------------------------- scoring transcripts

def _norm_words(text):
    import re
    import unicodedata
    t = unicodedata.normalize("NFC", text).replace("‍", "").replace("‌", "")
    return [w for w in re.split(r"[\s,;:!?।|.()\"'“”‘’\-–—…]+", t.lower()) if w]


def align(ref, hyp):
    """Word alignment by edit distance: [(ref_word or None, hyp_word or None)] (None = insertion/deletion)."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=int)
    d[:, 0], d[0, :] = range(n + 1), range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    out, i, j = [], n, m
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            out.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            out.append((ref[i - 1], None))
            i -= 1
        else:
            out.append((None, hyp[j - 1]))
            j -= 1
    return out[::-1]


def error_rates(ref_text, hyp_text):
    """(WER, CER) after NFC, lower case and punctuation removal."""
    r, h = _norm_words(ref_text), _norm_words(hyp_text)
    wer = sum(a != b for a, b in align(r, h)) / max(1, len(r))
    rc, hc = list("".join(r)), list("".join(h))
    cer = sum(a != b for a, b in align(rc, hc)) / max(1, len(rc))
    return wer, cer


def split_on_pauses(wav, n_expected, min_gap_ms=450, frame_ms=20, lengths=None):
    """Cut synthetic speech into utterances at the longest pauses: [(start_s, end_s)] of length
    n_expected, or None when there are not enough clear pauses (the caller then aligns instead).
    With `lengths` (characters per line), a cut is accepted only if every piece's seconds per
    character is within 2x of the median: a short line without a long pause after it otherwise
    shifts every later clip by one line (seen on the scripts set, 2026-10-04)."""
    x, rate = read_wav(wav)
    hop = int(rate * frame_ms / 1000)
    rms = np.array([np.sqrt(np.mean(x[i:i + hop] ** 2)) for i in range(0, len(x) - hop, hop)])
    if not len(rms):
        return None
    quiet = rms < max(np.percentile(rms, 10) * 3, rms.max() * 0.02)
    gaps, i = [], 0
    while i < len(quiet):  # runs of quiet frames inside the speech
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            if i > 0 and j < len(quiet) and (j - i) * frame_ms >= min_gap_ms:
                gaps.append((j - i, i, j))
            i = j
        else:
            i += 1
    if len(gaps) < n_expected - 1:
        return None
    cuts = sorted(sorted(gaps, reverse=True)[:n_expected - 1], key=lambda g: g[1])
    loud = np.flatnonzero(~quiet)
    bounds, start = [], loud[0]
    for _, a, b in cuts:
        bounds.append((start * frame_ms / 1000, a * frame_ms / 1000))
        start = b
    bounds.append((start * frame_ms / 1000, (loud[-1] + 1) * frame_ms / 1000))
    if lengths:
        rate_ = [(b - a) / max(1, n) for (a, b), n in zip(bounds, lengths)]
        med = float(np.median(rate_))
        if any(not (med / 2 <= r <= med * 2) for r in rate_):
            return None
    return bounds


def clip(wav, start_s, end_s, pad_s=0.15):
    x, rate = read_wav(wav)
    return write_wav(x[max(0, int((start_s - pad_s) * rate)):int((end_s + pad_s) * rate)], rate)
