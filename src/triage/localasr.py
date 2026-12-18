"""Offline Bangla speech to text and uploaded audio files for the live page (T14). Audio never leaves this machine.

Model: kazalbrur/bangla-asr-conformer-120m-dialects (Conformer-CTC, Apache-2.0) as int8 ONNX, run by sherpa-onnx on
CPU, with Silero VAD cutting at pauses: the same files and settings that made work/local_asr in the dataset repo
(its build_dataset.py, "local transcription"). LOCAL_ASR_DIR names the folder, laid out as in the Bangla-ASR repo.
Uploads are converted by ffmpeg, which must be on PATH.
"""
import functools
import io
import os
import shutil
import subprocess
import threading
import wave
from pathlib import Path

from .cache import ROOT
from .speech import read_wav

SR = 16000
MAX_SECONDS = 30 * 60
JOIN_GAP, JOIN_MAX = 0.7, 15.0  # seconds: pieces closer than this are one turn, up to this long
FILES = {"model": "sherpa-model/model.int8.onnx", "tokens": "sherpa-model/tokens.txt",
         "vad": "webapp/model/silero_vad.onnx"}
_LOCK = threading.Lock()  # one decode at a time: it already uses 4 threads


def _path(key):
    return Path(os.environ.get("LOCAL_ASR_DIR") or ROOT / "models" / "local-asr") / FILES[key]


def missing(*keys):
    """Why offline recognition (or only the given files) cannot run here, or None."""
    import importlib.util
    if importlib.util.find_spec("sherpa_onnx") is None:
        return 'sherpa-onnx is not installed: pip install -e ".[asr-local]" and restart'
    lost = [str(_path(k)) for k in keys or FILES if not _path(k).exists()]
    return f"model file not found: {lost[0]}. Set LOCAL_ASR_DIR in .env (README, Live test page) and restart" if lost else None


def _need(*keys):
    why = missing(*keys)
    if why:
        raise RuntimeError(why)


def decode(src, dst):
    """Any wav/mp3/m4a/ogg file -> 16 kHz mono 16-bit WAV at `dst`. Returns its length in seconds."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not installed or not on PATH: install it (ffmpeg.org) and restart")
    try:  # the file is untrusted: local files only, these four containers only (no playlists that open other files)
        p = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-protocol_whitelist", "file",
                            "-format_whitelist", "wav,mp3,mov,ogg", "-i", str(src), "-vn", "-map_metadata", "-1",
                            "-ac", "1", "-ar", str(SR), "-t", str(MAX_SECONDS + 1), "-c:a", "pcm_s16le", "-f", "wav",
                            str(dst)], capture_output=True, timeout=300)
    except subprocess.TimeoutExpired:
        raise RuntimeError("converting the audio took longer than 5 minutes") from None
    seconds = 0.0
    if p.returncode == 0:
        with wave.open(str(dst)) as w:
            seconds = w.getnframes() / w.getframerate()
    if not seconds:
        raise ValueError("this file could not be read as wav, mp3, m4a or ogg audio")
    if seconds > MAX_SECONDS:
        raise ValueError(f"the recording is longer than {MAX_SECONDS // 60} minutes: cut it into shorter files")
    return seconds


def join(pieces):
    """Merge neighbouring (start, end) pieces split by a short pause, so a long call stays under the turn limit."""
    out = []
    for a, b in pieces:
        if out and a - out[-1][1] < JOIN_GAP and b - out[-1][0] <= JOIN_MAX:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def cuts(path):
    """[(start, end)] seconds of the speech in a 16 kHz WAV file, cut at pauses."""
    _need("vad")
    import sherpa_onnx
    x, rate = read_wav(Path(path).read_bytes())
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(_path("vad"))
    cfg.silero_vad.min_silence_duration, cfg.silero_vad.max_speech_duration = 0.3, 20
    cfg.sample_rate = rate
    vad, n = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=len(x) / rate + 10), cfg.silero_vad.window_size
    for i in range(0, len(x), n):
        vad.accept_waveform(x[i:i + n])
    vad.flush()
    out = []
    while not vad.empty():
        out.append((vad.front.start / rate, (vad.front.start + len(vad.front.samples)) / rate))
        vad.pop()
    return [(round(a, 2), round(b, 2)) for a, b in join(out)]


def piece(path, start, end):
    """WAV bytes of seconds [start, end] of a WAV file."""
    with wave.open(str(path)) as w:
        rate = w.getframerate()
        w.setpos(min(int(start * rate), w.getnframes()))
        frames = w.readframes(max(0, int((end - start) * rate)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)
    return buf.getvalue()


@functools.lru_cache(maxsize=1)
def _recognizer(model, tokens):
    import sherpa_onnx
    return sherpa_onnx.OfflineRecognizer.from_nemo_ctc(model=model, tokens=tokens, num_threads=4,
                                                       decoding_method="greedy_search")


def transcribe(wav):
    """Text of one utterance (WAV bytes)."""
    _need("model", "tokens")
    x, rate = read_wav(wav)
    with _LOCK:
        rec = _recognizer(str(_path("model")), str(_path("tokens")))
        s = rec.create_stream()
        s.accept_waveform(rate, x)
        rec.decode_stream(s)
        return s.result.text.strip()
