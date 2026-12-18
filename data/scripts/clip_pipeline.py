"""
clip_pipeline.py
─────────────────────────────────────────────────────────────────────────────
Downloads YouTube audio, extracts clips, fetches YT captions where available,
falls back to faster-whisper ASR, then writes per-clip WAV + JSON files that
conform to dialogue.schema.json.

Speakers are labelled HW (স্বাস্থ্যকর্মী) and CG (অভিভাবক) – assignment is
heuristic (first speaker = HW, alternates = CG / HW ...) and can be edited.
"""

import json, os, re, subprocess, sys, tempfile, textwrap, wave
from pathlib import Path
from datetime import datetime

import numpy as np
# ── pip install yt-dlp faster-whisper ──────────────────────────────────────
import yt_dlp
from faster_whisper import WhisperModel

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════
OUT_DIR   = Path(r"E:\Projects\Realtime Triage\realtime-triage\data\raw\yt_call_clips")
TMP_DIR   = Path(r"E:\Projects\Realtime Triage\realtime-triage\data\scripts\_tmp")
WHISPER_MODEL = "small"       # tiny / base / small / medium / large-v3
WHISPER_LANG  = "bn"          # Bangla
DEIDENTIFIED_BY = "pipeline_v1"

CLIPS = [
    # (video_id, clip_index, start_sec, end_sec)
    ("S5HdSXlbODs", 1, 15*60+25,  17*60+17),
    ("S5HdSXlbODs", 2, 42*60+45,  43*60+50),
    ("WnKWbtk4KPs", 1, 32*60+7,   33*60+15),
    ("WnKWbtk4KPs", 2, 35*60+42,  36*60+33),
    ("QIyz4UKEOPo", 1, 24*60+43,  25*60+11),
    ("QIyz4UKEOPo", 2, 31*60+35,  33*60+0),
    ("uaHv8i_u2cE", 1, 41*60+0,   41*60+27),
    ("yPyJRFuvlG0", 1, 27*60+10,  28*60+0),
    ("D9qatcKYGx8", 1, 15*60+37,  17*60+17),
    ("D9qatcKYGx8", 2, 22*60+22,  23*60+47),
    ("wCYEl6aO6qU", 1, 12*60+6,   12*60+18),
    ("wCYEl6aO6qU", 2, 20*60+1,   20*60+23),
    ("Zo07GGk3LyY", 1, 10*60+26,  11*60+0),
    ("Zo07GGk3LyY", 2, 11*60+8,   11*60+54),
    ("Zo07GGk3LyY", 3, 14*60+56,  15*60+24),
    # batch 2
    ("gw1BkMCllkw", 1, 9*60+6,    9*60+51),
    ("gw1BkMCllkw", 2, 12*60+52,  13*60+25),
    ("gw1BkMCllkw", 3, 14*60+49,  15*60+41),
    ("KbyYCPrmcyM", 1, 9*60+16,   10*60+45),
    ("XGiLEpuB1-Y", 1, 34*60+42,  36*60+8),
    ("FgD16iQmQgY", 1, 18*60+18,  19*60+20),
    ("FgD16iQmQgY", 2, 28*60+18,  29*60+42),
    ("FgD16iQmQgY", 3, 35*60+38,  36*60+32),
    ("XJZBb1_UHtg", 1, 40*60+24,  41*60+8),
    ("XJZBb1_UHtg", 2, 45*60+13,  46*60+31),
]

# ═══════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def ts(sec: float) -> str:
    h, r = divmod(int(sec), 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def clip_id(vid: str, idx: int) -> str:
    return f"yt_call_{vid}_{idx:02d}"


def download_full_audio(vid: str, out_path: Path) -> Path:
    """Download best audio for the whole video as a WAV (mono 16kHz 16-bit)."""
    wav = out_path / f"{vid}_full.wav"
    if wav.exists():
        print(f"  [cache] {wav.name}")
        return wav
    url = f"https://www.youtube.com/watch?v={vid}"
    print(f"  [download] {url}")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": str(out_path / f"{vid}_full.%(ext)s"),
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
        }],
        "postprocessor_args": ["-ar", "16000", "-ac", "1", "-sample_fmt", "s16"],
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    # yt-dlp may name it .wav already; find it
    candidates = list(out_path.glob(f"{vid}_full*.wav"))
    if not candidates:
        raise FileNotFoundError(f"Download failed for {vid}")
    return candidates[0]


def fetch_yt_captions(vid: str) -> list[dict] | None:
    """
    Try to get Bengali (or auto-generated) captions from YouTube.
    Returns list of {start, end, text} dicts, or None if unavailable.
    """
    url = f"https://www.youtube.com/watch?v={vid}"
    sub_tmp = TMP_DIR / f"{vid}_subs"
    sub_tmp.mkdir(parents=True, exist_ok=True)
    ydl_opts = {
        "skip_download": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["bn", "bn-BD", "en"],
        "subtitlesformat": "json3",
        "outtmpl": str(sub_tmp / "%(id)s"),
        "quiet": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
    except Exception as e:
        print(f"    [warn] caption fetch failed (may be rate-limited): {e}")
        return None

    # pick best subtitle file (prefer bn over en)
    for lang in ["bn", "bn-BD", "en"]:
        for suffix in [f".{lang}.json3", f".{lang}-orig.json3"]:
            f = sub_tmp / f"{vid}{suffix}"
            if f.exists():
                return parse_json3(f)
    return None


def parse_json3(path: Path) -> list[dict]:
    """Parse YouTube json3 subtitle format into {start, end, text} list."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    segments = []
    for event in data.get("events", []):
        start = event.get("tStartMs", 0) / 1000.0
        dur   = event.get("dDurationMs", 0) / 1000.0
        segs  = event.get("segs", [])
        text  = "".join(s.get("utf8", "") for s in segs).strip()
        if text and text != "\n":
            segments.append({"start": start, "end": start + dur, "text": text})
    return segments


def slice_captions(captions: list[dict], start: float, end: float) -> list[dict]:
    """Extract captions within [start, end] and re-zero the timestamps."""
    out = []
    for c in captions:
        if c["end"] <= start or c["start"] >= end:
            continue
        out.append({
            "start": max(0.0, c["start"] - start),
            "end":   min(end - start, c["end"] - start),
            "text":  c["text"],
        })
    return out


def extract_clip_wav(full_wav: Path, start: float, end: float, out_path: Path) -> Path:
    """Cut [start, end] from full_wav into out_path as 16kHz mono 16-bit PCM WAV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration = end - start
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-t",  str(duration),
        "-i",  str(full_wav),
        "-ar", "16000",
        "-ac", "1",
        "-sample_fmt", "s16",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode())
    return out_path


def transcribe_clip(wav: Path, model: WhisperModel) -> list[dict]:
    """ASR a clip WAV with faster-whisper; loads audio via wave stdlib to
    avoid av compatibility issues, then passes float32 numpy array."""
    print(f"     [ASR] transcribing {wav.name} …", flush=True)
    with wave.open(str(wav), "rb") as wf:
        assert wf.getsampwidth() == 2 and wf.getnchannels() == 1
        sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    segments, _ = model.transcribe(audio, language=WHISPER_LANG, beam_size=5)
    result = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments]
    print(f"     [ASR] done — {len(result)} segments", flush=True)
    return result


def segments_to_turns(segments: list[dict]) -> list[dict]:
    """
    Heuristic: alternate HW / CG per segment (first = HW).
    'turns' with the same inferred speaker as the previous are merged.
    """
    speakers = ["HW", "CG"]
    turns = []
    for i, seg in enumerate(segments):
        spk = speakers[i % 2]
        t_val = round(seg["start"], 2)
        text  = seg["text"].strip()
        if not text:
            continue
        if turns and turns[-1]["speaker"] == spk:
            turns[-1]["text"] += " " + text
        else:
            turns.append({"speaker": spk, "text": text, "t": t_val})
    return turns


def build_dialogue(vid: str, idx: int, turns: list[dict], source_note: str) -> dict:
    cid = clip_id(vid, idx)
    return {
        "id":             cid,
        "card_id":        None,
        "variant":        "bangla",
        "source":         "real_call",
        "noise":          "none",
        "deidentified":   False,
        "deidentified_by": DEIDENTIFIED_BY,
        "meta": {
            "youtube_id":  vid,
            "clip_index":  idx,
            "transcript_source": source_note,
            "created_at":  datetime.utcnow().isoformat() + "Z",
        },
        "turns": turns,
    }


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f" Loading Whisper model '{WHISPER_MODEL}' …")
    print(f"{'='*60}\n")
    whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")

    # group clips by video to avoid re-downloading
    from collections import defaultdict
    by_vid: dict[str, list] = defaultdict(list)
    for vid, idx, start, end in CLIPS:
        by_vid[vid].append((idx, start, end))

    summary = []

    for vid, clip_list in by_vid.items():
        print(f"\n{'─'*60}", flush=True)
        print(f" VIDEO: {vid}", flush=True)
        print(f"{'─'*60}", flush=True)

        # 1. download full audio
        full_wav = download_full_audio(vid, TMP_DIR)

        # 2. fetch YT captions once per video
        print(f"  [captions] fetching …", flush=True)
        captions = fetch_yt_captions(vid)
        cap_source = "youtube_captions" if captions else "whisper_asr"
        print(f"  [captions] source = {cap_source}", flush=True)

        for idx, start, end in sorted(clip_list):
            cid = clip_id(vid, idx)
            clip_dir = OUT_DIR / cid
            json_out = clip_dir / f"{cid}.json"

            # skip already-processed clips
            if json_out.exists():
                print(f"\n  ── Clip {idx}: {ts(start)} → {ts(end)}  ({cid})  [SKIP — already done]", flush=True)
                with open(json_out, encoding="utf-8") as fh:
                    d = json.load(fh)
                summary.append((cid, clip_dir / f"{cid}.wav", json_out, d.get("meta",{}).get("transcript_source","?"), len(d.get("turns",[]))))
                continue

            print(f"\n  ── Clip {idx}: {ts(start)} → {ts(end)}  ({cid})", flush=True)

            # 3. cut WAV clip
            clip_dir = OUT_DIR / cid
            clip_dir.mkdir(parents=True, exist_ok=True)
            wav_out = clip_dir / f"{cid}.wav"
            extract_clip_wav(full_wav, start, end, wav_out)
            print(f"     WAV  → {wav_out.relative_to(OUT_DIR.parent.parent)}", flush=True)

            # 4. get transcript
            if captions:
                segs = slice_captions(captions, start, end)
                if not segs:
                    print(f"     [warn] no captions in range, falling back to ASR", flush=True)
                    segs = transcribe_clip(wav_out, whisper)
                    src = "whisper_asr"
                else:
                    src = "youtube_captions"
            else:
                segs = transcribe_clip(wav_out, whisper)
                src = "whisper_asr"

            # 5. build turns & dialogue JSON
            turns = segments_to_turns(segs)
            dialogue = build_dialogue(vid, idx, turns, src)
            json_out = clip_dir / f"{cid}.json"
            with open(json_out, "w", encoding="utf-8") as fh:
                json.dump(dialogue, fh, ensure_ascii=False, indent=2)
            print(f"     JSON → {json_out.relative_to(OUT_DIR.parent.parent)}", flush=True)
            summary.append((cid, wav_out, json_out, src, len(turns)))

    # ── final summary ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f" DONE — {len(summary)} clips")
    print(f"{'='*60}")
    print(f"{'ID':<30}  {'turns':>5}  {'src'}")
    print(f"{'─'*60}")
    for cid, _, _, src, n in summary:
        print(f"{cid:<30}  {n:>5}  {src}")
    print(f"\nAll files in: {OUT_DIR}\n")


if __name__ == "__main__":
    main()
