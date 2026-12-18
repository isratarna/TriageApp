"""ASR for role-played calls (spec DATA 5): one audio file per speaker, merged into turns by time.

faster-whisper 1.2.1 API, from its installed source: `WhisperModel(model_size_or_path, device,
compute_type)`; `model.transcribe(audio, language=, beam_size=, temperature=)` returns (segments,
info), each segment with `.start`, `.end`, `.text`. temperature=0.0 disables sampling fallback,
so transcription is deterministic. The checkpoint is pinned by snapshot revision.
The output is real data: it must be de-identified by a person before any remote API call.
# ponytail: TTS -> ASR noise condition not built (optional in spec); add when requested.
"""
MODEL = {"repo": "Systran/faster-whisper-medium", "revision": "08e178d48790749d25932bbc082711ddcfdfbc4f"}


def load_model(device="cpu", compute_type="int8"):
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download
    return WhisperModel(snapshot_download(MODEL["repo"], revision=MODEL["revision"]),
                        device=device, compute_type=compute_type)


def transcribe_call(call_id, audio_by_speaker, variant, model, card_id=None):
    """Dialogue dict (schema: data/schemas/dialogue.schema.json) from {"HW": path, "CG": path}."""
    segments = []
    for speaker, path in audio_by_speaker.items():
        segs, _ = model.transcribe(str(path), language="bn", beam_size=5, temperature=0.0)
        segments += [(s.start, speaker, s.text.strip()) for s in segs if s.text.strip()]
    turns = []
    for start, speaker, text in sorted(segments):
        if turns and turns[-1]["speaker"] == speaker:
            turns[-1]["text"] += " " + text
        else:
            turns.append({"speaker": speaker, "text": text, "t": round(start, 2)})
    return {"id": call_id, "card_id": card_id, "variant": variant, "source": "roleplay", "noise": "asr",
            "deidentified": False, "deidentified_by": "not yet de-identified", "turns": turns,
            "generator": {"asr": MODEL}}
