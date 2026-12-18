"""T24 (issue #18, gate G1b): transcribe the dev calls with other open Bangla speech recognisers on Kaggle's 2x T4.

Laptop, from the main clone (data/real/calls.jsonl, TRIAGE_DATASET_REPO):
  python experiments/t24_recognisers.py pack <folder>   # <folder>/audio.zip with the 240 dev calls, never a test call
  python experiments/t24_recognisers.py pack <folder> data/real/test-calls.jsonl   # #14 only (A's gate G5 answer 3):
      the 114 test calls of B's final read, for a dataset and kernels named t24-test-*, deleted after the read
  python experiments/t24_recognisers.py kernel <folder> <user> new[:<model>[,...]]|current <dataset> [...]   # <folder>: a private kernel
      with these private datasets of <user> attached (audio, model files); then: kaggle kernels push -p <folder>
Kaggle, "current" (CPU): the current recogniser is published only as a NeMo file, so this converts it to the int8 ONNX file
that build_dataset.py ran, saves it, and transcribes the dev calls with it, to check it against the saved work/local_asr.
Kaggle, "new" (GPU): transcribes every model in MODELS whose files are attached or openly downloadable, separates the
speakers, and writes one <model>.zip and <model>-spk.zip of <call id>.json files ({"segments": [[time, text(, speaker)]]},
the format of the dataset repo's work/local_asr) plus log.json (seconds, versions).

Every model gets the same utterances: Silero voice detection with the settings of the current recogniser (build_dataset.py
local_asr: 0.3 s silence, 20 s at most). Greedy decoding, language fixed to Bangla, no prompt or word list.
Speakers: pyannote community-1 on the whole call; an utterance belongs to the speaker who overlaps it most. The health
worker (HW) is the speaker with the highest share of question words; everyone else is CG.
"""
import csv
import glob
import io
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from collections import Counter

SR = 16000
MODELS = {  # name -> (Hugging Face id or None for an attached dataset folder, worker GPU)
    "whisper-large-v3": ("openai/whisper-large-v3", 0),
    "whisper-medium-bn": ("OmiKhan/bangla-asr-whisper-medium", 1),
    "indic-conformer": (None, 1),
    "indic-transcribe": (None, 0),
}
QUESTION = {"কি", "কী", "কেন", "কবে", "কখন", "কোথায়", "কত", "কতো", "কতদিন", "কয়", "কয়দিন", "কেমন", "কোন", "নাকি"}


def words(s):
    import unicodedata
    return re.findall(r"[\wঀ-৿]+", unicodedata.normalize("NFC", s))


def tag(utts, texts, turns):
    """[[time, text, HW|CG]] of one call. utts: [(start, end)] s; turns: [(start, end, speaker)] from the diariser."""
    import unicodedata
    q = {unicodedata.normalize("NFC", w) for w in QUESTION}
    who = []
    for a, b in utts:
        part = Counter()
        for s, e, p in turns:
            part[p] += max(0.0, min(b, e) - max(a, s))
        best = part.most_common(1)
        who.append(best[0][0] if best and best[0][1] > 0 else None)
    n, asked = Counter(), Counter()
    for p, t in zip(who, texts):
        w = words(t)
        n[p] += len(w)
        asked[p] += sum(x in q for x in w)
    named = [p for p in n if p is not None and n[p]]
    hw = max(named, key=lambda p: (asked[p] / n[p], str(p))) if len(named) > 1 else None
    return [[hms(a), t, "HW" if p is not None and p == hw else "CG"] for (a, _), t, p in zip(utts, texts, who) if t]


def hms(s):
    return f"{int(s) // 3600}:{int(s) // 60 % 60:02}:{int(s) % 60:02}"


def pack(folder, test_list=""):
    calls = [json.loads(x) for x in open(test_list or "data/real/calls.jsonl", encoding="utf-8") if x.strip()]
    want, n = (("test",), 114) if test_list else (("dev-A", "dev-B"), 240)
    dev = {c["id"] for c in calls if c["split"] in want}

    def show(path):
        return subprocess.run(["git", "-C", os.environ["TRIAGE_DATASET_REPO"], "show", f"origin/main:{path}"],
                              capture_output=True, check=True).stdout
    rows = [r for r in csv.DictReader(io.StringIO(show("calls/index.csv").decode("utf-8-sig"))) if r["call_id"] in dev]
    assert {r["call_id"] for r in rows} == dev and len(rows) == len(dev) == n
    os.makedirs(folder, exist_ok=True)
    if test_list:
        tree = set(subprocess.run(["git", "-C", os.environ["TRIAGE_DATASET_REPO"], "ls-tree", "-r", "--name-only", "origin/main",
                                   "calls"], capture_output=True, check=True, text=True).stdout.split("\n"))
        gone = [r["call_id"] for r in rows if "calls/" + r["audio_file"].removeprefix("calls/") not in tree]
        print("no audio in the dataset repo, left out:", gone)
        rows = [r for r in rows if r["call_id"] not in gone]
    with zipfile.ZipFile(f"{folder}/audio.zip", "w") as z:
        for r in rows:
            z.writestr(f"{r['call_id']}.mp3", show("calls/" + r["audio_file"].removeprefix("calls/")))
    print(f"{len(rows)} {want[-1]} calls -> {folder}/audio.zip, {os.path.getsize(folder + '/audio.zip') / 1e6:.0f} MB")


def kernel(folder, user, mode, *datasets):
    """Kaggle runs a script kernel as a notebook, without __file__; the workers need a file, so the kernel writes one."""
    os.makedirs(folder, exist_ok=True)
    src = open(__file__, encoding="utf-8").read()
    with open(f"{folder}/run.py", "w", encoding="utf-8") as f:
        f.write(f"import subprocess, sys\nopen('/tmp/t24.py', 'w', encoding='utf-8').write({src!r})\n"
                f"subprocess.run([sys.executable, '/tmp/t24.py', {mode!r}], check=True)\n")
    gpu = mode.startswith("new")
    name = "t24-recognisers" if gpu else "t24-current-recogniser"
    if "t24-test-audio" in datasets:  # #14: own kernels, so deleting them leaves #18's outputs alone
        name = name.replace("t24-", "t24-test-")
    meta = {"id": f"{user}/{name}", "title": name, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
            **({"machine_shape": "NvidiaTeslaT4"} if gpu else {}), "dataset_sources": [f"{user}/{d}" for d in datasets]}
    json.dump(meta, open(f"{folder}/kernel-metadata.json", "w"), indent=1)


# ---------------------------------------------------------------- Kaggle

def find(pattern):
    got = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return got[0] if got else None


def utterances(wav):
    import sherpa_onnx
    c = sherpa_onnx.VadModelConfig()
    c.silero_vad.model = find("silero_vad.onnx")
    c.silero_vad.min_silence_duration, c.silero_vad.max_speech_duration = 0.3, 20
    c.sample_rate = SR
    vad = sherpa_onnx.VoiceActivityDetector(c, buffer_size_in_seconds=len(wav) / SR + 10)
    for i in range(0, len(wav), c.silero_vad.window_size):
        vad.accept_waveform(wav[i:i + c.silero_vad.window_size])
    vad.flush()
    out = []
    while not vad.empty():
        out.append((vad.front.start, vad.front.start + len(vad.front.samples)))
        vad.pop()
    return out


def whisper(repo):
    import torch
    from transformers import AutoProcessor, WhisperForConditionalGeneration
    proc = AutoProcessor.from_pretrained(repo)  # the model's own files: the Bangla fine-tune has its own tokenizer
    m = WhisperForConditionalGeneration.from_pretrained(repo, dtype=torch.float16).to("cuda").eval()

    def run(clips):
        out = []
        for k in range(0, len(clips), 16):
            x = proc(clips[k:k + 16], sampling_rate=SR, return_tensors="pt").input_features.to("cuda", torch.float16)
            with torch.inference_mode():
                ids = m.generate(x, language="bn", task="transcribe", max_new_tokens=440, do_sample=False, num_beams=1)
            out += proc.batch_decode(ids, skip_special_tokens=True)
        return out
    return run


def indic_conformer(_):
    """The repo's own code; only its list of 22 language heads is cut to Bangla, the one that was downloaded."""
    import onnxruntime as ort
    import torch
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    home = os.path.dirname(find("indic-conformer*/**/model_onnx.py") or find("model_onnx.py"))
    src = open(f"{home}/model_onnx.py", encoding="utf-8").read()
    src, n = re.subn(r"for z in \[[^\]]+\]", "for z in ['bn']", src)
    assert n == 1
    ns = {"__name__": "indic_conformer"}
    exec(compile(src, "model_onnx.py", "exec"), ns)
    cfg = {k: v for k, v in json.load(open(f"{home}/config.json")).items() if k != "auto_map"}
    m = ns["IndicASRModel"](ns["IndicASRConfig"](ts_folder=home, **cfg))
    print("indic-conformer encoder runs on", m.models["encoder"].get_providers(), flush=True)
    return lambda clips: [m(torch.from_numpy(c.copy())[None], "bn", "rnnt") for c in clips]


def indic_transcribe(_):
    import torch
    home = os.path.dirname(find("indic_transcribe.py"))
    sys.path.insert(0, home)
    from indic_transcribe import IndicTranscribe
    from long_form import transcribe_long  # its authors' own cut for clips over 30 s, which the model refuses or repeats on
    m = IndicTranscribe.from_pretrained(home, device="cuda", dtype=torch.float32)  # a T4 has no native bf16
    return lambda clips: [transcribe_long(m, c.copy(), lang="bn") if len(c) > 30 * SR else m(c.copy(), lang="bn") for c in clips]


def load_audio():
    import numpy as np
    src = find("audio.zip")
    if src:
        zipfile.ZipFile(src).extractall("/tmp/audio")
    files = glob.glob("/tmp/audio/*.mp3") or glob.glob("/kaggle/input/**/*.mp3", recursive=True)
    pcm = {}
    for f in sorted(files):
        raw = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", f, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                             capture_output=True, check=True).stdout
        pcm[os.path.basename(f)[:-4]] = np.frombuffer(raw, np.float32)
    return pcm


def worker(gpu, only=""):
    import torch
    pcm = load_audio()
    utts = json.load(open("/tmp/utts.json"))
    load = {"whisper-large-v3": whisper, "whisper-medium-bn": whisper, "indic-conformer": indic_conformer, "indic-transcribe": indic_transcribe}
    need = {"indic-conformer": "model_onnx.py", "indic-transcribe": "indic_transcribe.py"}
    for name, (repo, g) in MODELS.items():
        if g != gpu or (only and name not in only.split(",")) or (name in need and not find(need[name])):
            continue
        try:
            t0 = time.time()
            run = load[name](repo)
            t1, out = time.time(), {}
            for i, wav in pcm.items():
                out[i] = [t.strip() for t in run([wav[a:b] for a, b in utts[i]])] if utts[i] else []
            json.dump({"texts": out, "load_s": t1 - t0, "decode_s": time.time() - t1}, open(f"/tmp/out-{name}.json", "w"))
            print(name, "done", round(time.time() - t1), "s", flush=True)
            del run
            torch.cuda.empty_cache()
        except Exception as e:  # one broken model must not lose the others
            import traceback
            traceback.print_exc()
            print(f"MODEL FAILED: {name}: {e}", flush=True)
    if gpu == 1 and find("plda/**"):
        from pyannote.audio import Pipeline
        home = os.path.dirname(find("speaker-diarization*/**/config.yaml") or find("config.yaml"))
        pipe, t0, turns = Pipeline.from_pretrained(home).to(torch.device("cuda")), time.time(), {}
        for i, wav in pcm.items():
            d = pipe({"waveform": torch.from_numpy(wav.copy())[None], "sample_rate": SR})
            turns[i] = [(t.start, t.end, s) for t, s in d.speaker_diarization]
        json.dump({"turns": turns, "decode_s": time.time() - t0}, open("/tmp/turns.json", "w"))


def sh(c):
    print("+", c, flush=True)
    subprocess.run(c, shell=True, check=True)


def export_current():
    """Conversion steps of sherpa-onnx's scripts/nemo (export-onnx-ctc-non-streaming.py), for a plain CTC Conformer."""
    import nemo.collections.asr as nemo_asr
    import onnx
    import torch
    from huggingface_hub import hf_hub_download
    from onnxruntime.quantization import QuantType, quantize_dynamic
    m = nemo_asr.models.ASRModel.restore_from(hf_hub_download(
        "kazalbrur/bangla-asr-conformer-120m-dialects", "bangla-stt-conformer-120m-dialects.nemo",
        revision="b6c23d330a6b1cf8ff08af9f875298f9b485bff9"), map_location="cpu").eval()
    vocab = list(m.decoder.vocabulary)
    with open("/kaggle/working/tokens.txt", "w", encoding="utf-8") as f:
        f.write("".join(f"{s} {i}\n" for i, s in enumerate([*vocab, "<blk>"])))
    with torch.no_grad():
        m.export("/tmp/model.onnx")
    norm = m.cfg.preprocessor.normalize
    o = onnx.load("/tmp/model.onnx")
    del o.metadata_props[:]
    for k, v in {"vocab_size": len(vocab), "normalize_type": "" if norm == "NA" else norm, "subsampling_factor": 4,
                 "model_type": "EncDecCTCModelBPE", "version": "1", "model_author": "NeMo"}.items():
        o.metadata_props.add(key=k, value=str(v))
    onnx.save(o, "/tmp/model.onnx")
    quantize_dynamic(model_input="/tmp/model.onnx", model_output="/kaggle/working/model.int8.onnx", weight_type=QuantType.QUInt8)


def current():
    """The export needs NeMo; the decoding only sherpa-onnx, so a problem there does not lose the converted file."""
    sh('pip install -q "nemo_toolkit[asr]" onnx onnxruntime')
    sh(f"{sys.executable} {__file__} export")
    sh("pip install -q sherpa-onnx")
    import sherpa_onnx
    rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model="/kaggle/working/model.int8.onnx", tokens="/kaggle/working/tokens.txt", num_threads=4, decoding_method="greedy_search")
    t0, pcm = time.time(), load_audio()
    with zipfile.ZipFile("/kaggle/working/current.zip", "w") as z:
        for i, wav in pcm.items():
            segs = []
            for a, b in utterances(wav):
                st = rec.create_stream()
                st.accept_waveform(SR, wav[a:b])
                rec.decode_stream(st)
                if st.result.text.strip():
                    segs.append([hms(a / SR), st.result.text.strip()])
            z.writestr(f"{i}.json", json.dumps({"segments": segs}, ensure_ascii=False))
    print(len(pcm), "calls,", sum(map(len, pcm.values())) / SR, "s of audio in", time.time() - t0, "s on the CPU")


def main(only=""):
    sh('pip install -q sherpa-onnx "onnxruntime-gpu[cuda,cudnn]" pyannote.audio sentencepiece')
    pcm = load_audio()
    assert len(pcm) in (240, 112), len(pcm)  # dev, or the 112 test calls of #14 that have audio
    utts = {i: utterances(w) for i, w in pcm.items()}
    json.dump(utts, open("/tmp/utts.json", "w"))
    log = {"calls": len(pcm), "audio_s": sum(map(len, pcm.values())) / SR, "utterances": sum(map(len, utts.values())),
           "speech_s": sum(b - a for u in utts.values() for a, b in u) / SR}
    print(log, flush=True)
    del pcm
    ps = [subprocess.Popen([sys.executable, __file__, "worker", str(g), only],
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}) for g in (0, 1)]
    for p in ps:
        p.wait()
    turns = json.load(open("/tmp/turns.json")) if os.path.exists("/tmp/turns.json") else None
    if turns:
        log["diarise_s"] = turns["decode_s"]
        log["speakers"] = Counter(len({s for *_, s in t}) for t in turns["turns"].values())
    json.dump({"utts": utts, "turns": turns and turns["turns"]}, open("/kaggle/working/segments.json", "w"))
    for name in MODELS:
        if not os.path.exists(f"/tmp/out-{name}.json"):
            continue
        o = json.load(open(f"/tmp/out-{name}.json"))
        log[name] = {"load_s": o["load_s"], "decode_s": o["decode_s"]}
        with zipfile.ZipFile(f"/kaggle/working/{name}.zip", "w") as z, zipfile.ZipFile(f"/kaggle/working/{name}-spk.zip", "w") as zs:
            for i, texts in o["texts"].items():
                sec = [(a / SR, b / SR) for a, b in utts[i]]
                z.writestr(f"{i}.json", json.dumps({"segments": [[hms(a), t] for (a, _), t in zip(sec, texts) if t]}, ensure_ascii=False))
                if turns:
                    zs.writestr(f"{i}.json", json.dumps({"segments": tag(sec, texts, turns["turns"][i])}, ensure_ascii=False))
    log["versions"] = subprocess.run("pip list 2>/dev/null | grep -iE '^(torch|transformers|onnxruntime|pyannote|sherpa)'",
                                     shell=True, capture_output=True, text=True).stdout.split("\n")
    json.dump(log, open("/kaggle/working/log.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["pack"]:
        pack(*sys.argv[2:4])
    elif sys.argv[1:2] == ["kernel"]:
        kernel(*sys.argv[2:])
    elif sys.argv[1:2] == ["worker"]:
        worker(int(sys.argv[2]), *sys.argv[3:])
    elif sys.argv[1:2] == ["export"]:
        export_current()
    elif sys.argv[1:] == ["current"]:
        current()
    elif sys.argv[1:] and sys.argv[1].split(":")[0] == "new":
        main(sys.argv[1].partition(":")[2])
    else:  # self-check of the speaker rule
        got = tag([(0, 2), (2, 5), (5, 6)], ["কত দিন জ্বর", "তিন দিন হলো", "কাশি আছে কি"], [(0, 2, "A"), (2, 5, "B"), (5, 6, "A")])
        assert [s for *_, s in got] == ["HW", "CG", "HW"], got
        assert [s for *_, s in tag([(0, 1)], ["কি"], [])] == ["CG"]
        print("ok")
