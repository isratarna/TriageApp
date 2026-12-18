"""T24 (3), issue #19: training calls as the offline recogniser would write them. Generated calls only, never a real call.

Each turn of a sampled generated call -> speech (indic-tiny-tts-bengali, CC-BY-4.0, its female and male voices) -> 16 kHz ->
the recogniser behind the dataset repo's work/local_asr (kazalbrur conformer, int8) -> the turn's new text. Labels stay.

Laptop:  python experiments/asr_tts.py sample <folder> <pool.jsonl> [...]   # SEED, N_CALLS; writes sample.jsonl for Kaggle
         python experiments/asr_tts.py kernel <folder> <user> <dataset with sample.jsonl> <SNR dB>[,...] [limit]   # private CPU kernel
         python experiments/asr_tts.py build <kernel output folder> <SNR dB> <out.jsonl> <manifest.json>   # checks, word error rate
Kaggle:  4 CPU workers, 1 thread each; writes asr-<SNR>.jsonl {"id", "turns": [text per turn]}. $0 and no GPU hours.

Left out: calls in Latin script (the voices read Bengali script). The health worker gets one voice and the caller the other,
drawn per call; the speed is drawn per speaker from 0.9 to 1.25. Clean synthetic speech is far easier than the real calls
(word error rate 0.145 against about 0.40), so each turn goes through a phone-and-studio channel: 300-3,400 Hz for the caller,
80-7,000 Hz for the health worker, and other synthetic voices talking behind at the given signal-to-noise ratio (+-5 dB per call,
10 dB cleaner for the health worker). The SNR is the one whose pilot error rate is nearest the real one. "clean" = no channel.
"""
import glob
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
import unicodedata

SEED, N_CALLS, SR = 19, 2000, 16000
TTS = ("sulabhkatiyar/indic-tiny-tts-bengali", "7e1ca2947179f676e964de3dc9ff484c6948f71a")
ASR = "kazalbrur/bangla-asr-conformer-120m-dialects b6c23d330a6b1cf8ff08af9f875298f9b485bff9, int8 ONNX (t24_recognisers.py current)"


def lines(p):
    return [json.loads(x) for x in open(p, encoding="utf-8").read().split("\n") if x]


def words(s):
    s = unicodedata.normalize("NFC", s or "").replace("\u200c", "").replace("\u200d", "")
    return re.findall(r"[\w\u0980-\u09ff]+", s.lower())


def edits(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def sample(folder, *pools):
    calls = {}
    for p in pools:
        for c in lines(p):
            assert c["id"] not in calls and c["id"].startswith(("gen-", "twin-")), c["id"]  # generated calls only
            calls[c["id"]] = {**c, "pool": os.path.basename(p)}
    ok = sorted(i for i, c in calls.items() if not c["variant"].startswith("Banglish"))
    pick = sorted(random.Random(SEED).sample(ok, min(N_CALLS, len(ok))))
    os.makedirs(folder, exist_ok=True)
    with open(f"{folder}/sample.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(calls[i], ensure_ascii=False) + "\n" for i in pick)
    print(f"{len(pick)} of {len(ok)} Bengali-script calls ({len(calls)} in all) -> {folder}/sample.jsonl")


def kernel(folder, user, dataset, snrs, limit="0"):
    os.makedirs(folder, exist_ok=True)
    src = open(__file__, encoding="utf-8").read()
    with open(f"{folder}/run.py", "w", encoding="utf-8") as f:  # Kaggle runs a script as a notebook, without __file__
        f.write(f"import subprocess, sys\nopen('/tmp/asr_tts.py', 'w', encoding='utf-8').write({src!r})\n"
                f"subprocess.run([sys.executable, '/tmp/asr_tts.py', 'run', {snrs!r}, {limit!r}], check=True)\n")
    name = "t24-asr-tts" + ("-pilot" if int(limit) else "")
    json.dump({"id": f"{user}/{name}", "title": name, "code_file": "run.py", "language": "python", "kernel_type": "script",
               "is_private": True, "enable_gpu": False, "enable_internet": True, "dataset_sources": [f"{user}/{dataset}"],
               "kernel_sources": [f"{user}/t24-current-recogniser"]}, open(f"{folder}/kernel-metadata.json", "w"), indent=1)


def find(name):
    return sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))[0]


def voices(call_id):
    r = random.Random(f"{SEED}:{call_id}")
    v = r.sample(["female", "male"], 2)
    return {s: (v[k], round(r.uniform(0.9, 1.25), 3)) for k, s in enumerate(("HW", "CG"))}


def channel(wav, caller, snr, behind, rng):
    """Background voices at `snr` dB, then the band of a phone (caller) or a broadcast (health worker)."""
    import numpy as np
    if behind:
        x = sum(np.resize(np.roll(b, rng.randrange(len(b))), len(wav)) for b in behind)
        power = lambda v: float(np.mean(v * v)) + 1e-9
        wav = wav + x * (power(wav) / power(x) / 10 ** (snr / 10)) ** 0.5
    f = np.fft.rfft(wav)
    hz = np.fft.rfftfreq(len(wav), 1 / SR)
    f[(hz < (300 if caller else 80)) | (hz > (3400 if caller else 7000))] = 0
    wav = np.fft.irfft(f, len(wav)).astype(np.float32)
    return wav / max(1.0, float(np.abs(wav).max()))


def worker(k, n, snrs, limit):
    from huggingface_hub import snapshot_download
    import numpy as np
    import sherpa_onnx
    import torch
    import torchaudio
    torch.set_num_threads(1)
    home = snapshot_download(TTS[0], revision=TTS[1], ignore_patterns=["onnx/*"])
    sys.path.insert(0, home)
    from indic_tiny_tts import TinyTTS
    tts = TinyTTS.from_pretrained(home, device="cpu", threads=1)
    rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(model=find("model.int8.onnx"), tokens=find("tokens.txt"), num_threads=1,
                                                      decoding_method="greedy_search")

    def hear(wav):
        pieces = []
        for a in range(0, len(wav), 20 * SR):  # the recogniser never gets more than 20 s at once, as on real calls
            st = rec.create_stream()
            st.accept_waveform(SR, wav[a:a + 20 * SR])
            rec.decode_stream(st)
            pieces.append(st.result.text.strip())
        return " ".join(p for p in pieces if p)
    audio, t0, recent = 0.0, time.time(), []  # recent: turns of earlier calls, the voices behind this one
    files = {s: open(f"/kaggle/working/part{k}-{s}.jsonl", "w", encoding="utf-8") for s in snrs.split(",")}
    calls = lines(find("sample.jsonl"))
    for c in (random.Random(SEED).sample(calls, limit) if limit else calls)[k::n]:
        voice, texts, said = voices(c["id"]), {s: [] for s in files}, []
        rng = random.Random(f"{SEED}:channel:{c['id']}")
        off, behind = rng.uniform(-5, 5), rng.sample(recent, min(3, len(recent)))
        for j, t in enumerate(c["turns"]):
            v, speed = voice[t["speaker"]]
            seed = int(hashlib.sha256(f"{c['id']}:{j}".encode()).hexdigest()[:8], 16)
            try:
                wav = tts.synthesize(t["text"], voice=v, speed=speed, seed=seed)
            except Exception as e:  # text the voice cannot read: an empty turn, counted in build
                print(c["id"], j, type(e).__name__, str(e)[:100], flush=True)
                wav = np.zeros(0, np.float32)
            if not len(wav):
                [x.append("") for x in texts.values()]
                continue
            wav = torchaudio.functional.resample(torch.from_numpy(wav), tts.sample_rate, SR).numpy()
            audio += len(wav) / SR
            said.append(wav)
            cg, start = t["speaker"] == "CG", rng.random()
            for s, x in texts.items():  # the same background at every level, so the levels differ only in loudness
                x.append(hear(wav if s == "clean" else channel(wav, cg, float(s) + off + (0 if cg else 10), behind, random.Random(start))))
        recent = (recent + sorted(said, key=len)[-2:])[-30:]
        for s, f in files.items():
            f.write(json.dumps({"id": c["id"], "turns": texts[s]}, ensure_ascii=False) + "\n")
            f.flush()
    print(f"worker {k}: {audio / 3600:.2f} h of speech in {(time.time() - t0) / 3600:.2f} h", flush=True)


def run(snrs, limit):
    subprocess.run("pip install -q sherpa-onnx", shell=True, check=True)
    ps = [subprocess.Popen([sys.executable, __file__, "worker", str(k), "4", snrs, str(limit)],
                           env={**os.environ, "OMP_NUM_THREADS": "1"}) for k in range(4)]
    assert not any([p.wait() for p in ps])
    for s in snrs.split(","):
        with open(f"/kaggle/working/asr-{s}.jsonl", "w", encoding="utf-8") as f:
            for k in range(4):
                f.write(open(f"/kaggle/working/part{k}-{s}.jsonl", encoding="utf-8").read())
                os.remove(f"/kaggle/working/part{k}-{s}.jsonl")


def build(src, snr, out, manifest):
    import numpy as np
    calls = {c["id"]: c for c in lines(f"{src}/sample.jsonl")}
    heard = {r["id"]: r["turns"] for r in lines(f"{src}/asr-{snr}.jsonl")}
    rows, e, empty = [], [], 0
    for i in sorted(heard):
        c, t = calls[i], heard[i]
        assert len(t) == len(c["turns"])
        a = words(" ".join(x["text"] for x in c["turns"]))
        e.append((edits(a, words(" ".join(t))), len(a)))
        empty += sum(not x for x in t)
        rows.append({**{k: v for k, v in c.items() if k not in ("gen", "pool", "judge")}, "id": f"{i}~t0", "source": i,
                     "structures": [*c["structures"], "asrtts"],
                     "turns": [{**x, "text": y} for x, y in zip(c["turns"], t)]})  # turn numbers in `statements` stay valid
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    e = np.array(e)
    draw = e[np.random.default_rng(0).integers(0, len(e), (2000, len(e)))].sum(1)
    lo, hi = np.percentile(draw[:, 0] / draw[:, 1], [2.5, 97.5])
    m = {"file": os.path.basename(out), "sha256": hashlib.sha256(open(out, "rb").read()).hexdigest(), "calls": len(rows),
         "split": {s: sum(r["split"] == s for r in rows) for s in ("train", "dev")}, "words": int(e[:, 1].sum()),
         "word_error_rate": round(float(e[:, 0].sum() / e[:, 1].sum()), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)],
         "turns": sum(len(r["turns"]) for r in rows), "empty_turns": empty, "sample_seed": SEED, "snr_db": snr,
         "sources": {p: sum(calls[r["source"]]["pool"] == p for r in rows) for p in sorted({c["pool"] for c in calls.values()})},
         "speech": " ".join(TTS) + ", CC-BY-4.0", "recogniser": ASR, "script": "experiments/asr_tts.py"}
    json.dump(m, open(manifest, "w", encoding="utf-8"), indent=1)
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    cmd, args = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    if cmd == "worker":
        worker(int(args[0]), int(args[1]), args[2], int(args[3]))
    elif cmd == "run":
        run(args[0], int(args[1]))
    elif cmd in ("sample", "kernel", "build"):
        globals()[cmd](*args)
    else:  # self-check
        assert edits("a b c".split(), "a x c d".split()) == 2 and words("অনেক জ্বর।") == ["অনেক", "জ্বর"]
        assert voices("x") == voices("x") and {voices("x")[s][0] for s in ("HW", "CG")} == {"female", "male"}
        import numpy as np
        t = np.arange(SR) / SR
        tone = lambda hz: np.sin(2 * np.pi * hz * t).astype(np.float32)
        assert np.abs(channel(tone(5000), True, 10, [], random.Random(0))).max() < 1e-3  # above the phone band
        mixed = channel(tone(1000), True, 10, [tone(2000)], random.Random(0)) * 1.0
        f = np.abs(np.fft.rfft(mixed))
        assert abs(20 * np.log10(f[1000] / f[2000]) - 10) < 0.1  # the asked signal-to-noise ratio
        print("ok")
