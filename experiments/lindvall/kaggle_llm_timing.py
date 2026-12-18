"""Kaggle kernel (2x T4, internet on): latency of the two small open LLMs whose ACCURACY the Lindvall-lab benchmark
already publishes (Llama 3.1 8B and Llama 3.2 3B Instruct), self-hosted, on the shared 100+100-excerpt timing sample,
one excerpt at a time, greedy, with the benchmark's system messages. Weights: unsloth's ungated copies of Meta's
instruct checkpoints, fp16 (the 8B is split over the two T4s with device_map="auto"). Accuracy here is only a
sanity check; the published answers are what get scored. Output: /kaggle/working/llm_timing.jsonl, versions.json.
"""
import hashlib
import json
import time
import urllib.request

import pandas as pd
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

COMMIT = "da56adf95481361f1a289b8292cd6755c0067bce"
RAW = f"https://raw.githubusercontent.com/lindvalllab/symptom-extraction-demo/{COMMIT}/data/"
SYMPTOMS = ["anxiety", "concentration problems", "constipation", "cough", "diarrhea", "fatigue", "fever", "headache",
            "nausea", "numbness and tingling", "pain", "poor appetite", "rash", "shortness of breath",
            "trouble drinking fluids", "vomiting", "other"]
STATUS_SYSTEM = "Are any medical symptoms mentioned in the transcript"
DETAIL_SYSTEM = ("For each symptom in symptom list return True if present and False if absent from the transcript. "
                 "All symptoms required. Symptom list: " + ", ".join(f"'{s}'" for s in SYMPTOMS))
MODELS = {"llama-3.2-3b": "unsloth/Llama-3.2-3B-Instruct", "llama-3.1-8b": "unsloth/Meta-Llama-3.1-8B-Instruct"}
W = "/kaggle/working"


def timing_sample(texts, n=100):
    return sorted(range(len(texts)), key=lambda i: hashlib.sha256(texts[i].encode()).hexdigest())[:n]


def system(task):
    keys = ["status"] if task == "status" else [s.title().replace(" ", "_") for s in SYMPTOMS]
    return ((STATUS_SYSTEM if task == "status" else DETAIL_SYSTEM)
            + "\nAnswer with a JSON object only, with these boolean keys: " + ", ".join(keys))


data = {}
for task in ("status", "detail"):
    urllib.request.urlretrieve(RAW + f"{task}_data.csv", f"{W}/{task}.csv")
    texts = pd.read_csv(f"{W}/{task}.csv")["text"].astype(str).tolist()
    data[task] = [(i, texts[i]) for i in timing_sample(texts)]

json.dump({"transformers": transformers.__version__, "torch": torch.__version__,
           "gpus": [torch.cuda.get_device_name(k) for k in range(torch.cuda.device_count())], "models": MODELS},
          open(f"{W}/versions.json", "w"), indent=1)
out = open(f"{W}/llm_timing.jsonl", "w")
for name, repo in MODELS.items():
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float16, device_map="auto")
    model.eval()
    for task, items in data.items():
        for n, (i, text) in enumerate(items):
            msgs = [{"role": "system", "content": system(task)}, {"role": "user", "content": text}]
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                          return_dict=True).to(model.device)  # a dict in transformers 5
            ids = enc["input_ids"]
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=300, do_sample=False, pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize(); ms = (time.perf_counter() - t0) * 1000
            reply = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
            out.write(json.dumps({"model": name, "task": task, "i": i, "ms": ms, "warmup": n == 0,  # CUDA warm-up
                                  "input_tokens": ids.shape[1], "output_tokens": gen.shape[1] - ids.shape[1],
                                  "reply": reply}) + "\n")
            out.flush()
        print(name, task, "done", flush=True)
    del model
    torch.cuda.empty_cache()
print("ALL DONE", flush=True)
