"""Kaggle kernel (GPU T4, internet on): rule-based, TF-IDF + logistic regression and fine-tuned Bio_ClinicalBERT on the
Lindvall-lab symptom-detection benchmark, 5-fold cross-validation grouped by interview (GroupKFold on `source`), so no
interview is in both training and test. Out-of-fold predictions for every excerpt + latency on the shared 100-excerpt
timing sample. Settings fixed before running (library defaults / standard BERT fine-tuning values), no tuning.
Outputs (/kaggle/working): preds-<method>-<task>.csv, folds-<task>.csv, timing.json, versions.json.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "medspacy"], check=True)  # version logged in versions.json

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

COMMIT = "da56adf95481361f1a289b8292cd6755c0067bce"
RAW = f"https://raw.githubusercontent.com/lindvalllab/symptom-extraction-demo/{COMMIT}/data/"
SYMPTOMS = ["anxiety", "concentration problems", "constipation", "cough", "diarrhea", "fatigue", "fever", "headache",
            "nausea", "numbness and tingling", "pain", "poor appetite", "rash", "shortness of breath",
            "trouble drinking fluids", "vomiting", "other"]
W = "/kaggle/working"


def key(s):
    return s.strip().lower().replace(" ", "_").replace("-", "_")


def load(task):
    path = f"{W}/{task}_data.csv"
    urllib.request.urlretrieve(RAW + f"{task}_data.csv", path)
    df = pd.read_csv(path)
    if task == "status":
        y = (df["label"] == "Positive").astype(int).to_numpy()[:, None]
        names = ["status"]
    else:
        sets = df["label"].map(lambda s: {key(x) for x in str(s).split(";")})
        names = [key(s) for s in SYMPTOMS]
        y = np.array([[int(n in st) for n in names] for st in sets])
    return df, y, names


def timing_sample(texts, n=100):
    return sorted(range(len(texts)), key=lambda i: hashlib.sha256(texts[i].encode()).hexdigest())[:n]


# ---------- rule-based: medspaCy target matching + ConText ----------
# Word list written once from the 16 symptom names and common lay / clinical synonyms, before seeing any result.
# "x*" = any token starting with x; otherwise a literal (lower-cased) phrase.
LEXICON = {
    "anxiety": ["anxi*", "nervous", "worried", "worry", "worrying", "panic*", "stressed", "stress"],
    "concentration problems": ["concentrat*", "focus", "focusing", "brain fog", "foggy", "confused", "confusion",
                               "forgetful", "forgetting things"],
    "constipation": ["constipat*", "hard stool", "hard stools", "trouble passing stool"],
    "cough": ["cough*"],
    "diarrhea": ["diarrh*", "loose stool", "loose stools", "watery stool", "watery stools", "runny stool"],
    "fatigue": ["fatigue*", "tired*", "exhaust*", "low energy", "no energy", "letharg*", "weak", "weakness", "drained"],
    "fever": ["fever*", "feverish", "febrile", "temperature", "temperatures"],
    "headache": ["headache*", "head ache", "migraine*", "head hurts", "head pain"],
    "nausea": ["nause*", "queasy", "sick to my stomach"],
    "numbness and tingling": ["numb", "numbness", "tingl*", "pins and needles"],
    "pain": ["pain*", "ache", "aches", "aching", "achy", "hurt", "hurts", "hurting", "sore", "soreness", "tender",
             "discomfort", "cramp*", "stabbing", "throbbing"],
    "poor appetite": ["appetite", "not hungry", "not eating", "eating less", "can't eat", "cannot eat"],
    "rash": ["rash*", "hives", "red spots", "red patches", "blotch*"],
    "shortness of breath": ["short of breath", "shortness of breath", "breathless*", "out of breath",
                            "trouble breathing", "difficulty breathing", "hard to breathe", "can't breathe",
                            "winded", "dyspn*", "sob"],
    "trouble drinking fluids": ["trouble drinking", "can't drink", "cannot drink", "not drinking", "unable to drink",
                                "can't keep fluids", "can't keep water"],
    "vomiting": ["vomit*", "throwing up", "threw up", "throw up", "puking", "puked"],
    "other": ["sore throat", "runny nose", "stuffy nose", "congest*", "sneez*", "wheez*", "chills", "shiver*",
              "sweats", "sweating", "night sweats", "dizz*", "lightheaded", "light-headed", "sputum", "phlegm",
              "mucus", "itch*", "swelling", "swollen", "weight loss", "lost weight", "palpitation*",
              "chest tightness", "tightness", "bleeding", "blood", "insomnia", "can't sleep", "trouble sleeping",
              "stiff", "stiffness", "loss of smell", "loss of taste", "blurry vision", "blurred vision", "faint*",
              "dehydrat*", "bloat*", "heartburn", "indigestion", "runny", "snoring", "jaundice", "lump", "lumps"],
}


def build_rules():
    import medspacy
    from medspacy.ner import TargetRule
    nlp = medspacy.load()
    rules = []
    for s, words in LEXICON.items():
        for w in words:
            if w.endswith("*"):
                rules.append(TargetRule(w[:-1], key(s), pattern=[{"LOWER": {"REGEX": "^" + w[:-1]}}]))
            else:
                rules.append(TargetRule(w, key(s), pattern=[{"LOWER": t} for t in w.split()]))
    nlp.get_pipe("medspacy_target_matcher").add(rules)
    return nlp, medspacy.__version__


def rule_predict(nlp, text, names, context):
    found = set()
    for ent in nlp(text).ents:
        if context and (ent._.is_negated or ent._.is_hypothetical or ent._.is_family):
            continue
        found.add(ent.label_)
    if names == ["status"]:
        return [int(bool(found))]
    return [int(n in found) for n in names]


# ---------- TF-IDF + logistic regression ----------
def tfidf_fit(texts, y):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = vec.fit_transform(texts)
    models = []
    for j in range(y.shape[1]):
        models.append(LogisticRegression(max_iter=2000).fit(X, y[:, j]) if 0 < y[:, j].sum() < len(y) else
                      int(y[0, j]))  # a label with one class in this training fold: predict that class
    return vec, models


def tfidf_proba(vec, models, texts):
    X = vec.transform(texts)
    return np.column_stack([m.predict_proba(X)[:, 1] if not isinstance(m, int) else np.full(X.shape[0], float(m))
                            for m in models])


# ---------- Bio_ClinicalBERT, multi-label head ----------
BERT = "emilyalsentzer/Bio_ClinicalBERT"
EPOCHS, LR, BS, MAXLEN = 3, 2e-5, 16, 256


def bert_fit(texts, y, dev):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BERT)
    model = AutoModelForSequenceClassification.from_pretrained(
        BERT, num_labels=y.shape[1], problem_type="multi_label_classification").to(dev)
    enc = tok(list(texts), truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
    yt = torch.tensor(y, dtype=torch.float)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    steps = EPOCHS * ((len(texts) + BS - 1) // BS)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))
    g = torch.Generator().manual_seed(0)
    model.train()
    for _ in range(EPOCHS):
        for b in torch.randperm(len(texts), generator=g).split(BS):
            out = model(input_ids=enc["input_ids"][b].to(dev), attention_mask=enc["attention_mask"][b].to(dev),
                        labels=yt[b].to(dev))
            out.loss.backward()
            opt.step(); sched.step(); opt.zero_grad()
    model.eval()
    return tok, model


@torch.no_grad()
def bert_proba(tok, model, texts, dev, bs=64):
    out = []
    for k in range(0, len(texts), bs):
        enc = tok(list(texts[k:k + bs]), truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
        out.append(torch.sigmoid(model(**enc).logits).float().cpu().numpy())
    return np.vstack(out)


def ms_per_item(fn, items):
    times = []
    for it in items:
        t0 = time.perf_counter(); fn(it)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": float(np.median(times)), "p90_ms": float(np.percentile(times, 90)), "n": len(times)}


def save(name, task, df, names, P):
    pd.DataFrame(P, columns=names).assign(i=range(len(df))).to_csv(f"{W}/preds-{name}-{task}.csv", index=False)


def main():
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nlp, msv = build_rules()
    timing = {}
    import sklearn, transformers
    json.dump({"medspacy": msv, "sklearn": sklearn.__version__, "transformers": transformers.__version__,
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
               "cpu_count": os.cpu_count(), "commit": COMMIT, "bert": BERT,
               "bert_settings": {"epochs": EPOCHS, "lr": LR, "batch": BS, "max_len": MAXLEN}},
              open(f"{W}/versions.json", "w"), indent=1)
    for task in ("status", "detail"):
        df, y, names = load(task)
        texts = df["text"].astype(str).to_numpy()
        folds = list(GroupKFold(n_splits=5).split(texts, y, groups=df["source"]))
        pd.DataFrame({"i": np.concatenate([te for _, te in folds]),
                      "fold": np.concatenate([[k] * len(te) for k, (_, te) in enumerate(folds)])}
                     ).to_csv(f"{W}/folds-{task}.csv", index=False)
        sample = timing_sample(list(texts))

        for ctx in (False, True):
            P = np.array([rule_predict(nlp, t, names, ctx) for t in texts])
            name = "rules-context" if ctx else "rules"
            save(name, task, df, names, P)
            timing[f"{name}/{task}/cpu"] = ms_per_item(lambda t: rule_predict(nlp, t, names, ctx), texts[sample])
        print(task, "rules done", flush=True)

        P = np.zeros(y.shape)
        for k, (tr, te) in enumerate(folds):
            vec, models = tfidf_fit(texts[tr], y[tr])
            P[te] = tfidf_proba(vec, models, texts[te])
            if k == 0:
                timing[f"tfidf-lr/{task}/cpu"] = ms_per_item(lambda t: tfidf_proba(vec, models, [t]), texts[sample])
        save("tfidf-lr", task, df, names, P)
        print(task, "tfidf done", flush=True)

        P = np.zeros(y.shape)
        for k, (tr, te) in enumerate(folds):
            tok, model = bert_fit(texts[tr], y[tr], dev)
            P[te] = bert_proba(tok, model, texts[te], dev)
            print(task, "bert fold", k, flush=True)
            if k == 0:
                timing[f"clinicalbert/{task}/gpu"] = ms_per_item(lambda t: bert_proba(tok, model, [t], dev), texts[sample])
                cpu = model.to("cpu")
                torch.set_num_threads(os.cpu_count())
                timing[f"clinicalbert/{task}/cpu"] = ms_per_item(lambda t: bert_proba(tok, cpu, [t], "cpu"), texts[sample])
            del model, tok
            torch.cuda.empty_cache()
        save("clinicalbert", task, df, names, P)
        json.dump(timing, open(f"{W}/timing.json", "w"), indent=1)
    print("ALL DONE", flush=True)


def main_noisy():
    """Robustness run (docs/PLAN_V2.md, T4): the quarter subset under clean and each noisy condition found in the attached
    dataset (<cond>-<task>.csv: i, text, source, label). Rules as above; ClinicalBERT retrained per fold on the clean
    training interviews (same folds, settings and seed as main()), then reads the held-out subset rows in every condition."""
    import glob
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nlp, _ = build_rules()
    files = {os.path.basename(f)[:-4]: f for f in glob.glob("/kaggle/input/**/*-*.csv", recursive=True)}
    conds = sorted({n.rsplit("-", 1)[0] for n in files if n.endswith(("-status", "-detail"))})
    print("conditions:", conds, flush=True)
    for task in ("status", "detail"):
        df, y, names = load(task)
        texts = df["text"].astype(str).to_numpy()
        folds = list(GroupKFold(n_splits=5).split(texts, y, groups=df["source"]))
        noisy = {c: pd.read_csv(files[f"{c}-{task}"]) for c in conds}
        idx = noisy[conds[0]]["i"].to_numpy()
        variants = {"clean": texts[idx], **{c: noisy[c].set_index("i").loc[idx, "text"].astype(str).to_numpy() for c in conds}}
        for ctx in (False, True):
            for c, tx in variants.items():
                P = np.array([rule_predict(nlp, t, names, ctx) for t in tx])
                pd.DataFrame(P, columns=names).assign(i=idx).to_csv(
                    f"{W}/noisy-{'rules-context' if ctx else 'rules'}-{c}-{task}.csv", index=False)
        print(task, "rules done", flush=True)
        out = {c: np.full((len(idx), len(names)), np.nan) for c in variants}
        pos = {i: k for k, i in enumerate(idx)}
        for k, (tr, te) in enumerate(folds):
            rows = [pos[i] for i in te if i in pos]
            if not rows:
                continue
            tok, model = bert_fit(texts[tr], y[tr], dev)
            for c, tx in variants.items():
                out[c][rows] = bert_proba(tok, model, tx[rows], dev)
            print(task, "bert fold", k, len(rows), "subset rows", flush=True)
            del model, tok
            torch.cuda.empty_cache()
        for c, P in out.items():
            pd.DataFrame(P, columns=names).assign(i=idx).to_csv(f"{W}/noisy-clinicalbert-{c}-{task}.csv", index=False)
    print("ALL DONE", flush=True)


import glob as _glob  # noqa: E402
main_noisy() if _glob.glob("/kaggle/input/**/asr15-status.csv", recursive=True) else main()
