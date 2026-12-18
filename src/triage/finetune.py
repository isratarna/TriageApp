"""Fine-tune a Laya checkpoint for Bangla fever-rash finding reading:

    python -m triage finetune --base <laya checkpoint dir | hub id> --out models/laya-bn-ft
    python -m triage finetune --base tiny --out models/laya-tiny-bn      # CPU pipeline check

Method (follows Laya's own fine-tuning recipe, notebooks/laya_finetune_typed_decisions_mps.py in
the Laya repository, laya 0.3.x API: laya.common.build_model / build_sequence / proper_reward):
- Items. Synthetic labelled calls (synth.py) become typed questions in exactly the two formats
  the readers send at inference: the plain format (whole call or last-6 window, keys
  present/absent/not_discussed, prompts.yaml wording) and the smart format (focused state from
  SmartExtractor.plan, opaque keys A/B/C). Option order is randomized in both, so the model
  cannot learn a position. Quantity questions (choose the number phrase) are included.
- Loss. Cross-entropy (the log score, strictly proper) plus Laya's RLCD term: a Gaussian
  policy-gradient on logits rewarded by proper_reward (log + spherical score), as in the Laya
  recipe. --rl-weight 0 trains with cross-entropy only (an ablation).
- Selection and calibration. The epoch with the lowest dev NLL is kept; one temperature for
  choice questions is fitted on dev by LBFGS on NLL and written to rl_agent_config.json, which
  Laya applies at inference. The synthetic test split and the hand-written probes are never
  used here.
- Export. A directory laya.load() reads (rl_agent_config.json, model.safetensors, encoder/,
  tokenizer/), plus training_manifest.json (data and grammar hashes, arguments, versions,
  metrics, weight sha256) and MODEL_CARD.md.

`--base tiny` builds a small model with Laya's exact architecture (DecisionModel head on a
4-layer BERT-style encoder, tokenizer trained on the training split) from random weights. It
exists to test the whole pipeline on a CPU without downloading anything; it is not Laya's
pretrained knowledge and should be reported as "Laya-architecture, trained from scratch".
"""
import hashlib
import importlib.metadata as md
import json
import math
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from . import synth
from .adapters import Questions, transcript
from .cache import ROOT
from .config import CONFIG_DIR, load_registry
from .numbers import candidates, parse
from .safety import STATES
from .smart import KEYS, SmartExtractor

SEED = 20261001


def _torch():
    import torch
    return torch


# ---------------------------------------------------------------- items

def _q_internal(q):
    return {"t": q["type"], "ins": q["instructions"], "crit": q["criteria"]}


def _target(keys, gold_key, smoothing):
    k = len(keys)
    return [(1 - smoothing) + smoothing / k if key == gold_key else smoothing / k for key in keys]


def questions_for_call(call, registry, prompts, rng, smart_share=0.5, nd_per_call=4, window_share=0.3):
    """[(state, question, gold option key, finding id, format)] for one synthetic call."""
    turns = [{"i": i, **t} for i, t in enumerate(call["turns"])]
    choice = [f for f, d in registry.items() if d["answer_type"] == "choice3"]
    labels = call["labels"]
    out = []
    plain = Questions(registry, prompts["extraction"])
    if rng.random() < smart_share:
        sx = SmartExtractor(None, registry, prompts["extraction"])
        _, _, ask, state = sx.plan(turns, choice)
        # findings the smart reader would send to the model, plus a few it would not (state teaches nd)
        extra = rng.sample([f for f in choice if f not in ask], min(2, len(choice) - len(ask)))
        for fid in ask + extra:
            order = rng.sample(range(3), 3)
            q = sx._choice_question(fid, order)
            gold = KEYS[STATES.index(labels.get(fid, "not_discussed"))]
            out.append((state, q, gold, fid, "smart"))
        return out
    start = max(0, len(turns) - 6) if rng.random() < window_share else 0
    state_turns = turns[start:]
    state = transcript(state_turns)
    # gold inside a window = the latest statement made inside it (evaluate.reading_rows does the same)
    window_labels = {f: [st for t, st in sts if t >= start][-1] for f, sts in call["statements"].items()
                     if any(t >= start for t, _ in sts)}
    stated = list(window_labels)
    nd = rng.sample([f for f in choice if f not in window_labels], min(nd_per_call, len(choice) - len(stated)))
    for fid in stated + nd:
        q = plain.finding(fid)
        items = list(q["criteria"].items())
        rng.shuffle(items)
        q = {**q, "criteria": dict(items)}
        gold = window_labels.get(fid, "not_discussed")
        out.append((state, q, gold, fid, "plain"))
    cg = "\n".join(t["text"] for t in state_turns if t["speaker"] == "CG")
    for fid, value in call.get("quantities", {}).items():
        found = candidates(cg)[:20]
        hit = [s for s in found if parse(s, registry[fid]["unit"]) == value]
        if not hit:
            continue
        q, opts = plain.quantity(fid, found)
        gold = next(k for k, s in opts.items() if s == hit[0])
        out.append((state, q, gold, fid, "quantity"))
    return out


def build_items(calls, tok, cfg, registry, prompts, seed, smoothing=0.03, **kw):
    from laya.common import QTYPES, build_sequence, render_options
    rng = random.Random(seed)
    items, skipped = [], 0
    for call in calls:
        for state, q, gold, fid, fmt in questions_for_call(call, registry, prompts, rng, **kw):
            qi = _q_internal(q)
            ids, markers = build_sequence(tok, state, qi, cfg["max_len"], cfg["head_max_len"],
                                          truncate_left=isinstance(state, list))
            keys = list(q["criteria"])
            if len(markers) != len(render_options(qi)) or gold not in keys:
                skipped += 1
                continue
            target = _target(keys, gold, smoothing)
            items.append({"ids": ids, "markers": markers, "qtype": QTYPES["choice"], "target": target,
                          "label": keys.index(gold), "finding": fid, "format": fmt, "call": call["id"]})
    return items, skipped


def collate(items, pad_id):
    torch = _torch()
    b = len(items)
    seq = max(len(it["ids"]) for it in items)
    kmax = max(len(it["markers"]) for it in items)
    ids = torch.full((b, seq), pad_id, dtype=torch.long)
    att = torch.zeros((b, seq), dtype=torch.long)
    pos = torch.zeros((b, kmax), dtype=torch.long)
    mask = torch.zeros((b, kmax), dtype=torch.bool)
    tgt = torch.zeros((b, kmax), dtype=torch.float32)
    for i, it in enumerate(items):
        n, k = len(it["ids"]), len(it["markers"])
        ids[i, :n] = torch.tensor(it["ids"])
        att[i, :n] = 1
        pos[i, :k] = torch.tensor(it["markers"])
        mask[i, :k] = True
        tgt[i, :k] = torch.tensor(it["target"])
    qtype = torch.tensor([it["qtype"] for it in items], dtype=torch.long)
    return ids, att, pos, mask, tgt, qtype


# ---------------------------------------------------------------- base models

def tiny_base(train_calls, vocab_size=6000, hidden=256, layers=4, heads=4, max_len=384, head_max_len=160):
    """(model, tokenizer, cfg): Laya's DecisionModel on a small BERT-style encoder, random weights,
    with a BPE tokenizer trained on the training calls plus the prompt templates."""
    from laya.common import DecisionModel
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
    prompts = (CONFIG_DIR / "prompts.yaml").read_text(encoding="utf-8")
    regs = (CONFIG_DIR / "findings.yaml").read_text(encoding="utf-8")
    texts = [t["text"] for c in train_calls for t in c["turns"]] + prompts.splitlines() + regs.splitlines()
    texts += [f"{s}: x" for s in ("HW", "CG")] + ["choice question:", "A:", "B:", "C:", "none"]
    tk = Tokenizer(models.BPE(unk_token="[UNK]"))
    tk.normalizer = normalizers.Sequence([normalizers.NFC(), normalizers.Lowercase()])
    tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation()])
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    tk.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=special, min_frequency=2))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                                  sep_token="[SEP]", mask_token="[MASK]")
    ecfg = BertConfig(vocab_size=len(tok), hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads,
                      intermediate_size=hidden * 4, max_position_embeddings=max_len, pad_token_id=tok.pad_token_id)
    _torch().manual_seed(SEED)
    enc = BertModel(ecfg)  # with the pooler: laya.load builds the encoder with AutoModel, which has one
    cfg = {"encoder": "local:tiny-bert", "max_len": max_len, "head_max_len": head_max_len, "head_layers": 1,
           "act_costs": {"ask": 0.05}, "temperature": [1.0, 1.0, 1.0], "model_name": "laya-tiny-bn"}
    return DecisionModel(enc, cfg["head_layers"], len(cfg["act_costs"]) + 1), tok, cfg


def pretrained_base(base, subfolder=None):
    """(model, tokenizer, cfg) from a Laya checkpoint: a local directory or a hub id (downloads)."""
    import os
    from laya.agent import _fix_tokenizer_config
    from laya.common import build_model
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    path = base
    if not os.path.isdir(path):
        from huggingface_hub import snapshot_download
        prefix = f"{subfolder}/" if subfolder else ""
        path = snapshot_download(base, allow_patterns=[prefix + n for n in (
            "rl_agent_config.json", "model.safetensors", "tokenizer/*", "encoder/*")])
    if subfolder:
        path = os.path.join(path, subfolder)
    _fix_tokenizer_config(path)
    cfg = json.loads(Path(path, "rl_agent_config.json").read_text())
    model = build_model(cfg, encoder_dir=os.path.join(path, "encoder"), pretrained=False)
    model.load_state_dict(load_file(os.path.join(path, "model.safetensors")), strict=True)
    model.float()
    return model, AutoTokenizer.from_pretrained(os.path.join(path, "tokenizer")), cfg


# ---------------------------------------------------------------- training

def _batches(items, size, rng=None, by_length=True):
    order = list(range(len(items)))
    if rng:
        rng.shuffle(order)
    if by_length:  # group similar lengths inside shuffled chunks: less padding, same randomness
        chunk = size * 50
        order = [i for k in range(0, len(order), chunk)
                 for i in sorted(order[k:k + chunk], key=lambda j: len(items[j]["ids"]))]
    batches = [order[k:k + size] for k in range(0, len(order), size)]
    if rng:
        rng.shuffle(batches)
    return batches


def evaluate_items(model, items, pad_id, device, temperature=1.0, size=64):
    """{nll, accuracy, n} and per-item (logits, label) on a list of items."""
    torch = _torch()
    model.eval()
    nll, correct, rows = 0.0, 0, []
    with torch.no_grad():
        for b in _batches(items, size):
            chunk = [items[i] for i in b]
            ids, att, pos, mask, tgt, qtype = collate(chunk, pad_id)
            logits, _ = model(ids.to(device), att.to(device), pos.to(device), mask.to(device), qtype.to(device))
            logits = logits.float().cpu() / temperature
            logp = torch.log_softmax(logits.masked_fill(~mask, -1e4), -1)
            for i, it in enumerate(chunk):
                k = len(it["markers"])
                nll -= float(logp[i, it["label"]])
                correct += int(int(logp[i, :k].argmax()) == it["label"])
                rows.append((logits[i, :k] * temperature, it["label"]))
    n = max(1, len(items))
    return {"nll": nll / n, "accuracy": correct / n, "n": len(items)}, rows


def fit_temperature(rows):
    torch = _torch()
    if len(rows) < 10:
        return 1.0
    kmax = max(len(r[0]) for r in rows)
    logits = torch.full((len(rows), kmax), -1e4)
    labels = torch.tensor([r[1] for r in rows])
    for i, (lg, _) in enumerate(rows):
        logits[i, :len(lg)] = lg
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss
    opt.step(closure)
    return float(torch.clamp(log_t.detach().exp(), 0.5, 5.0))


def train(model, tok, train_items, dev_items, epochs, lr_encoder, lr_head, batch, grad_accum, rl_weight, device,
          log=print, max_steps=None, seed=SEED, amp=False):
    from laya.common import proper_reward
    torch = _torch()
    device = torch.device(device)
    model.to(device).train()
    # Mixed precision (opt-in): bf16 on Ampere or newer, fp16 with loss scaling on older GPUs (T4). The
    # capability check, not torch.cuda.is_bf16_supported(), which can report True for emulated bf16 on a T4.
    amp_dtype = None
    if amp and device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": lr_encoder}, {"params": head, "lr": lr_head}], weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_items) / batch / grad_accum)
    total = max(1, steps_per_epoch * epochs if max_steps is None else min(max_steps, steps_per_epoch * epochs))
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    history, best, best_state, step = [], None, None, 0
    rng = random.Random(seed)
    for epoch in range(epochs):
        model.train()
        sigma = 0.4 + (0.1 - 0.4) * epoch / max(1, epochs - 1)
        t0, seen, run_loss = time.time(), 0, 0.0
        for bi, b in enumerate(_batches(train_items, batch, rng)):
            chunk = [train_items[i] for i in b]
            ids, att, pos, mask, tgt, qtype = (x.to(device) for x in collate(chunk, tok.pad_token_id))
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits, act = model(ids, att, pos, mask, qtype)
            logits = logits.float()  # loss and RLCD term stay in fp32
            loss = -(tgt * torch.log_softmax(logits.masked_fill(~mask, -1e4), -1)).sum(-1).mean()
            if rl_weight:
                k = mask.sum(-1, keepdim=True).float()
                eps = torch.randn((4,) + logits.shape, device=device) * sigma * mask
                eps = (eps - eps.sum(-1, keepdim=True) / k) * mask
                noisy = logits.detach().unsqueeze(0) + eps
                probs = torch.softmax(noisy.masked_fill(~mask, -1e4), -1)
                with torch.no_grad():
                    reward = proper_reward(probs, tgt.unsqueeze(0), qtype, mask, w_sph=0.75, w_rps=1.0)
                    adv = reward - reward.mean(0, keepdim=True)
                    adv = adv / (adv.std() + 1e-6)
                logp = -(((noisy - logits.unsqueeze(0)) ** 2) * mask).sum(-1) / (2 * sigma ** 2)
                loss = loss + rl_weight * -(adv * logp).mean()
            loss = (loss + 0.0 * act.sum()) / grad_accum
            scaler.scale(loss).backward()
            run_loss += float(loss.detach()) * grad_accum
            seen += 1
            if seen % grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 50 == 0:
                    log(f"epoch {epoch + 1} step {step}/{total} loss {run_loss / seen:.4f} "
                        f"({(time.time() - t0) / seen:.2f} s/batch)")
                if max_steps and step >= max_steps:
                    break
        dev, _ = evaluate_items(model, dev_items, tok.pad_token_id, device)
        history.append({"epoch": epoch + 1, "train_loss": run_loss / max(1, seen), **{f"dev_{k}": v for k, v in dev.items()},
                        "seconds": round(time.time() - t0, 1)})
        log(f"epoch {epoch + 1}: train loss {run_loss / max(1, seen):.4f}, dev nll {dev['nll']:.4f}, "
            f"dev acc {dev['accuracy']:.4f}")
        if best is None or dev["nll"] < best:
            best = dev["nll"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if max_steps and step >= max_steps:
            break
    model.load_state_dict(best_state)
    return history


# ---------------------------------------------------------------- export

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export(model, tok, cfg, out, manifest, half=False):
    from safetensors.torch import save_file
    out = Path(out)
    (out / "encoder").mkdir(parents=True, exist_ok=True)
    weights = {k: (v.detach().half() if half and v.is_floating_point() else v.detach()).cpu().contiguous()
               for k, v in model.state_dict().items()}
    save_file(weights, str(out / "model.safetensors"))
    model.encoder.config.save_pretrained(out / "encoder")
    tok.save_pretrained(out / "tokenizer")
    (out / "rl_agent_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    manifest["weights_sha256"] = sha256_file(out / "model.safetensors")
    (out / "training_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "MODEL_CARD.md").write_text(model_card(manifest), encoding="utf-8")
    return manifest


def model_card(m):
    h = m["history"][-1] if m["history"] else {}
    return f"""# {m['name']}

Fine-tuned typed-decision reader for Bangla / Banglish / code-mixed fever-rash phone calls.
**Research use only. Not a medical device. Never use with real patients.**

| | |
|---|---|
| Base | `{m['base']}` |
| Architecture | Laya DecisionModel (laya {m['versions'].get('laya')}) |
| Training data | Synthetic calls from `{m['data']['grammar']}` (sha256 {m['data']['grammar_sha256'][:12]}), train split only |
| Calibration | One temperature for choice questions fitted on the dev split: {m['temperature']:.3f} |
| Selected epoch | best dev NLL: {m['best_epoch']} |
| Dev (calibrated) | NLL {m['dev_calibrated']['nll']:.4f}, accuracy {m['dev_calibrated']['accuracy']:.4f} |
| Weights sha256 | `{m.get('weights_sha256', '')}` |

Limits: trained only on engineer-written synthetic calls (no native-speaker or clinician data);
evaluate on the held-out synthetic test split and the hand-written probes with
`python -m triage bench --readers laya-ft laya-ft-smart --checkpoint <this dir>`; never on data
used here. Last epoch: {json.dumps(h)}.
"""


def _versions():
    out = {}
    for p in ("torch", "transformers", "laya", "tokenizers", "safetensors"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def _git():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def run(base, out, epochs=3, batch=16, grad_accum=1, lr_encoder=None, lr_head=None, rl_weight=1.0, device="auto",
        subfolder=None, max_steps=None, train_limit=None, smart_share=0.5, half=False, log=print, tiny=None,
        seed=SEED, amp=False, extra_calls=(), extra_limit=None, holdout=()):
    """`seed` varies training randomness (batch order, dropout, RLCD noise); the training and dev items are
    built with the fixed SEED, so runs with different seeds see identical data (P1.20, P5.1)."""
    torch = _torch()
    random.seed(seed)
    torch.manual_seed(seed)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    registry = load_registry()
    prompts = yaml.safe_load((CONFIG_DIR / "prompts.yaml").read_text(encoding="utf-8"))
    if not (synth.OUT / "train.jsonl").exists():
        synth.write()
    data_manifest = json.loads((synth.OUT / "manifest.json").read_text(encoding="utf-8"))
    train_calls, dev_calls = synth.load("train"), synth.load("dev")
    if train_limit:
        train_calls = train_calls[:train_limit]
    extra = [json.loads(line) for f in extra_calls for line in Path(f).read_text(encoding="utf-8").split("\n") if line]
    # gen-pool calls go on top of every template call; the first N in file order give nested learning-curve sizes
    train_calls += [c for c in extra if c["split"] == "train"][:extra_limit]
    dev_calls += [c for c in extra if c["split"] == "dev"]
    if base == "tiny":
        model, tok, cfg = tiny_base(train_calls, **(tiny or {}))
        # from-scratch transformers collapse to uniform at >=1e-3 here; 3e-4 learns (see decisions.md)
        lr_encoder, lr_head = lr_encoder or 3e-4, lr_head or 3e-4
    else:
        model, tok, cfg = pretrained_base(base, subfolder)
        lr_encoder, lr_head = lr_encoder or 2.5e-5, lr_head or 1e-4
    t0 = time.time()
    train_items, skip_tr = build_items(train_calls, tok, cfg, registry, prompts, SEED, smart_share=smart_share)
    dev_items, skip_dev = build_items(dev_calls, tok, cfg, registry, prompts, SEED + 1, smart_share=smart_share)
    if holdout:  # T20: findings never trained on (no training or dev items), asked only at test time
        train_items = [x for x in train_items if x["finding"] not in holdout]
        dev_items = [x for x in dev_items if x["finding"] not in holdout]
    log(f"items: train {len(train_items)} (skipped {skip_tr}), dev {len(dev_items)} (skipped {skip_dev}); "
        f"device {device}; base {base}; {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
    history = train(model, tok, train_items, dev_items, epochs, lr_encoder, lr_head, batch, grad_accum, rl_weight,
                    torch.device(device), log, max_steps, seed, amp)
    raw, rows = evaluate_items(model, dev_items, tok.pad_token_id, device)
    temperature = fit_temperature(rows)
    cal, _ = evaluate_items(model, dev_items, tok.pad_token_id, device, temperature)
    cfg = {**cfg, "temperature": [temperature, cfg.get("temperature", [1, 1, 1])[1], cfg.get("temperature", [1, 1, 1])[2]],
           "fine_tuned": True, "model_name": Path(out).name}
    cfg.pop("temperature_by_options", None)  # bucket temperatures would mask the new fit (Laya README)
    best_epoch = min(history, key=lambda h: h["dev_nll"])["epoch"]
    manifest = {"name": Path(out).name, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "base": base if base != "tiny" else "tiny (Laya architecture, random init, trained from scratch)",
                "subfolder": subfolder, "git_commit": _git(), "versions": _versions(), "device": device,
                "args": {"epochs": epochs, "batch": batch, "grad_accum": grad_accum, "lr_encoder": lr_encoder,
                         "lr_head": lr_head, "rl_weight": rl_weight, "max_steps": max_steps, "train_limit": train_limit,
                         "smart_share": smart_share, "amp": amp, "seed": seed, "data_seed": SEED, "label_smoothing": 0.03,
                         "tiny": tiny},
                "data": {**{k: data_manifest[k] for k in ("grammar", "grammar_sha256", "seed", "counts")},
                         "items_train": len(train_items), "items_dev": len(dev_items), "holdout_findings": sorted(holdout),
                         "train_sha256": sha256_file(synth.OUT / "train.jsonl"),
                         "extra_calls": {str(f): sha256_file(Path(f)) for f in extra_calls}, "extra_limit": extra_limit},
                "history": history, "best_epoch": best_epoch, "dev_raw": raw, "dev_calibrated": cal,
                "temperature": temperature, "train_seconds": round(time.time() - t0, 1)}
    export(model, tok, cfg, out, manifest, half=half)
    log(f"exported {out}: dev acc {cal['accuracy']:.4f}, dev NLL {raw['nll']:.4f} -> {cal['nll']:.4f} "
        f"(T={temperature:.3f})")
    return manifest
