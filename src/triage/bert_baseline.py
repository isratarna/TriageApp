"""Plain-encoder baselines for T5b (docs/PLAN_V2.md): the same training calls as Laya r3n, a standard
sequence classifier instead of typed questions.

    python -m triage bert-train --base csebuetnlp/banglabert --out models/bbert-s0 --seed 0 --extra-calls ...
    python -m triage bench --readers bert --checkpoint models/bbert-s0 --set real-dev-b

Model: the encoder's first-token vector -> dropout -> linear 768 -> 23 x 3 (present / absent / not_discussed
per choice finding), cross-entropy summed over findings, label smoothing 0.03 as in finetune.py. One forward
pass per call reads every finding. Input: the whole transcript ("HW: ..." lines), cut from the left at 512
tokens so the end of the call is kept (Laya's truncate_left).
Quantity findings (T11, --numbers): each number phrase the caregiver says (numbers.located) gets one score per
quantity finding from its mean token vector, "none" gets one from the first token, and the best one is returned
as the span; numbers.parse turns it into a value, as for Laya. Without --numbers the span is always None.
Selection and calibration as finetune.run: best epoch by dev NLL, one temperature fitted on dev.
BanglaBERT asks for its text normalizer (github.com/csebuetnlp/normalizer); it is applied when installed and
the manifest records whether it was.
"""
import json
import random
import time
from pathlib import Path

from .adapters import transcript
from .config import load_registry
from .finetune import SEED, _git, _versions, fit_temperature, sha256_file
from .numbers import located, parse
from .safety import STATES

NUMBER_WEIGHT = 0.3  # of the number loss in the joint loss; fixed before the first run (docs/decisions.md)


def _normalizer(base):
    if "banglabert" not in base:
        return None
    try:
        from normalizer import normalize
        return normalize
    except ImportError:
        return None


def _text(turns, norm):
    s = "\n".join(transcript(turns))
    return norm(s) if norm else s


def encode(tok, text, max_len=512):
    """Token ids with [CLS] ... [SEP], keeping the last max_len - 2 content tokens."""
    ids = tok(text, add_special_tokens=False)["input_ids"][-(max_len - 2):]
    return [tok.cls_token_id] + ids + [tok.sep_token_id]


def heard_labels(tok, c, max_len, norm=None):
    """The call's labels, without those stated only in the start that encode() cuts off. `statements` gives the turn;
    the turn before it (the question) must be kept too. Only for the generated long calls: a few older calls
    also pass the limit, but the control was trained with all their labels."""
    fits = lambda k: len(tok(_text(c["turns"][max(0, k):], norm), add_special_tokens=False)["input_ids"]) <= max_len - 2
    if c.get("gen", {}).get("spec", {}).get("pattern") != "long" or fits(0):
        return c["labels"]
    return {f: s for f, s in c["labels"].items() if fits(c["statements"][f][-1][0] - 1)}


def encode_numbers(tok, turns, max_len=512):
    """(encode() of the call, [(phrase, first token, end token)]): the caregiver's number phrases still inside the cut."""
    enc = tok(_text(turns, None), add_special_tokens=False, return_offsets_mapping=True)
    kept = enc["input_ids"][-(max_len - 2):]
    shift = 1 - (len(enc["input_ids"]) - len(kept))  # +1 for [CLS]
    out, start = [], 0
    for t, line in zip(turns, transcript(turns)):
        text_at = start + len(line) - len(t["text"])
        for span, _, _, a, b in located(t["text"]) if t["speaker"] == "CG" else ():
            hit = [i for i, (x, y) in enumerate(enc["offset_mapping"]) if x < text_at + b and y > text_at + a]
            if hit and hit[0] + shift >= 1:
                out.append((span, hit[0] + shift, hit[-1] + 1 + shift))
        start += len(line) + 1
    return [tok.cls_token_id] + kept + [tok.sep_token_id], out


def number_targets(call, found, units, complete):
    """[(quantity index, options, gold)]: options are the phrases whose value fits the finding's unit; gold is the
    set of right ones, or {-1} for "none". A question is left out when its answer is not known: the stated value is
    not among the options, or an LLM-written call (complete=False) names a number its labels do not mention."""
    out = []
    for q, (fid, unit) in enumerate(units.items()):
        values = [(i, parse(f[0], unit)) for i, f in enumerate(found)]
        options = [i for i, v in values if v is not None]
        want = call.get("quantities", {}).get(fid)
        gold = {-1} if want is None else {i for i, v in values if v is not None and abs(v - want) < 0.01}
        if options and gold and (want is not None or complete):
            out.append((q, options, gold))
    return out


def number_loss(scores, items):
    """Mean over questions of -log P(a right option); the same value said twice counts as one answer.
    scores: per call, (1 + phrases) x quantity findings, row 0 = "none"."""
    import torch
    losses = []
    for s, it in zip(scores, items):
        for q, options, gold in it["num"]:
            losses.append(torch.logsumexp(s[[0] + [i + 1 for i in options], q].float(), 0)
                          - torch.logsumexp(s[[i + 1 for i in gold], q].float(), 0))
    return torch.stack(losses).mean() if losses else scores[0].sum() * 0


def pick(scores, found, units):
    """{fid: {"span": phrase or None}} for one call; a phrase said twice adds up its two probabilities."""
    out = {}
    for q, (fid, unit) in enumerate(units.items()):
        options = [i for i, f in enumerate(found) if parse(f[0], unit) is not None]
        p = scores[[0] + [i + 1 for i in options], q].float().softmax(0).tolist()
        total = {None: p[0]}
        for i, x in zip(options, p[1:]):
            total[found[i][0]] = total.get(found[i][0], 0) + x
        out[fid] = {"span": max(total, key=total.get)}
    return out


def _model(base, n_findings, n_numbers=0):
    import torch
    from transformers import AutoModel

    class Classifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(base)
            self.drop = torch.nn.Dropout(0.1)
            self.head = torch.nn.Linear(self.encoder.config.hidden_size, n_findings * 3)
            if n_numbers:  # absent for checkpoints trained without --numbers, which must still load
                self.phrase = torch.nn.Linear(self.encoder.config.hidden_size, n_numbers)
                self.none = torch.nn.Linear(self.encoder.config.hidden_size, n_numbers)

        def forward(self, ids, att, found=None):
            """23 x 3 logits; with found (number phrases per call), also their scores, see number_loss."""
            h = self.encoder(input_ids=ids, attention_mask=att).last_hidden_state
            logits = self.head(self.drop(h[:, 0])).view(len(ids), -1, 3)
            if found is None:
                return logits
            return logits, [torch.cat([self.none(self.drop(x[:1]))] + [
                self.phrase(self.drop(x[a:b].mean(0, keepdim=True))) for _, a, b in f]) for x, f in zip(h, found)]
    return Classifier()


def _batch(items, pad_id, device):
    import torch
    seq = max(len(it["ids"]) for it in items)
    ids = torch.full((len(items), seq), pad_id, dtype=torch.long)
    att = torch.zeros_like(ids)
    for i, it in enumerate(items):
        ids[i, :len(it["ids"])] = torch.tensor(it["ids"])
        att[i, :len(it["ids"])] = 1
    y = torch.tensor([it["y"] for it in items], dtype=torch.long)
    return ids.to(device), att.to(device), y.to(device)


def _evaluate(model, items, pad_id, device, size=32):
    """{nll, accuracy} per finding reading, and (logits, label) rows for the temperature fit."""
    import torch
    model.eval()
    rows = []
    with torch.no_grad():
        for k in range(0, len(items), size):
            ids, att, y = _batch(items[k:k + size], pad_id, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(ids, att)
            rows += list(zip(logits.float().cpu().reshape(-1, 3), y.cpu().reshape(-1).tolist()))
    lg = torch.stack([r[0] for r in rows])
    lab = torch.tensor([r[1] for r in rows])
    nll = float(torch.nn.functional.cross_entropy(lg, lab))
    return {"nll": nll, "accuracy": float((lg.argmax(1) == lab).float().mean()), "n": len(rows)}, rows


def _number_accuracy(model, items, units, pad_id, device):
    """Share of the dev calls' number questions answered right (for the training log, not for selection)."""
    import torch
    model.eval()
    ok = []
    for it in items:
        if it["num"]:
            ids, att, _ = _batch([it], pad_id, device)
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                spans = list(pick(model(ids, att, [it["found"]])[1][0], it["found"], units).values())
            ok += [spans[q]["span"] in ({None} if gold == {-1} else {it["found"][i][0] for i in gold})
                   for q, _, gold in it["num"]]
    return {"number_accuracy": sum(ok) / len(ok) if ok else None, "number_n": len(ok)}


def train(base, out, epochs=5, batch=16, lr_encoder=3e-5, lr_head=1e-3, seed=SEED, extra_calls=(), max_len=512,
          max_steps=None, train_limit=None, numbers=False, device="auto", log=print):
    import torch
    from transformers import AutoTokenizer
    from . import synth
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                          "cpu" if device == "auto" else device)
    choice = [f for f, d in load_registry().items() if d["answer_type"] == "choice3"]
    units = {f: d["unit"] for f, d in load_registry().items() if d["answer_type"] == "quantity"} if numbers else {}
    train_calls, dev_calls = synth.load("train")[:train_limit], synth.load("dev")
    extra = [json.loads(line) for f in extra_calls for line in Path(f).read_text(encoding="utf-8").split("\n") if line]
    train_calls += [c for c in extra if c["split"] == "train"]
    dev_calls += [c for c in extra if c["split"] == "dev"]
    tok, norm = AutoTokenizer.from_pretrained(base), _normalizer(base)

    if numbers and norm:
        raise ValueError("--numbers needs the text unchanged; this base rewrites it with its own normalizer")
    written = {id(c) for c in extra}  # LLM-written: they may say numbers their labels do not list

    def item(c):
        labels = heard_labels(tok, c, max_len, norm)
        it = {"y": [STATES.index(labels.get(f, "not_discussed")) for f in choice]}
        if not numbers:
            return {**it, "ids": encode(tok, _text(c["turns"], norm), max_len)}
        ids, found = encode_numbers(tok, c["turns"], max_len)
        return {**it, "ids": ids, "found": found, "num": number_targets(c, found, units, id(c) not in written)}
    tr, dv = [item(c) for c in train_calls], [item(c) for c in dev_calls]
    if numbers:
        log(f"number questions: train {sum(len(i['num']) for i in tr)}, dev {sum(len(i['num']) for i in dv)}")
    model = _model(base, len(choice), len(units)).to(device)
    log(f"calls: train {len(tr)}, dev {len(dv)}; device {device}; base {base}; normalizer {norm is not None}; "
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
    opt = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": lr_encoder},
                             {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")],
                              "lr": lr_head}], weight_decay=0.01)
    total = max_steps or epochs * -(-len(tr) // batch)
    warm = max(1, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / (total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    rng, step, history, best, best_state, t0 = random.Random(seed), 0, [], None, None, time.time()
    for epoch in range(epochs):
        model.train()
        order = list(range(len(tr)))
        rng.shuffle(order)
        loss_sum, seen = 0.0, 0
        for k in range(0, len(order), batch):
            its = [tr[i] for i in order[k:k + batch]]
            ids, att, y = _batch(its, tok.pad_token_id, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(ids, att, [it["found"] for it in its] if numbers else None)
            if numbers:
                logits, scores = logits
            loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, 3), y.reshape(-1), label_smoothing=0.03)
            if numbers:
                loss = loss + NUMBER_WEIGHT * number_loss(scores, its)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum, seen, step = loss_sum + loss.item(), seen + 1, step + 1
            if step % 100 == 0:
                log(f"epoch {epoch + 1} step {step}/{total} loss {loss_sum / seen:.4f}")
            if step >= total:
                break
        dev, _ = _evaluate(model, dv, tok.pad_token_id, device)
        if numbers:
            dev.update(_number_accuracy(model, dv, units, tok.pad_token_id, device))
            log(f"epoch {epoch + 1}: dev numbers {dev['number_accuracy']} of {dev['number_n']}")
        history.append({"epoch": epoch + 1, "train_loss": loss_sum / max(1, seen), **{f"dev_{k}": v for k, v in dev.items()}})
        log(f"epoch {epoch + 1}: train loss {loss_sum / max(1, seen):.4f}, dev nll {dev['nll']:.4f}, dev acc {dev['accuracy']:.4f}")
        if best is None or dev["nll"] < best:
            best, best_state = dev["nll"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if step >= total:
            break
    model.load_state_dict(best_state)
    raw, rows = _evaluate(model, dv, tok.pad_token_id, device)
    temperature = fit_temperature(rows)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    tok.save_pretrained(out / "tokenizer")
    manifest = {"name": out.name, "base": base, "findings": choice, "max_len": max_len, "temperature": temperature,
                "normalizer": norm is not None, "git_commit": _git(), "versions": _versions(), "device": str(device),
                "args": {"epochs": epochs, "batch": batch, "lr_encoder": lr_encoder, "lr_head": lr_head, "seed": seed,
                         "max_steps": max_steps, "train_limit": train_limit, "label_smoothing": 0.03},
                "data": {"train_calls": len(tr), "dev_calls": len(dv),
                         "extra_calls": {str(f): sha256_file(Path(f)) for f in extra_calls}},
                "history": history, "best_epoch": min(history, key=lambda h: h["dev_nll"])["epoch"], "dev_raw": raw,
                "train_seconds": round(time.time() - t0, 1)}
    if numbers:
        manifest["quantities"] = units
        manifest["args"]["number_weight"] = NUMBER_WEIGHT
    (out / "training_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log(f"exported {out}: dev acc {raw['accuracy']:.4f}, dev NLL {raw['nll']:.4f}, T={temperature:.3f}")
    return manifest


class BertReader:
    """bench reader: read(turns, fids) -> ({fid: {state: p} or {"span": None}}, records)."""

    def __init__(self, ckpt, device=None):
        import os
        import torch
        from transformers import AutoTokenizer
        self.m = json.loads(Path(ckpt, "training_manifest.json").read_text(encoding="utf-8"))
        self.device = torch.device(device or os.environ.get("TRIAGE_LAYA_DEVICE") or
                                   ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok, self.norm = AutoTokenizer.from_pretrained(Path(ckpt, "tokenizer")), _normalizer(self.m["base"])
        self.units = self.m.get("quantities", {})  # {} for checkpoints trained without --numbers
        self.model = _model(self.m["base"], len(self.m["findings"]), len(self.units))
        self.model.load_state_dict(torch.load(Path(ckpt, "model.pt"), map_location="cpu"))
        self.model.to(self.device).eval()
        self.name, self.version, self.remote = f"bert:{self.m['name']}", self.m["base"], False

    def read(self, turns, fids):
        import torch
        found = None
        if self.units:
            ids, found = encode_numbers(self.tok, turns, self.m["max_len"])
        else:
            ids = encode(self.tok, _text(turns, self.norm), self.m["max_len"])
        ids = torch.tensor([ids], device=self.device)
        with torch.no_grad():
            logits = self.model(ids, torch.ones_like(ids), [found] if self.units else None)
        by = {}
        if self.units:
            logits, scores = logits
            by = pick(scores[0].cpu(), found, self.units)
        p = torch.softmax(logits.float() / self.m["temperature"], -1)[0].cpu()
        by.update({f: dict(zip(STATES, map(float, p[i]))) for i, f in enumerate(self.m["findings"])})
        readings = {f: by.get(f, {"span": None}) for f in fids}
        return readings, [{"model_calls": 1, "cost_usd": 0.0}]
