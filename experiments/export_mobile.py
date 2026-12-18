"""T12: one command from a plain-encoder checkpoint (bert_baseline.py) to the file for phones and slow CPUs.

    python experiments/export_mobile.py <checkpoint> <new folder> --data <folder with real/calls.jsonl>

Environment: python -m venv X; pip install torch transformers onnx onnxruntime onnxscript scipy jsonschema pyyaml (versions:
docs/benchmarks.md T12). PYTHONPATH=src. CPU only. It exports, makes the smaller copies, scores them against PyTorch on this machine,
applies issue #12's rule and writes <folder>/verdict.json and the .ort file. Rows go to <folder>/rows/ (keep that folder out of git).

Files are <core>-<token table>.onnx. Cores: fp32, or mixed-<layers kept in fp32> (dynamic int8 on every other MatMul). Token
tables: full, trim (only tokens of the training and generated text, never of real calls), trim8 (trim, one byte per value).
int8 on every layer and static int8 failed in the rehearsals and are no longer built (docs T12).
Input "ids" is one call, [1, tokens], with the original tokenizer's ids in every variant. Outputs: "logits" [1, findings, 3];
with the number head also "phrase" [tokens, numbers] and "none" [1, numbers]. The score of a number phrase is the mean of
"phrase" over its tokens: the head is linear, so this equals the head on the mean token vector (bert_baseline.py), and no
phrase positions have to go into the file.

Rule of issue #12: lossless = dev-B macro-F1 drop <= 0.005, >= 99.5% of cells keep their state, number answers on gen-dev
unchanged; the smallest lossless file ships. "Unchanged" is applied to every phrase the head picks; verdict.json also names the
smallest file when only the numbers stated in the labels must stay right. The layers kept in fp32 are chosen on the 166
generated development calls, never on real ones: fewest bytes among mixes with >= 99.9% same state, else the best mix.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

from quant_compare import compare  # same folder

from triage import bench, synth
from triage.bert_baseline import BertReader, _text, encode
from triage.config import load_registry
from triage.finetune import sha256_file

OPSET = 23  # has one Attention op; below 23 the attention is spelled out and its masking costs more time than int8 saves
POOLS = ["pool", "pool_v2", "pool_v3"]  # judged LLM-written calls; their dev split chooses the layers (fixed set: do not add to it)
MIXES = {"mixed-mlp.Wo": ("mlp.Wo",), "mixed-mlp.Wo+mlp.Wi": ("mlp.Wo", "mlp.Wi")}


def read(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").split("\n") if x]


def full_mask(attention):
    """ONNX Runtime's Attention op does not stretch a mask with one query row: do it before the call."""
    def call(q, k, v, attn_mask=None, *a, **kw):
        if attn_mask is not None and attn_mask.dim() == 4 and attn_mask.shape[-2] == 1:
            attn_mask = attn_mask.expand(-1, -1, q.shape[-2], -1)
        return attention(q, k, v, attn_mask, *a, **kw)
    return call


class OneCall(torch.nn.Module):
    """One unpadded call in, a tuple of heads out; the number head scores every token (see the top of this file)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids):
        m = self.model
        h = m.encoder(input_ids=ids, attention_mask=None).last_hidden_state
        logits = m.head(h[:, 0]).view(1, -1, 3)
        return (logits, m.phrase(h)[0], m.none(h[:, 0])) if hasattr(m, "phrase") else (logits,)


def export(model, out, vocab):
    """model -> <out>/fp32-full.onnx, checked against PyTorch on other lengths than the traced one."""
    model = OneCall(model).eval()
    sample = lambda n: torch.randint(10, vocab, (1, n), generator=torch.Generator().manual_seed(n))  # noqa: E731
    attention = torch.nn.functional.scaled_dot_product_attention
    with torch.no_grad():
        names = ["logits", "phrase", "none"][:len(model(sample(64)))]
        torch.nn.functional.scaled_dot_product_attention = full_mask(attention)
        try:
            torch.onnx.export(model, (sample(64),), str(out / "raw.onnx"), input_names=["ids"], output_names=names,
                              dynamic_shapes=({1: torch.export.Dim("tokens", min=2, max=8192)},), dynamo=True,
                              external_data=False, opset_version=OPSET, optimize=False)
        finally:
            torch.nn.functional.scaled_dot_product_attention = attention
        o = ort.SessionOptions()  # fold constants: the quantiser only sees weights that sit directly on a MatMul
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        o.optimized_model_filepath = str(out / "fp32-full.onnx")
        ort.InferenceSession(str(out / "raw.onnx"), o, providers=["CPUExecutionProvider"])
        session = ort.InferenceSession(str(out / "fp32-full.onnx"), providers=["CPUExecutionProvider"])
        for n in (5, 40, 1024):
            gap = max(np.abs(a.numpy() - b).max() for a, b in zip(model(sample(n)), session.run(None, {"ids": sample(n).numpy()})))
            print(f"fp32 onnx against pytorch, {n} tokens: largest gap over {len(names)} head(s) {gap:.5f}")
            assert gap < 0.01
    return out / "fp32-full.onnx"


def kinds(graph, hidden):
    """MatMul name -> which layer of the encoder block its weight is (told apart by shape)."""
    shape = {i.name: tuple(i.dims) for i in graph.initializer}
    wide = next(s[0] for s in shape.values() if len(s) == 2 and s[1] == hidden and s[0] % hidden == 0 and hidden < s[0] < 8 * hidden)
    name = {(hidden, 3 * hidden): "Wqkv", (hidden, hidden): "attn.Wo", (hidden, 2 * wide): "mlp.Wi", (wide, hidden): "mlp.Wo"}
    return {n.name: name[shape[n.input[1]]] for n in graph.node if n.op_type == "MatMul" and shape.get(n.input[1]) in name}


def embeddings(source, target, keep=None, unk=None, int8=False):
    """Replace the token table. keep: token ids that stay; every other id is read as unk. int8: one scale per token."""
    m = onnx.load(str(source))
    g = m.graph
    init = {i.name: i for i in g.initializer}
    node = next(n for n in g.node if n.op_type == "Gather" and n.input[1] == "ids" and n.input[0] in init)
    table, ids, new = numpy_helper.to_array(init[node.input[0]]), "ids", []
    const = lambda a, name: g.initializer.append(numpy_helper.from_array(a, name))  # noqa: E731
    g.initializer.remove(init[node.input[0]])
    if keep is not None:
        keep = np.array(sorted(keep))
        place = np.full(len(table), np.searchsorted(keep, unk), np.int32)
        place[keep] = np.arange(len(keep))
        const(place, "token_place")
        new.append(helper.make_node("Gather", ["token_place", "ids"], ["trimmed_ids"]))
        table, ids = table[keep], "trimmed_ids"
    if int8:
        scale = np.abs(table).max(1, keepdims=True).clip(1e-12) / 127
        const(np.round(table / scale).astype(np.int8), "token_table")
        const(scale.astype(np.float32), "token_scale")
        new += [helper.make_node("Gather", ["token_table", ids], ["token_int8"]),
                helper.make_node("Cast", ["token_int8"], ["token_float"], to=TensorProto.FLOAT),
                helper.make_node("Gather", ["token_scale", ids], ["token_scales"]),
                helper.make_node("Mul", ["token_float", "token_scales"], list(node.output))]
    else:
        const(table, "token_table")
        new.append(helper.make_node("Gather", ["token_table", ids], list(node.output)))
    at = list(g.node).index(node)
    g.node.remove(node)
    for k, n in enumerate(new):
        n.name = f"token_embedding_{k}"
        g.node.insert(at + k, n)
    onnx.save(m, str(target))


def build(r, out):
    """Every variant of the checkpoint read by r, in out."""
    cfg = r.model.encoder.config
    fp32 = export(r.model, out, cfg.vocab_size)
    # tokens the trimmed table keeps: the checkpoint's own training and development text. No real call, no test split.
    calls = synth.load("train") + synth.load("dev")
    for f, sha in r.m["data"]["extra_calls"].items():
        assert sha256_file(bench.ROOT / f) == sha, f"{f} is not the file this checkpoint was trained on"
        calls += [c for c in read(bench.ROOT / f) if c["split"] != "test"]
    keep = {t for c in calls for t in encode(r.tok, _text(c["turns"], r.norm), r.m["max_len"])} | set(r.tok.all_special_ids)
    print(f"tokens kept {len(keep)} of {cfg.vocab_size}, from {len(calls)} training and development calls")
    for table, int8 in (("trim", False), ("trim8", True)):
        src = out / f"fp32-{table}.onnx"
        embeddings(fp32, src, keep, r.tok.unk_token_id, int8)
        kind = kinds(onnx.load(str(src)).graph, cfg.hidden_size)
        assert sorted(kind.values()) == sorted(["Wqkv", "attn.Wo", "mlp.Wi", "mlp.Wo"] * cfg.num_hidden_layers)
        for name, mix in MIXES.items():
            quantize_dynamic(str(src), str(out / f"{name}-{table}.onnx"), weight_type=QuantType.QInt8, per_channel=True,
                             nodes_to_exclude=[n for n, k in kind.items() if k in mix], op_types_to_quantize=["MatMul", "Gemm"])
    return keep


class OnnxReader(BertReader):
    """BertReader (same text, tokens and temperature) whose model is an ONNX file."""

    def __init__(self, ckpt, file, threads=0):
        from transformers import AutoTokenizer
        self.m = json.loads(Path(ckpt, "training_manifest.json").read_text(encoding="utf-8"))
        self.device, self.norm = torch.device("cpu"), None
        self.tok = AutoTokenizer.from_pretrained(Path(ckpt, "tokenizer"))
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(file), o, providers=["CPUExecutionProvider"])
        self.units = self.m.get("quantities", {})

    def model(self, ids, att, found=None):
        out = [torch.from_numpy(x) for x in self.session.run(None, {"ids": ids.numpy()})]
        if found is None:
            return out[0]
        logits, phrase, none = out
        return logits, [torch.cat([none] + [phrase[a:b].mean(0, keepdim=True) for _, a, b in f]) for f in found]


def cases(which, data):
    if which == "gen":
        return [{"id": c["id"], "cluster": c["id"], "set": "gen", "variant": c["variant"], "tags": [], "turns": c["turns"],
                 "expect": {**c["labels"], **c["quantities"]}} for p in POOLS
                for c in read(bench.ROOT / "data" / "train_bn" / f"{p}.jsonl") if c["split"] == "dev"]
    bench.ROOT_DATA = data if which.startswith("real-dev-") else bench.BENCH.parent
    return bench.load_cases(which, load_registry())


def score(reader, calls, out):
    """Bench rows and every picked number phrase into out; returns the counts quant_compare does not have."""
    numbers, read_call = {}, reader.read

    def read_and_keep(turns, fids):
        answer = read_call(turns, fids)
        numbers[calls[len(numbers)]["id"]] = {f: answer[0][f]["span"] for f in reader.units}
        return answer
    reader.read = read_and_keep
    rows, asked, fails = bench.run_reader(reader, calls, load_registry(), "clean", 0, "bert")
    reader.read = read_call
    assert calls and not fails, fails[:1]
    out.mkdir(parents=True)
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (out / "numbers.json").write_text(json.dumps(numbers), encoding="utf-8")
    present = [int(np.argmax(r["p"])) for r in rows if r["y"] == 0]
    return {"found": present.count(0), "present": len(present), "numbers_right": sum(q["ok"] for q in asked), "numbers_stated": len(asked)}


def to_ort(file, keep):
    """<name>.ort next to <name>.onnx, for ONNX Runtime Mobile; checked here to give the same output as the .onnx file."""
    subprocess.run([sys.executable, "-m", "onnxruntime.tools.convert_onnx_models_to_ort", str(file), "--optimization_style",
                    "Fixed", "--target_platform", "arm"], check=True)
    small = Path(file).with_suffix(".ort")
    both = [ort.InferenceSession(str(f), providers=["CPUExecutionProvider"]) for f in (file, small)]
    for n in (5, 300, 1024):
        ids = np.random.default_rng(n).choice(sorted(keep), (1, n))
        gap = max(np.abs(a - b).max() for a, b in zip(*(s.run(None, {"ids": ids}) for s in both)))
        print(f"{small.name} against {Path(file).name}, {n} tokens: largest gap {gap:.5f}")
        assert gap < 0.01
    return small


def smallest(result, every_number):
    """Issue #12's rule: the smallest file that passes. every_number: each picked phrase counts, not only the stated numbers."""
    def lossless(f):
        b, g = f["real-dev-b"], f["gen-dev"]
        numbers = g["numbers_changed"] == 0 if every_number else g["numbers_right"] >= result["torch"]["gen-dev"]["numbers_right"]
        return b["drop"] <= 0.005 and b["same"] >= 0.995 and numbers
    ok = [n for n, f in result["files"].items() if n.startswith(("fp32-", result["mix"] + "-")) and "real-dev-b" in f and lossless(f)]
    return min(ok, key=lambda n: result["files"][n]["mb"])  # fp32-full is always in ok: main() checked the export


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("checkpoint", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--data", type=Path, default=bench.ROOT_DATA)
    a = a.parse_args()
    t0 = time.time()
    sets = {s: cases(s, a.data) for s in ("gen", "gen-dev", "probe", "real-dev-b", "real-dev-a")}  # never a test split
    a.out.mkdir(parents=True)  # must be new, so that a folder never mixes two runs
    torch_reader = BertReader(a.checkpoint, "cpu")
    keep = build(torch_reader, a.out)
    unseen = [t not in keep for s in ("real-dev-b", "real-dev-a") for c in sets[s]
              for t in encode(torch_reader.tok, _text(c["turns"], None), torch_reader.m["max_len"])]
    result = {"checkpoint": a.checkpoint.name, "model_sha256": sha256_file(a.checkpoint / "model.pt"), "tokens_kept": len(keep),
              "real_dev_tokens_not_kept": [sum(unseen), len(unseen)], "torch": {}, "files": {}}
    print(f"tokens of the real dev calls outside the list: {sum(unseen)} of {len(unseen)}; built in {time.time() - t0:.0f} s")

    def check(name, file, which):
        rows = a.out / "rows" / which
        if not (rows / "torch").exists():
            result["torch"][which] = score(torch_reader, sets[which], rows / "torch")
            print("torch", which, result["torch"][which], flush=True)
        got = score(OnnxReader(a.checkpoint, file), sets[which], rows / name)
        got.update(compare(rows / "torch", rows / name, "bert"))
        result["files"].setdefault(name, {"mb": round(file.stat().st_size / 1e6, 1)})[which] = got
        print(name, which, got, flush=True)
        return got

    same = {}
    for mix in MIXES:
        same[mix] = check(f"{mix}-trim8", a.out / f"{mix}-trim8.onnx", "gen")["same"]
    good = [m for m in MIXES if same[m] >= 0.999]  # MIXES is ordered by size
    mix = result["mix"] = good[0] if good else max(same, key=same.get)
    for name in ["fp32-full", "fp32-trim", "fp32-trim8"] + [f"{m}-{t}" for m in MIXES for t in ("trim", "trim8")]:
        for which in ("real-dev-b", "gen-dev", "probe", "real-dev-a"):  # dev-A and the probe are shown, not used by the rule
            check(name, a.out / f"{name}.onnx", which)
    full = result["files"]["fp32-full"]["real-dev-b"]["same"]
    assert full >= 0.999, f"the export itself changes states: {full:.2%} the same"
    result["ship"], result["ship_if_only_stated_numbers_count"] = smallest(result, True), smallest(result, False)
    result["ort_same_as_onnx"] = {}
    for name in sorted({result["ship"], result["ship_if_only_stated_numbers_count"]}):
        score(OnnxReader(a.checkpoint, to_ort(a.out / f"{name}.onnx", keep)), sets["real-dev-b"], a.out / "rows" / "real-dev-b" / f"{name}.ort")
        gap = compare(a.out / "rows" / "real-dev-b" / name, a.out / "rows" / "real-dev-b" / f"{name}.ort", "bert")
        assert gap["same"] == 1 and gap["numbers_changed"] == 0, gap
        result["ort_same_as_onnx"][name] = gap["shift"]
    result["seconds"] = round(time.time() - t0)
    (a.out / "verdict.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("\n| File | MB | dev-B same | dev-B drop | dev-B found | dev-A same | dev-A drop | dev-A found | gen-dev numbers changed | "
          "gen-dev right | probe right |\n" + "|---" * 11 + "|")
    for n, f in result["files"].items():
        if "real-dev-a" in f:
            b, d, g, q = f["real-dev-b"], f["real-dev-a"], f["gen-dev"], f["probe"]
            print(f"| {n} | {f['mb']:.0f} | {b['same']:.2%} | {b['drop']:+.4f} | {b['found']} ({b['lost']} / {b['won']}) | {d['same']:.2%} | "
                  f"{d['drop']:+.4f} | {d['found']} ({d['lost']} / {d['won']}) | {g['numbers_changed']} of {g['numbers_asked']} | "
                  f"{g['numbers_right']} of {g['numbers_stated']} | {q['numbers_right']} of {q['numbers_stated']} |")
    print(f"layers kept in fp32: {mix} (same state on the generated calls: {same}); ship {result['ship']}; if only stated numbers "
          f"count: {result['ship_if_only_stated_numbers_count']}; {result['seconds']} s in all")


if __name__ == "__main__":
    main()
