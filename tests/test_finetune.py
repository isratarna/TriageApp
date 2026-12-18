"""Synthetic corpus and fine-tuning pipeline. The training test runs a few steps of the tiny
Laya-architecture model on CPU (skipped when torch/laya are not installed): it checks the
pipeline, not model quality."""
import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from triage import synth
from triage.config import CONFIG_DIR, load_registry
from triage.safety import STATES

REG = load_registry()
PROMPTS = yaml.safe_load((CONFIG_DIR / "prompts.yaml").read_text(encoding="utf-8"))
HAVE_TORCH = all(importlib.util.find_spec(m) for m in ("torch", "laya", "transformers", "tokenizers"))


class Corpus(unittest.TestCase):
    def setUp(self):
        self.gram = synth.Grammar()

    def test_deterministic_and_labelled_by_construction(self):
        a = synth.generate(20, "train", 3, self.gram)
        b = synth.generate(20, "train", 3, self.gram)
        self.assertEqual(a, b)
        for c in a:
            self.assertTrue(set(c["labels"]) <= set(REG))
            self.assertTrue(set(c["labels"].values()) <= {"present", "absent"})
            for f, sts in c["statements"].items():
                self.assertEqual(sts[-1][1], c["labels"][f])  # latest statement wins
                for turn, _ in sts:
                    self.assertEqual(c["turns"][turn]["speaker"], "CG")

    def test_held_out_buckets_are_disjoint(self):
        for fid in self.gram.g["findings"]:
            b = synth.bucket(self.gram.g["findings"][fid]["bn_present"])
            self.assertFalse(set(b["train"]) & set(b["test"]))
            self.assertTrue(b["test"])

    def test_entailments(self):
        rng = random.Random(0)
        call = synth.Call(self.gram, rng, "train", "bangla")
        call.say("CG", "x")
        call.label("vomits_everything", "present")
        self.assertEqual(call.labels["persistent_vomiting"], "present")

    def test_grammar_lists_never_hold_yaml_booleans(self):
        def walk(x):
            if isinstance(x, bool):
                self.fail("unquoted yes/no in grammar")
            for v in (x.values() if isinstance(x, dict) else x if isinstance(x, list) else []):
                walk(v)
        walk(self.gram.g)


@unittest.skipUnless(HAVE_TORCH, "torch, laya, transformers and tokenizers are needed")
class Pipeline(unittest.TestCase):
    def test_items_train_export_and_laya_load(self):
        import laya
        from triage import finetune
        calls = synth.generate(60, "train", 0)
        dev = synth.generate(20, "dev", 0)
        model, tok, cfg = finetune.tiny_base(calls, vocab_size=800, hidden=64, layers=1, heads=2, max_len=256,
                                             head_max_len=128)
        items, skipped = finetune.build_items(calls, tok, cfg, REG, PROMPTS, 0)
        dev_items, _ = finetune.build_items(dev, tok, cfg, REG, PROMPTS, 1)
        self.assertGreater(len(items), 100)
        self.assertEqual(skipped, 0)
        self.assertTrue({"plain", "smart"} <= {it["format"] for it in items})
        for it in items[:50]:
            self.assertAlmostEqual(sum(it["target"]), 1.0, places=5)
            self.assertEqual(len(it["target"]), len(it["markers"]))
        history = finetune.train(model, tok, items, dev_items, 1, 1e-3, 1e-3, 16, 1, 1.0, "cpu",
                                 log=lambda *_: None, max_steps=3)
        self.assertEqual(len(history), 1)
        with tempfile.TemporaryDirectory() as d:
            m = finetune.export(model, tok, {**cfg, "temperature": [1.2, 1.0, 1.0]}, d, {
                "name": "t", "base": "tiny", "versions": {}, "data": {"grammar": "g", "grammar_sha256": "0" * 12},
                "temperature": 1.2, "best_epoch": 1, "dev_calibrated": {"nll": 1.0, "accuracy": 0.3},
                "history": history})
            agent = laya.load(d, device="cpu")
            q = {"f": {"type": "choice", "instructions": "fever?", "criteria": {"A": "yes", "B": "no", "C": "nd"}}}
            ans = agent.predict(["CG: জ্বর আছে"], q)["answers"]["f"]
            self.assertAlmostEqual(sum(ans["probabilities"].values()), 1.0, places=3)
            from triage.adapters import Laya
            backend = Laya(path=d)
            self.assertEqual(backend.version["weights_sha256"], m["weights_sha256"])
            res, meta = backend({"state": ["CG: জ্বর আছে"], "questions": q})
            self.assertIn("laya==", meta["model_version"])
            Path(d, "model.safetensors").write_bytes(b"tampered")
            with self.assertRaises(RuntimeError):
                Laya(path=d)._load()

    def test_seed_changes_training_and_repeats_exactly(self):
        import torch
        from triage import finetune
        calls = synth.generate(30, "train", 0)

        def weights(seed, amp=False):
            model, tok, cfg = finetune.tiny_base(calls, vocab_size=600, hidden=32, layers=1, heads=2, max_len=192,
                                                 head_max_len=96)
            items, _ = finetune.build_items(calls, tok, cfg, REG, PROMPTS, 0)
            finetune.train(model, tok, items, items[:20], 1, 1e-3, 1e-3, 8, 1, 0.0, "cpu",
                           log=lambda *_: None, max_steps=3, seed=seed, amp=amp)
            return torch.cat([p.detach().flatten() for p in model.parameters()])
        a = weights(1)
        self.assertTrue(torch.equal(a, weights(1)))
        self.assertFalse(torch.equal(a, weights(2)))
        self.assertTrue(torch.equal(a, weights(1, amp=True)))  # amp is a no-op off CUDA

    def test_temperature_fit_recovers_scale(self):
        import torch
        from triage import finetune
        g = torch.Generator().manual_seed(0)
        rows = []
        for _ in range(400):
            logits = torch.randn(3, generator=g)
            label = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=g))
            rows.append((logits * 3.0, label))  # over-confident by a factor of 3
        self.assertAlmostEqual(finetune.fit_temperature(rows), 3.0, delta=0.8)


class WindowLabels(unittest.TestCase):
    def test_plain_items_use_the_latest_statement_inside_the_window(self):
        from triage.finetune import questions_for_call
        call = {"id": "x", "turns": [{"speaker": "HW", "text": "কাশি?"}, {"speaker": "CG", "text": "কাশি আছে।"}]
                + [{"speaker": s, "text": "আচ্ছা।"} for s in ("HW", "CG") * 3],
                "labels": {"cough": "present"}, "statements": {"cough": [[1, "present"]]}, "quantities": {}}
        with mock.patch("random.Random.random", return_value=0.9):  # plain format, whole call
            out = questions_for_call(call, REG, PROMPTS, random.Random(0), smart_share=0.0, window_share=0.0)
        gold = {fid: g for _, _, g, fid, _ in out}
        self.assertEqual(gold["cough"], "present")
        out = questions_for_call(call, REG, PROMPTS, random.Random(0), smart_share=0.0, window_share=1.0)
        gold = {fid: g for _, _, g, fid, _ in out}
        self.assertNotEqual(gold.get("cough"), "present")  # the statement scrolled out of the last 6 turns
        self.assertTrue(set(gold.values()) <= set(STATES))


if __name__ == "__main__":
    unittest.main()
