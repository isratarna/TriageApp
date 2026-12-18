"""export_mobile.py on a toy model: the number head is exported, and the trimmed and int8 token tables do what they say."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HAVE = all(importlib.util.find_spec(m) for m in ("torch", "onnx", "onnxruntime", "onnxscript", "transformers"))


@unittest.skipUnless(HAVE, "needs the export environment (docs/benchmarks.md T12)")
class ExportMobile(unittest.TestCase):
    def test_two_heads_and_token_tables(self):
        import numpy as np
        import onnxruntime as ort
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
        import export_mobile as em

        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.table = torch.nn.Embedding(500, 8)

            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(last_hidden_state=self.table(input_ids))

        class Toy(torch.nn.Module):  # the attribute names of bert_baseline._model with the number head
            def __init__(self):
                super().__init__()
                self.encoder, self.head = Encoder(), torch.nn.Linear(8, 6)
                self.phrase, self.none = torch.nn.Linear(8, 4), torch.nn.Linear(8, 4)
        torch.manual_seed(0)
        toy = Toy()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            d = Path(d)
            full = em.export(toy, d, 500)
            em.embeddings(full, d / "trim.onnx", {3, 7, 20, 499}, unk=3)
            em.embeddings(full, d / "trim8.onnx", {3, 7, 20, 499}, unk=3, int8=True)
            run = lambda f, ids: ort.InferenceSession(str(d / f)).run(None, {"ids": np.array([ids], np.int64)})  # noqa: E731
            want, same, small = (run(f, [7, 499, 20]) for f in ("fp32-full.onnx", "trim.onnx", "trim8.onnx"))
            self.assertEqual([x.shape for x in want], [(1, 2, 3), (3, 4), (1, 4)])
            for w, s, i in zip(want, same, small):
                np.testing.assert_array_equal(w, s)
                np.testing.assert_allclose(w, i, atol=0.05)
            # the mean of the per-token scores is the head on the mean token vector, as bert_baseline.py computes it
            mean = toy.encoder.table(torch.tensor([499, 20])).mean(0, keepdim=True)
            np.testing.assert_allclose(want[1][1:3].mean(0), toy.phrase(mean)[0].detach().numpy(), atol=1e-5)
            # a token outside the list is read as the unknown token
            np.testing.assert_array_equal(run("trim.onnx", [7, 100])[1], run("fp32-full.onnx", [7, 3])[1])

    def test_rule_takes_the_smallest_file_that_passes(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
        from export_mobile import smallest
        row = lambda mb, drop, same, changed, right: {  # noqa: E731
            "mb": mb, "real-dev-b": {"drop": drop, "same": same}, "gen-dev": {"numbers_changed": changed, "numbers_right": right}}
        files = {"fp32-full": row(562, 0, 1, 0, 23), "fp32-trim8": row(172, 0.005, 0.995, 0, 23), "mixed-A-trim": row(140, 0, 1, 1, 23),
                 "mixed-A-trim8": row(133, 0, 1, 1, 22), "mixed-B-trim8": row(75, 0, 1, 0, 23), "mixed-A-x": {"mb": 1, "gen": {}}}
        result = {"mix": "mixed-A", "files": files, "torch": {"gen-dev": {"numbers_right": 23}}}
        self.assertEqual(smallest(result, True), "fp32-trim8")  # B is smaller but its layers were not the ones chosen
        self.assertEqual(smallest(result, False), "mixed-A-trim")
        files["fp32-trim8"]["real-dev-b"]["same"] = 0.9949
        self.assertEqual(smallest(result, True), "fp32-full")


if __name__ == "__main__":
    unittest.main()
