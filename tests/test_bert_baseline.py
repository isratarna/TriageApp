import unittest
from unittest import mock

from triage.__main__ import main
from triage.bert_baseline import encode, encode_numbers, heard_labels, number_loss, number_targets, pick

UNITS = {"age": "months", "fever_days": "days"}


class Tok:
    cls_token_id, sep_token_id = -1, -2

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [int(w) for w in text.split()]}


class MaxLen(unittest.TestCase):
    def test_encode_keeps_the_end_of_the_call(self):
        self.assertEqual(encode(Tok(), "1 2 3 4 5", max_len=4), [-1, 4, 5, -2])
        self.assertEqual(encode(Tok(), "1 2", max_len=4), [-1, 1, 2, -2])

    def test_labels_of_the_cut_start_are_dropped(self):
        words = lambda text, add_special_tokens: {"input_ids": text.split()}  # "HW: x" is 2 tokens
        call = {"turns": [{"speaker": s, "text": "x"} for s in ("HW", "CG", "HW", "CG")],
                "labels": {"fever": "present", "rash": "absent"}, "gen": {"spec": {"pattern": "long"}},
                "statements": {"fever": [[1, "present"]], "rash": [[3, "absent"]]}}
        self.assertEqual(heard_labels(words, call, 8 + 2), call["labels"])
        self.assertEqual(heard_labels(words, call, 4 + 2), {"rash": "absent"})
        self.assertEqual(heard_labels(words, {**call, "gen": {}}, 4 + 2), call["labels"])

    def test_cli_passes_max_len_and_defaults_to_512(self):
        for extra, want in ([], 512), (["--max-len", "1024"], 1024):
            with mock.patch("triage.bert_baseline.train") as train:
                main(["bert-train", "--base", "b", "--out", "o", *extra])
            self.assertEqual(train.call_args.kwargs["max_len"], want)


class CharTok:
    """One token per character, with offsets."""
    cls_token_id, sep_token_id = -1, -2

    def __call__(self, text, add_special_tokens, return_offsets_mapping=False):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


class Numbers(unittest.TestCase):
    turns = [{"speaker": "HW", "text": "9 days?"}, {"speaker": "CG", "text": "5 days, age 2 years, 3 months."}]

    def words(self, max_len):
        ids, found = encode_numbers(CharTok(), self.turns, max_len)
        return [(s, "".join(map(chr, ids[a:b]))) for s, a, b in found]

    def test_phrases_point_at_their_tokens_and_cut_ones_are_dropped(self):
        both = [("5 days", "5 days"), ("2 years 3 months", "2 years, 3 months")]  # caregiver turns only
        self.assertEqual(self.words(512), both)
        self.assertEqual(self.words(25), both[1:])

    def test_unknown_answers_are_not_trained_as_none(self):
        found = [("5 days", 1, 2), ("27 months", 3, 4)]
        call = {"quantities": {"fever_days": 5}}
        # 27 months also fits days, 5 days also fits months: both are options
        self.assertEqual(number_targets(call, found, UNITS, True), [(0, [0, 1], {-1}), (1, [0, 1], {0})])
        self.assertEqual(number_targets(call, found, UNITS, False), [(1, [0, 1], {0})])
        self.assertEqual(number_targets({"quantities": {"fever_days": 6}}, found, UNITS, False), [])  # 6 was not found

    def test_a_value_said_twice_counts_as_one_answer(self):
        import torch
        found = [("5 days", 1, 2), ("27 months", 3, 4), ("5 days", 5, 6)]
        s = torch.zeros(4, 2)
        loss = number_loss([s], [{"num": [(1, [0, 1, 2], {0, 2})]}])
        self.assertAlmostEqual(float(loss), 0.6931, places=3)  # 2 of 4 equal options are right
        self.assertEqual(pick(s, found, UNITS)["fever_days"], {"span": "5 days"})
        s[0] = 9
        self.assertEqual(pick(s, found, UNITS)["fever_days"], {"span": None})

    def test_train_save_read_with_and_without_numbers(self):
        import tempfile
        from types import SimpleNamespace as NS
        import torch
        from triage.bert_baseline import BertReader, train
        from triage.config import load_registry

        class Encoder(torch.nn.Module):
            config = NS(hidden_size=8)

            def __init__(self):
                super().__init__()
                self.emb = torch.nn.Embedding(5000, 8)

            def forward(self, input_ids, attention_mask):
                return NS(last_hidden_state=self.emb(input_ids % 5000))

        tok = CharTok()
        tok.pad_token_id, tok.cls_token_id, tok.sep_token_id, tok.save_pretrained = 0, 1, 2, lambda p: None
        calls = [{"turns": self.turns, "labels": {"fever": "present"}, "quantities": {"fever_days": 5}}] * 4
        with mock.patch("transformers.AutoModel.from_pretrained", lambda b: Encoder()), \
                mock.patch("transformers.AutoTokenizer.from_pretrained", lambda p: tok), \
                mock.patch("triage.synth.load", lambda split: list(calls)), tempfile.TemporaryDirectory() as d:
            for numbers in (True, False):
                m = train("b", f"{d}/{numbers}", epochs=30 if numbers else 1, batch=2, lr_encoder=0.05, lr_head=0.05,
                          numbers=numbers, device="cpu", log=lambda s: None)
                self.assertEqual("quantities" in m, numbers)
                got, _ = BertReader(f"{d}/{numbers}", "cpu").read(self.turns, list(load_registry()))
                self.assertEqual(got["fever_days"], {"span": "5 days" if numbers else None})
                self.assertEqual(got["age"], {"span": None})  # trained as "none": the age is not labelled
                self.assertAlmostEqual(sum(got["fever"].values()), 1, places=4)
                no_number = BertReader(f"{d}/{numbers}", "cpu").read([{"speaker": "CG", "text": "hi"}], ["fever", "age"])
                self.assertEqual(no_number[0]["age"], {"span": None})


if __name__ == "__main__":
    unittest.main()
