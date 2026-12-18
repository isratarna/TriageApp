"""Data tooling: card validation, splits by card, the test lock, the de-identification gate,
generator/caregiver plumbing (mocked LLM), labeling round trip and Cohen's kappa."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from triage import data
from triage.config import CONFIG_DIR, load_registry

REG = load_registry()
PROMPTS = yaml.safe_load((CONFIG_DIR / "prompts.yaml").read_text(encoding="utf-8"))


def card(cid="CC-1", cat="measles", **kw):
    return {"id": cid, "age_months": 18, "sex": "female", "day_of_illness": 3,
            "true_findings": {"fever": "present", "rash": "absent", "fever_days": 3},
            "true_isolate": True, "true_urgency": "FACILITY_24H", "diagnosis_category": cat,
            "difficulty_tags": ["measles_without_rash", "late_disclosure"], "author": "clinician-A",
            "review_status": "PENDING_CLINICIAN_REVIEW", **kw}


class TempData(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for name, value in {"ROOT": root, "CARDS": root / "cards", "DIALOGUES": root / "dialogues",
                            "GOLD": root / "gold", "SPLITS_FILE": root / "splits" / "splits.json",
                            "LOCK_FILE": root / "splits" / "test_lock.json"}.items():
            p = mock.patch.object(data, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.root = root


class Cards(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(data.validate_card(card(), REG), [])

    def test_errors(self):
        cases = {"unknown": {"true_findings": {"spots": "present"}},
                 "age": {"true_findings": {"age": 18}},
                 "quantity": {"true_findings": {"fever_days": "three"}},
                 "tag": {"true_findings": {"rash": "present"}}}
        for name, kw in cases.items():
            with self.subTest(name):
                self.assertTrue(data.validate_card(card(**kw), REG))

    def test_template_needs_filling(self):
        self.assertTrue(data.validate_card(data.card_template(REG), REG))


class SplitsAndLock(TempData):
    def cards(self):
        cats = ["measles"] * 8 + ["dengue"] * 8 + ["rubella"] * 4
        return {f"C{i:02d}": card(f"C{i:02d}", c) for i, c in enumerate(cats)}

    def test_by_card_stratified_and_seeded(self):
        fr = {"train": 0.5, "dev": 0.25, "test": 0.25}
        a = data.make_splits(self.cards(), fr, seed=1)
        self.assertEqual(a, data.make_splits(self.cards(), fr, seed=1))
        self.assertEqual(set(a), set(self.cards()))
        for cat, n in (("measles", 8), ("dengue", 8)):
            test = [c for c, s in a.items() if s == "test" and self.cards()[c]["diagnosis_category"] == cat]
            self.assertEqual(len(test), n // 4)

    def test_lock_detects_changes_and_blocks_tuning(self):
        cards = self.cards()
        for cid, c in cards.items():
            data.write_json(data.CARDS / f"{cid}.json", c)
        a = data.make_splits(cards, {"train": 0.75, "test": 0.25}, seed=0)
        data.save_splits(a, {}, 0)
        test_card = next(c for c, s in a.items() if s == "test")
        data.write_json(data.DIALOGUES / "x.json", {"card_id": test_card, "turns": []})
        with self.assertRaises(RuntimeError):
            data.assert_not_test(["train"])            # no tuning before the lock
        lock = data.lock_test()
        self.assertEqual(len(lock["files"]), sum(s == "test" for s in a.values()) + 1)
        data.assert_not_test(["train", "calibration"])
        with self.assertRaises(RuntimeError):
            data.assert_not_test(["test"])
        with self.assertRaises(RuntimeError):
            data.save_splits(a, {}, 0)                  # splits frozen after the lock
        data.write_json(data.CARDS / f"{test_card}.json", {**cards[test_card], "true_urgency": "GO_NOW"})
        with self.assertRaises(RuntimeError):
            data.require_lock()


class Dialogues(unittest.TestCase):
    TURNS = [{"speaker": "HW", "text": "?"}, {"speaker": "CG", "text": "জ্বর"}]

    def test_schema_requires_provenance(self):
        base = {"id": "d1", "card_id": None, "variant": "bangla", "turns": self.TURNS}
        self.assertTrue(data.validate_dialogue({**base, "source": "synthetic"}))
        self.assertEqual(data.validate_dialogue({**base, "source": "synthetic", "generator": {}}), [])
        self.assertTrue(data.validate_dialogue({**base, "source": "roleplay"}))

    def test_deidentification_gate(self):
        real = {"id": "r1", "source": "doctalkbn", "deidentified": False}
        with self.assertRaises(PermissionError):
            data.assert_shareable(real)
        data.assert_shareable({**real, "deidentified": True})
        data.assert_shareable({"id": "s1", "source": "synthetic"})

    def test_generator_records_provenance_and_hides_labels(self):
        fake = ({"turns": self.TURNS}, {"model_version": "gen-v1", "input_hash": "h"})
        with mock.patch("triage.data.complete_json", return_value=fake) as call:
            d = data.generate_dialogue(card(), REG, PROMPTS, "banglish", 5, {"provider": "openai", "model": "m"})
        g = d["generator"]
        self.assertEqual((g["model_version"], g["seed"], d["id"]), ("gen-v1", 5, "CC-1__banglish__s5"))
        self.assertEqual(len(g["prompt_sha256"]), 64)
        prompt = call.call_args[0][2] + call.call_args[0][3]
        for leak in ("measles", "FACILITY_24H", "true_isolate"):
            self.assertNotIn(leak, prompt)
        self.assertEqual(g["realism"], data.realism_plan(card(), REG, PROMPTS, 5))

    def test_caregiver_answers_what_is_asked(self):
        fake = ({"question": "গায়ে দানা?", "answer": "না তো"}, {})
        with mock.patch("triage.data.complete_json", return_value=fake) as call:
            cg = data.SimulatedCaregiver(card(), REG, PROMPTS, "bangla", {"provider": "openai", "model": "m"})
            turns, _ = cg.ask("rash")
        self.assertEqual([t["speaker"] for t in turns], ["HW", "CG"])
        self.assertIn("Rash", call.call_args[0][3])
        self.assertNotIn("measles", call.call_args[0][2])


class ASR(unittest.TestCase):
    def test_speaker_tracks_merge_into_timed_turns(self):
        from types import SimpleNamespace as S
        from triage.asr import transcribe_call

        class Fake:
            def transcribe(self, path, **kw):
                assert kw == {"language": "bn", "beam_size": 5, "temperature": 0.0}
                return iter({"hw.wav": [S(start=0.0, text="হ্যালো"), S(start=5.0, text="জ্বর কত দিন?")],
                             "cg.wav": [S(start=2.0, text="জ্বর"), S(start=3.5, text="আছে"),
                                        S(start=7.0, text="তিন দিন")]}[path]), None
        d = transcribe_call("rp1", {"HW": "hw.wav", "CG": "cg.wav"}, "bangla", Fake())
        self.assertEqual([(t["speaker"], t["text"], t["t"]) for t in d["turns"]],
                         [("HW", "হ্যালো", 0.0), ("CG", "জ্বর আছে", 2.0), ("HW", "জ্বর কত দিন?", 5.0),
                          ("CG", "তিন দিন", 7.0)])
        self.assertEqual(data.validate_dialogue(d), [])
        with self.assertRaises(PermissionError):
            data.assert_shareable(d)  # real speech: not sent anywhere until de-identified


class Labeling(TempData):
    def test_kappa_known_value(self):
        self.assertAlmostEqual(data.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]), 0.5)
        self.assertIsNone(data.cohen_kappa([None, None], [None, None]))

    def test_round_trip_to_gold(self):
        d = {"id": "d1", "turns": [{"speaker": "HW", "text": "?"}, {"speaker": "CG", "text": "জ্বর, ৩ দিন"},
                                   {"speaker": "CG", "text": "না, দানা নেই"}]}
        a_path, b_path = data.export_labels([d], REG, self.root / "lab")

        def fill(path, rash_at_2):
            with open(path, newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            rows[1].update({"fever": "P", "fever_days [days]": "3"})
            rows[2].update({"rash": rash_at_2})
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, rows[0].keys())
                w.writeheader()
                w.writerows(rows)
        fill(a_path, "A")
        fill(b_path, "")
        kappa, a, b = data.compare_labels(a_path, b_path, REG, self.root / "lab")
        self.assertEqual((kappa["fever"], kappa["rash"], kappa["cough"]), (1.0, 0.0, None))  # cough: all blank
        dis = self.root / "lab" / "disagreements.csv"
        with self.assertRaises(ValueError):
            data.build_gold(a, b, dis, REG)              # unresolved disagreement
        with open(dis, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        rows[0]["adjudicated"] = "A"
        with open(dis, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        data.build_gold(a, b, dis, REG)
        gold = data.load_gold("d1")
        self.assertEqual(gold, {1: {"fever": "present", "fever_days": 3.0}, 2: {"rash": "absent"}})
        self.assertEqual(data.gold_state(gold, 2), {"fever": "present", "fever_days": 3.0, "rash": "absent"})
        self.assertEqual(data.gold_state(gold, 2, start=2), {"rash": "absent"})


if __name__ == "__main__":
    unittest.main()
