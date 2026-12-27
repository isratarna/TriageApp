"""Live-test server: security guards, request validation, scoring, locked and unlocked decisions.
Readers are fakes: no network, no model, nothing written to the cache."""
import hashlib
import os
import re
import json
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from fixtures import PARAMS, REG, RULES
from triage import live
from triage.config import CONFIG_DIR, ConfigError, load_registry, load_yaml
from triage.engine import Engine
from triage.safety import STATES

BASE = "http://127.0.0.1:8765"
SECRET = "sk-test-secret-value"
PROMPTS = load_yaml((CONFIG_DIR / "prompts.yaml").read_text(encoding="utf-8"))["extraction"]


class FakeReader:
    """Present when the finding id (or 'জ্বর' for fever) is in the text; spans for day counts."""
    remote = False

    def __init__(self, registry, fail=None):
        self.registry, self.fail, self.seen = registry, fail, []

    def read(self, turns, fids):
        if self.fail:
            raise self.fail
        text = " ".join(t["text"] for t in turns)
        self.seen.append([t["text"] for t in turns])
        out = {}
        for fid in fids:
            if self.registry[fid]["answer_type"] == "choice3":
                hit = fid in text.split() or (fid == "fever" and "জ্বর" in text)
                s = "present" if hit else "not_discussed"
                out[fid] = {x: 0.9 if x == s else 0.05 for x in STATES}
            else:
                out[fid] = {"span": "তিন দিন" if "তিন দিন" in text else None}
        return out, [{"model_version": "fake-1", "input_tokens": 10, "latency_ms": 12.0, "cost_usd": 0.0,
                      "cache_hit": False, "context_truncated": False}]


def turns(*texts):
    return [{"speaker": "HW", "text": "কী সমস্যা?"}] + [{"speaker": "CG", "text": t} for t in texts]


def service(rate=60, reader=None, registry=None):
    with mock.patch.dict("os.environ", {"OPENROUTER_API_KEY": SECRET}, clear=False):
        svc = live.LiveService(use_laya=False, rate_per_minute=rate)
    if registry is not None:
        svc.registry = registry
    svc.readers["jev"] = reader or FakeReader(svc.registry)
    return svc


def client(svc):
    return TestClient(live.create_app(svc, 8765), base_url=BASE)


class NumbersOffered(unittest.TestCase):
    """The reader may only pick a number for the question it answers."""

    def offered(self, *turns):
        x = live.LiveExtractor(mock.Mock(remote=False), load_registry(), PROMPTS)
        turns = [{"speaker": s, "text": t} for s, t in turns]
        return {f: x.offered(turns, f, "") for f in ("age", "fever_days", "mr_vaccine_doses", "respiratory_rate")}

    def check(self, turns, age=(), days=(), doses=(), breaths=()):
        self.assertEqual(self.offered(*turns), {"age": list(age), "fever_days": list(days), "mr_vaccine_doses": list(doses),
                                                "respiratory_rate": list(breaths)}, turns)

    def test_days_of_fever_are_not_an_age(self):  # the live page, 27 Dec 2026: "20 দিন" became 0.7 months
        self.check([("HW", "বাচ্চার কতদিনের জ্বর?"), ("CG", "20 দিন")], days=["20 দিন"])
        self.check([("HW", "কতদিন ধরে সমস্যা?"), ("CG", "এক বছর")], days=["এক বছর"])
        self.check([("CG", "আমার মেয়ের জ্বর এগারো মাস ধরে")], days=["এগারো মাস"])
        self.check([("CG", "বাচ্চার ২০ দিনের জ্বর")], days=["২০ দিনের"])

    def test_a_newborns_age_in_days_is_kept(self):  # under 3 months with fever is GO_NOW: it must not be lost
        self.check([("HW", "বাচ্চার বয়স কত?"), ("CG", "২০ দিন")], age=["২০ দিন"])
        self.check([("CG", "আমার বেবির বয়স হচ্ছে নয় দিন।")], age=["নয় দিন"])
        self.check([("CG", "আমার বেবি হইছে আজকে চার দিন।")], age=["চার দিন"])
        self.check([("CG", "২০ দিনের বাচ্চার জ্বর")], age=["২০ দিনের"])
        self.check([("HW", "কতদিনের জ্বর?"), ("CG", "আমার বাচ্চা ২০ দিনের, জ্বর তিন দিন")], age=["২০ দিনের"], days=["তিন দিন"])
        self.check([("CG", "আমার ২ মাসের বাচ্চার জ্বর")], age=["২ মাসের"])

    def test_age_and_fever_in_one_breath(self):
        self.check([("CG", "আমার মেয়ের বয়স 11 বছর দুইদিন ধরে প্রচন্ড জ্বর")], age=["11 বছর"], days=["দুইদিন"])
        self.check([("CG", "বয়স পাঁচ বছর, চার মাস।")], age=["পাঁচ বছর চার মাস"])
        self.assertIn("১৫-২০", self.offered(("CG", "১৫-২০ দিন হলো জ্বর"))["fever_days"])

    def test_numbers_about_other_things(self):
        self.check([("CG", "বাচ্চা আজকে 12 দিন হসপিটালে ভর্তি")], days=["12 দিন"])  # the reader still says yes or no
        self.check([("CG", "জ্বর 102 উঠছে")])                                    # a temperature
        self.check([("CG", "জ্বর আসছে গত 28 তারিখে")])                           # a date
        self.check([("CG", "আর আপনার 120 খাচ্ছে")])                             # a medicine's strength
        self.check([("CG", "দিনে পাঁচ বার বমি করছে")])
        self.check([("HW", "হামের টিকা কয়টা দেওয়া হয়েছে?"), ("CG", "2টা")], doses=["2টা"])
        self.check([("HW", "এক মিনিটে বাচ্চা কতবার শ্বাস নেয়?"), ("CG", "৪০ বার")], breaths=["৪০ বার"])


class Pages(unittest.TestCase):
    def setUp(self):
        self.c = client(service())

    def test_index_and_assets_with_security_headers(self):
        r = self.c.get("/")  # the health-worker page (build plan B2)
        self.assertEqual(r.status_code, 200)
        page = re.findall(r'"(/static/hw/assets/[^"]+)"', r.text)  # the React build (web/)
        self.assertEqual(len(page), 2, "one script and one stylesheet")
        self.assertIn("script-src 'self'", r.headers["content-security-policy"])
        self.assertEqual(r.headers["x-content-type-options"], "nosniff")
        self.assertIn("microphone=(self)", r.headers["permissions-policy"])
        self.assertIn("Live test", self.c.get("/lab").text)  # the researcher workbench
        for asset in ("app.js", "core.js", "app.css", "hw-core.js", "hw-text.js", "bangla.woff2", "capture-worklet.js"):
            self.assertEqual(self.c.get(f"/static/{asset}").status_code, 200)
        for asset in page:
            self.assertEqual(self.c.get(asset).status_code, 200)

    def test_health(self):
        r = self.c.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["ok"])
        self.assertIn("lexical", r.json()["readers_ready"])

    def test_bad_checkpoint_is_reported_not_fatal(self):
        import importlib.util
        if importlib.util.find_spec("laya") is None:
            self.skipTest("laya not installed")
        with mock.patch.dict("os.environ", {"TRIAGE_LAYA_CHECKPOINT": "/nonexistent"}, clear=False):
            svc = live.LiveService(use_laya=True)
        self.assertEqual(svc.reader_state["laya-smart"]["status"], "error")
        self.assertEqual(svc.reader_state["lexical"]["status"], "ready")

    def test_fine_tuned_checkpoint_is_named(self):
        with mock.patch.object(live.threading, "Thread"):  # do not load the model
            svc = live.LiveService(use_laya=True, laya_checkpoint=str(live.ROOT / "models" / "laya-tiny-bn-v1"))
        for name in ("laya", "laya-smart", "laya-smart-fast"):
            self.assertEqual(svc.reader_state[name]["fine_tuned"], "laya-tiny-bn-v1")
        self.assertNotIn("fine_tuned", service().reader_state["laya"])

    def test_bert_checkpoint_is_named_and_does_not_claim_numbers(self):
        """Fake checkpoint and fake model: name, weights hash and base on the page; numbers are 'not read'."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        self.assertEqual(service().reader_state["bert"]["status"], "unavailable")
        svc = live.LiveService(use_laya=False, bert_checkpoint=str(tmp))
        self.assertEqual(svc.reader_state["bert"]["status"], "error")  # reported, not fatal
        self.assertEqual(svc.reader_state["lexical"]["status"], "ready")
        (tmp / "training_manifest.json").write_text('{"name": "mm-s0", "base": "org/mm"}', encoding="utf-8")
        (tmp / "model.pt").write_bytes(b"fake weights")

        class Fake(FakeReader):  # like BertReader: records without a version
            def read(self, turns, fids):
                return super().read(turns, fids)[0], [{"model_calls": 1, "cost_usd": 0.0}]
        with mock.patch.object(live.threading, "Thread") as thread, \
                mock.patch("triage.bert_baseline.BertReader", lambda ckpt: Fake(load_registry())):
            svc = live.LiveService(use_laya=False, bert_checkpoint=str(tmp))
            self.assertEqual(svc.reader_state["bert"]["status"], "loading")
            thread.call_args.kwargs["target"]()
        sha = hashlib.sha256(b"fake weights").hexdigest()[:12]
        self.assertEqual(svc.reader_state["bert"], {"status": "ready", "fine_tuned": "mm-s0", "numbers": False,
                                                    "detail": f"fine-tuned mm-s0 sha256 {sha} (org/mm)"})
        r = client(svc).post("/api/score", json={"reader": "bert", "turns": turns("জ্বর তিন দিন"),
                                                 "no_patient_data": True})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertGreater(body["readings"]["fever"]["present"], 0.5)
        self.assertEqual(body["quantities"], {})
        self.assertEqual(body["calls"][0]["model_version"], f"mm-s0 sha256 {sha} (org/mm)")
        misheard = [{"speaker": "CG", "text": "তিন দিন ধরে যর, গায়ে জোর নাই"}]  # জোর is a real word: left alone
        body = client(svc).post("/api/score", json={"reader": "bert", "turns": misheard, "no_patient_data": True}).json()
        self.assertGreater(body["readings"]["fever"]["present"], 0.5)
        self.assertEqual([(x["heard"], x["means"]) for x in body["asr_repairs"]], [("যর", "জ্বর")])
        svc.reader_state["bert"]["numbers"] = True  # a checkpoint trained with --numbers
        body = client(svc).post("/api/score", json={"reader": "bert", "turns": turns("জ্বর তিন দিন"), "no_patient_data": True}).json()
        self.assertEqual(body["quantities"]["fever_days"], {"span": "তিন দিন", "value": 3, "unit": "days"})

    def test_no_traversal_no_api_docs(self):
        self.assertEqual(self.c.get("/static/..%2F..%2Fconfigs%2Frules.yaml").status_code, 404)
        self.assertEqual(self.c.get("/docs").status_code, 404)
        self.assertEqual(self.c.get("/openapi.json").status_code, 404)

    def test_status_never_leaks_the_key(self):
        r = self.c.get("/api/status")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertNotIn(SECRET, r.text)
        self.assertEqual(body["readers"]["jev"]["status"], "ready")
        self.assertIn("via openrouter", body["readers"]["jev"]["detail"])
        self.assertEqual(len(body["findings"]), len(load_registry()))
        self.assertIn("available", body["decisions"])
        self.assertEqual(r.headers["cache-control"], "no-store")

    def test_scripts_are_served_and_valid(self):
        scripts = self.c.get("/api/scripts").json()["scripts"]
        self.assertGreaterEqual(len(scripts), 8)
        self.assertTrue(all(any(line["speaker"] == "CG" for line in s["lines"]) for s in scripts))


class Guards(unittest.TestCase):
    def setUp(self):
        self.c = client(service())
        self.body = {"reader": "jev", "turns": turns("জ্বর"), "no_patient_data": True}

    def test_no_consent_flag_needed(self):  # consent step removed 22 Dec 2026
        body = {k: v for k, v in self.body.items() if k != "no_patient_data"}
        self.assertNotEqual(self.c.post("/api/score", json=body).status_code, 422)

    def test_host_allow_list(self):  # DNS rebinding
        r = self.c.post("/api/score", json=self.body, headers={"host": "evil.example"})
        self.assertEqual(r.status_code, 400)

    def test_cross_origin_refused(self):
        for headers in ({"origin": "https://evil.example"}, {"sec-fetch-site": "cross-site"}):
            with self.subTest(headers=headers):
                self.assertEqual(self.c.post("/api/score", json=self.body, headers=headers).status_code, 403)
        ok = self.c.post("/api/score", json=self.body,
                         headers={"origin": "http://localhost:8765", "sec-fetch-site": "same-origin"})
        self.assertEqual(ok.status_code, 200)

    def test_json_only_and_size_cap(self):
        r = self.c.post("/api/score", content=b"x", headers={"content-type": "text/plain"})
        self.assertEqual(r.status_code, 415)
        big = {**self.body, "turns": turns("জ্বর")}
        r = self.c.post("/api/score", json=big, headers={"content-length": str(live.MAX_BODY + 1)})
        self.assertEqual(r.status_code, 413)

    def test_other_methods_refused(self):
        self.assertEqual(self.c.delete("/api/score").status_code, 405)

    def test_validation(self):
        cases = {
            "extra field": {**self.body, "admin": True},
            "bad speaker": {**self.body, "turns": [{"speaker": "DR", "text": "x"}]},
            "empty text": {**self.body, "turns": [{"speaker": "CG", "text": "   "}]},
            "text too long": {**self.body, "turns": [{"speaker": "CG", "text": "a" * (live.MAX_TEXT + 1)}]},
            "too many turns": {**self.body, "turns": turns(*["x"] * live.MAX_TURNS)},
            "unknown reader": {**self.body, "reader": "gpt"},
            "bad window": {**self.body, "window": 0},
        }
        for name, body in cases.items():
            with self.subTest(name):
                r = self.c.post("/api/score", json=body)
                self.assertEqual(r.status_code, 422, r.text)
                self.assertEqual(r.json()["error"], "invalid request")

    def test_rate_limit(self):
        c = client(service(rate=2))
        codes = [c.post("/api/score", json=self.body).status_code for _ in range(3)]
        self.assertEqual(codes, [200, 200, 429])


class Scoring(unittest.TestCase):
    def test_readings_quantities_and_locked_decisions(self):
        reader = FakeReader(load_registry())
        c = client(service(reader=reader))
        locked = (None, "default_urgency is not set yet (TODO in configs/)")  # independent of the real rules.yaml
        with mock.patch.object(live.LiveService, "study", return_value=locked):
            r = c.post("/api/score", json={"reader": "jev", "turns": turns("জ্বর তিন দিন ধরে"),
                                           "no_patient_data": True, "seq": 7})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["seq"], 7)
        self.assertEqual(body["readings"]["fever"]["present"], 0.9)
        self.assertEqual(body["quantities"]["fever_days"], {"span": "তিন দিন", "value": 3.0, "unit": "days"})
        self.assertNotIn("fever_days", body["readings"])
        self.assertFalse(body["decision"]["available"])
        self.assertIn("not set yet", body["decision"]["reason"])
        self.assertEqual(body["calls"][0]["model_version"], "fake-1")

    def test_text_is_normalized_and_window_applies(self):
        reader = FakeReader(load_registry())
        c = client(service(reader=reader))
        body = {"reader": "jev", "turns": turns("  জ্বর \n আছে ", "কাশি"), "window": 1, "no_patient_data": True}
        r = c.post("/api/score", json=body)
        self.assertEqual(r.json()["window"], [2, 2])
        self.assertEqual(reader.seen[-1], ["কাশি"])
        c.post("/api/score", json={**body, "window": None})
        self.assertEqual(reader.seen[-1], ["কী সমস্যা?", "জ্বর আছে", "কাশি"])

    def test_reader_not_ready_or_failing(self):
        svc = service()
        del svc.readers["jev"]
        svc.reader_state["jev"] = {"status": "unavailable", "detail": "set OPENROUTER_API_KEY"}
        r = client(svc).post("/api/score", json={"reader": "jev", "turns": turns("x"), "no_patient_data": True})
        self.assertEqual(r.status_code, 503)
        self.assertIn("OPENROUTER_API_KEY", r.json()["error"])
        failing = service(reader=FakeReader(load_registry(), fail=RuntimeError("Jev HTTP 502")))
        r = client(failing).post("/api/score", json={"reader": "jev", "turns": turns("x"), "no_patient_data": True})
        self.assertEqual(r.status_code, 502)
        self.assertIn("Jev HTTP 502", r.json()["error"])

    def test_unexpected_error_is_not_leaked(self):
        svc = service(reader=FakeReader(load_registry(), fail=KeyError("internal detail")))
        c = TestClient(live.create_app(svc, 8765), base_url=BASE, raise_server_exceptions=False)
        with self.assertLogs("triage.live", level="ERROR"):  # logged on the server, not sent to the page
            r = c.post("/api/score", json={"reader": "jev", "turns": turns("x"), "no_patient_data": True})
        self.assertEqual(r.status_code, 500)
        self.assertNotIn("internal detail", r.text)


class SmartReaders(unittest.TestCase):
    def test_lexical_reader_is_always_ready_and_returns_evidence(self):
        c = client(service())
        st = c.get("/api/status").json()["readers"]
        self.assertEqual(st["lexical"]["status"], "ready")
        self.assertEqual(st["jev-smart"]["status"], "ready")
        self.assertEqual(st["laya-smart"]["status"], "unavailable")
        r = c.post("/api/score", json={"reader": "lexical", "turns": turns("তিন দিন ধরে জ্বর, কাশি নেই।"),
                                       "no_patient_data": True})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertGreater(body["readings"]["fever"]["present"], 0.8)
        self.assertGreater(body["readings"]["cough"]["absent"], 0.8)
        self.assertGreater(body["readings"]["rash"]["not_discussed"], 0.8)
        self.assertEqual(body["quantities"]["fever_days"]["value"], 3.0)
        self.assertEqual(body["evidence"]["cough"][0]["polarity"], "absent")

    def test_text_is_nfc_normalized(self):
        import unicodedata
        reader = FakeReader(load_registry())
        c = client(service(reader=reader))
        decomposed = unicodedata.normalize("NFD", "হয়েছে")
        c.post("/api/score", json={"reader": "jev", "turns": turns(decomposed), "no_patient_data": True})
        self.assertEqual(reader.seen[-1][-1], unicodedata.normalize("NFC", "হয়েছে"))


class Decisions(unittest.TestCase):
    """With rules configured (SYNTHETIC fixtures, not clinical), the same call yields decisions."""

    def test_decisions_when_rules_exist(self):
        class FakeStudy:
            registry, rules, params, seed = REG, RULES, PARAMS, 0
            engine = Engine(REG, RULES, PARAMS, n_samples=1000, seed=0)
        svc = service(reader=FakeReader(REG), registry=REG)
        with mock.patch.object(live.LiveService, "study", return_value=(FakeStudy(), None)):
            c = client(svc)
            r = c.post("/api/score", json={"reader": "jev", "turns": turns("hello", "d"), "no_patient_data": True})
            d = r.json()["decision"]
            self.assertTrue(d["available"], d)
            self.assertEqual(d["urgency"], "GO_NOW")                     # only danger sign d: invariant 2
            self.assertIn("go_now:d", d["overrides"])
            self.assertEqual([x["turn"] for x in d["timeline"]], [1, 2])
            self.assertEqual(d["timeline"][-1]["p_urgency"], d["p_urgency"])   # page shows per-turn change
            el = d["expected_loss"]
            self.assertEqual(set(el["urgency"]), set(d["p_urgency"]))
            self.assertEqual(FakeStudy.engine.labels(d["p_isolate"], d["p_urgency"])[1],   # label = lowest loss
                             min(el["urgency"], key=el["urgency"].get))
            self.assertIn(d["next_question"], {"a", "b", "rash", "q", None})
            self.assertTrue(c.get("/api/status").json()["decisions"]["available"])

    def test_no_verdict_until_a_symptom_is_heard(self):
        class Doubtful(FakeReader):
            """As Jev on a bare "হ্যাঁ" (27 Dec 2026): a small doubt on every sign, none of them mentioned."""
            def read(self, turns, fids):
                out, records = super().read(turns, fids)
                for r in out.values():
                    if r.get("not_discussed", 0) > 0.5:
                        r.update(present=0.3, absent=0.05, not_discussed=0.65)
                return out, records
        svc = service()
        svc.readers["jev"] = Doubtful(svc.registry)
        ask = lambda *t: client(svc).post("/api/score", json={"reader": "jev", "turns": turns(*t)}).json()["decision"]  # noqa: E731
        d = ask("হ্যাঁ")
        self.assertEqual((d["urgency"], d["heard"]), ("GO_NOW", False))  # doubts alone add up: the page must not show it
        self.assertIsNotNone(d["next_question"])                         # but the next question is still offered
        d = ask("হ্যাঁ", "convulsions")
        self.assertEqual((d["urgency"], d["heard"]), ("GO_NOW", True))   # a stated danger sign shows at once
        self.assertEqual([x["heard"] for x in d["timeline"]], [False, True])

    def test_a_doubted_sign_is_asked_about_first(self):
        class Unsure(FakeReader):  # as Jev on "শ্বাসকষ্ট এন্ড জ্বর কোনোভাবেই কন্ট্রোল করা যাচ্ছে না" (real call, 27 Dec 2026)
            def read(self, turns, fids):
                out, records = super().read(turns, fids)
                out["breathing_difficulty"] = {"present": 0.36, "absent": 0.03, "not_discussed": 0.61}
                return out, records
        svc = service()
        svc.readers["jev"] = Unsure(svc.registry)
        ask = lambda t: client(svc).post("/api/score", json={"reader": "jev", "turns": t}).json()["decision"]  # noqa: E731
        d = ask(turns("জ্বর"))
        self.assertEqual((d["urgency"], d["fired"], d["next_question"]), ("GO_NOW", [], "breathing_difficulty"))
        self.assertEqual(d["unsure_about"], "breathing_difficulty")      # the page shows "Not sure yet"
        d = ask([*turns("জ্বর"), {"speaker": "HW", "text": "বাচ্চার কি শ্বাস নিতে কষ্ট হচ্ছে?"}, {"speaker": "CG", "text": "জানি না"}])
        self.assertNotEqual(d["next_question"], "breathing_difficulty")  # asked once, never twice
        self.assertIsNone(d["unsure_about"])                             # asked and still in doubt: GO_NOW stands
        self.assertEqual([x["unsure_about"] for x in d["timeline"]], ["breathing_difficulty", None])
        d = ask(turns("convulsions"))
        self.assertNotEqual(d["next_question"], "breathing_difficulty")  # a recorded danger sign: the usual order
        self.assertIsNone(d["unsure_about"])                             # and GO_NOW at once

    def test_a_misread_greeting_does_not_stay_for_the_whole_call(self):
        class Misread(FakeReader):  # as Jev on "হ্যাঁ আমরা ।" and the lines after it (real call, 27 Dec 2026)
            later = 1.0
            def read(self, turns, fids):
                out, records = super().read(turns, fids)
                nd = 0.57 if len(turns) == 2 else self.later
                out["convulsions"] = {"present": 1 - nd, "absent": 0.0, "not_discussed": nd}
                return out, records
        reader = Misread(load_registry())
        ask = lambda **kw: client(service(reader=reader)).post("/api/score", json={  # noqa: E731
            "reader": "jev", "turns": turns("হ্যাঁ আমরা ।", "জ্বর"), **kw}).json()["decision"]
        self.assertEqual(ask()["findings"]["convulsions"], "not_discussed")
        self.assertEqual(ask(window=2)["findings"]["convulsions"], "present")  # part of the call: its words may be gone
        reader.later = 0.8
        self.assertEqual(ask()["findings"]["convulsions"], "present")          # not sure: a danger sign stays

    def test_doubts_name_the_sign_that_raised_the_urgency(self):
        read = lambda p: {"present": p, "absent": 0.0, "not_discussed": 1 - p}  # noqa: E731
        rules = {"urgency_rules": [{"when": {f: "present"}} for f in ("convulsions", "bleeding", "fast_breathing", "rash")]}
        record = {"findings": dict.fromkeys(("convulsions", "bleeding", "fast_breathing", "cough"), "not_discussed") | {"rash": "present"},
                  "readings": {"convulsions": read(0.32), "bleeding": read(0.01), "fast_breathing": read(0.1),
                               "cough": read(0.5), "rash": read(0.9), "age": {"span": None}}}
        self.assertEqual(live.urgency_doubts(rules, record), ["convulsions", "fast_breathing"])

    def test_a_vague_mention_counts_as_heard(self):
        record = {"findings": {"convulsions": "not_discussed"},
                  "readings": {"convulsions": {"present": 0.3, "absent": 0.3, "not_discussed": 0.4}, "age": {"span": None}}}
        self.assertTrue(live.symptom_heard(record))

    def test_a_question_group_offers_only_signs_not_answered_yet(self):
        svc = client(service())
        ask = lambda *t: svc.post("/api/score", json={"reader": "lexical", "turns": list(t), "no_patient_data": True}).json()["decision"]  # noqa: E731
        first = [{"speaker": "CG", "text": "তিন দিন ধরে জ্বর।"}]
        before = ask(*first)["next_question_members"]
        self.assertEqual(before[0], "convulsions")
        after = ask(*first, {"speaker": "HW", "text": "বাচ্চার কি খিঁচুনি হয়েছে?"}, {"speaker": "CG", "text": "না।"})
        self.assertEqual(after["next_question_members"], before[1:])
        asked = {f["id"]: f["question_bn"] for f in svc.get("/api/status").json()["findings"]}
        self.assertEqual([f for f, q in asked.items() if not q], [])  # every question has a spoken wording

    def test_a_question_already_put_to_the_caregiver_is_not_suggested_again(self):
        svc = client(service())
        ask = lambda *t: svc.post("/api/score", json={"reader": "lexical", "turns": list(t), "no_patient_data": True}).json()["decision"]  # noqa: E731
        first = {"speaker": "CG", "text": "তিন দিন ধরে জ্বর।"}
        for question in ("বাচ্চার কি খিঁচুনি হয়েছে?", "বাচ্চার কি খিঁচুনি হয়েছে।"):  # typed, and as speech recognition writes it
            d = ask(first, {"speaker": "HW", "text": question}, {"speaker": "CG", "text": "কী বললেন?"})
            self.assertEqual(d["findings"]["convulsions"], "not_discussed")  # the answer said nothing
            self.assertNotIn("convulsions", [d["next_question"], *d["next_question_members"]])


class MedicineOnly(unittest.TestCase):
    """A real call: the child vomits the fever syrup. That is not the danger sign "vomits everything"."""

    def ask(self, text):
        class TwoYearOld(FakeReader):  # the fake otherwise reads "তিন দিন" as the age too: a baby, so GO_NOW anyway
            def read(self, turns, fids):
                out, records = super().read(turns, fids)
                return {**out, "age": {"span": "দুই বছর"}}, records
        c = client(service(reader=TwoYearOld(load_registry())))
        return c.post("/api/score", json={"reader": "jev", "turns": turns("তিন দিন ধরে জ্বর।", text)}).json()

    def test_vomiting_only_the_medicine_is_asked_about_not_urgent(self):
        r = self.ask("নাপার সিরাপটা খাওয়ানো যাচ্ছে না। vomits_everything persistent_vomiting")
        self.assertEqual(r["readings"]["vomits_everything"]["present"], 0.0)
        self.assertAlmostEqual(r["readings"]["vomits_everything"]["not_discussed"], 0.95)  # held open, never absent
        d = r["decision"]
        self.assertEqual(d["p_urgency"], self.ask("নাপার সিরাপটা খাওয়ানো যাচ্ছে না।")["decision"]["p_urgency"])  # as if never said
        self.assertEqual(d["fired"], [])
        self.assertIn("medicine_only:vomits_everything", d["overrides"])
        self.assertEqual(d["findings"]["vomits_everything"], "not_discussed")
        self.assertIn("vomits_everything", [d["next_question"], *d["next_question_members"]])  # the health worker asks

    def test_words_count_only_at_a_word_start(self):
        cg = lambda text: [{"speaker": "CG", "text": text}]  # noqa: E731
        self.assertTrue(live.medicine_only(cg("নাপার সিরাপটা খাওয়ানো যাচ্ছে না। কোম্পানির বুঝতে পেরেছি।")))  # the real call
        self.assertFalse(live.medicine_only(cg("সিরাপটা খাওয়ানো যাচ্ছে না, পানিও খাচ্ছে না।")))

    def test_vomiting_food_too_is_still_a_danger_sign(self):
        d = self.ask("সিরাপ দিলাম, কিন্তু যা খায় সব vomits_everything")["decision"]
        self.assertEqual(d["urgency"], "GO_NOW")
        self.assertIn("URG-PH-4", [f["id"] for f in d["fired"]])
        self.assertFalse([o for o in d["overrides"] if o.startswith("medicine_only")])


class FiredRules(unittest.TestCase):
    """B1: the rules behind each decision, on the real configs (offline lexical reader)."""

    def score(self, text):
        c = client(service())
        r = c.post("/api/score", json={"reader": "lexical", "turns": [{"speaker": "CG", "text": text}],
                                       "no_patient_data": True})
        return r.json()["decision"]

    def test_reference_call(self):  # build plan, section 10
        d = self.score("আমার বাচ্চার তিন দিন ধরে জ্বর, গায়ে লাল দানা উঠেছে, কাশিও আছে। খিঁচুনি হয়নি।")
        ids = [f["id"] for f in d["fired"]]
        self.assertEqual(ids, ["ISO-PH-1", "URG-PH-13"])
        self.assertEqual((d["isolate"], d["urgency"]), (True, "GO_NOW"))
        iso, urg = d["fired"]
        self.assertIsNone(iso["then"])
        self.assertEqual((urg["then"], urg["source"]["printed_page"]), ("GO_NOW", 20))
        self.assertIn("quote", urg["source"])

    def test_one_danger_sign(self):
        d = self.score("বাচ্চার খিঁচুনি হয়েছে।")
        self.assertEqual([f["id"] for f in d["fired"]], ["URG-PH-1"])
        self.assertEqual(d["urgency"], "GO_NOW")

    def test_unknown_number_never_fires(self):
        rules = {"isolate_rules": [], "urgency_rules": [{"id": "U", "when": {"fever": "present", "age": {"<": 3}},
                                                         "then": "GO_NOW"}]}
        fired = lambda age: [r["id"] for r in live.fired_rules(rules, {"fever": "present"}, {"age": age})]  # noqa: E731
        self.assertEqual(fired(None), [])
        self.assertEqual(fired(2), ["U"])
        self.assertEqual(fired(3), [])
        self.assertEqual(live.fired_rules(rules, {"fever": "absent"}, {"age": 1}), [])


class RulesEditor(unittest.TestCase):
    """Settings > Clinical rules: invalid YAML is refused and leaves the file untouched."""

    def test_save_validates_before_writing(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "rules.yaml"
            original = live.RULES_FILE.read_text(encoding="utf-8")
            path.write_text(original, encoding="utf-8")
            with mock.patch.object(live, "RULES_FILE", path):
                c = client(service())
                self.assertEqual(c.get("/api/rules").json()["text"], original)
                bad = original.replace("when: {convulsions: present}", "when: {no_such_finding: present}")
                r = c.post("/api/rules", json={"text": bad})
                self.assertEqual(r.status_code, 422)
                self.assertIn("unknown finding", r.json()["error"])
                self.assertEqual(c.post("/api/rules", json={"text": "[unclosed"}).status_code, 422)
                self.assertEqual(path.read_text(encoding="utf-8"), original)
                self.assertFalse(path.with_name("rules.yaml.tmp").exists())
                good = original.replace("value: 0.7", "value: 0.75")
                r = c.post("/api/rules", json={"text": good})
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(path.read_text(encoding="utf-8"), good)


class SpeechToText(unittest.TestCase):
    """/api/stt: WAV only, known engines, each engine's text or error returned. No consent header needed."""

    def test_guards_and_results(self):
        from triage import speech
        wav = speech.write_wav(__import__("numpy").zeros(1600), 16000)
        c = client(service())
        url = "/api/stt?engine=groq-whisper-v3&compare=gemini-transcribe"
        hdr = {"Content-Type": "audio/wav", "X-No-Patient-Data": "true"}
        self.assertEqual(c.post(url, content=b"not a wav file", headers=hdr).status_code, 422)
        self.assertEqual(c.post("/api/stt?engine=nope", content=wav, headers=hdr).status_code, 422)
        self.assertEqual(c.post(url, json={"x": 1}).status_code, 415)  # JSON is not audio

        def fake(audio, engine, bias, cache_prefix=""):
            if engine == "gemini-transcribe":
                raise RuntimeError("daily quota exhausted")
            return {"text": "জ্বর আছে", "engine": engine}
        with mock.patch.object(speech, "transcribe", side_effect=fake):
            r = c.post(url, content=wav, headers=hdr)
        self.assertEqual(r.status_code, 200, r.text)
        main, other = r.json()["results"]
        self.assertEqual((main["engine"], main["text"]), ("groq-whisper-v3", "জ্বর আছে"))
        self.assertIn("quota", other["error"])                         # reported, not hidden

    def test_auto_gemini_first_groq_when_it_fails_or_is_late(self):
        import time as _time
        from triage import speech
        wav = speech.write_wav(__import__("numpy").zeros(1600), 16000)
        svc = service()
        c = client(svc)
        hdr = {"Content-Type": "audio/wav"}
        state = {"gemini": "ok"}

        def fake(audio, engine, bias, cache_prefix=""):
            if engine == "gemini-transcribe":
                if state["gemini"] == "fail":
                    raise RuntimeError("HTTP 429 from x: quota")
                if state["gemini"] == "slow":
                    _time.sleep(0.5)
            return {"text": engine, "engine": engine}

        def ask():
            r = c.post("/api/stt?engine=auto", content=wav, headers=hdr)
            self.assertEqual(r.status_code, 200, r.text)
            return r.json()
        keys = {"GEMINI_API_KEY": "g", "GROQ_API_KEY": "q"}
        with mock.patch.dict(os.environ, keys), mock.patch.object(speech, "transcribe", side_effect=fake), \
                mock.patch.object(live, "AUTO_WAIT_S", 0.1):
            self.assertEqual(ask()["results"][0]["engine"], "gemini-transcribe")
            state["gemini"] = "fail"
            body = ask()
            self.assertEqual(body["results"][0]["engine"], "groq-whisper-v3")
            self.assertIn("quota", body["skipped"][0]["error"])
            state["gemini"] = "ok"  # recovered, but still resting: Groq first for AUTO_REST_S
            self.assertEqual(ask()["results"][0]["engine"], "groq-whisper-v3")
            self.assertEqual(c.get("/api/status").json()["stt_auto"]["active"], "groq-whisper-v3")
            svc.auto_rest_until = 0.0
            state["gemini"] = "slow"
            body = ask()
            self.assertEqual(body["results"][0]["engine"], "groq-whisper-v3")
            self.assertIn("slower", body["skipped"][0]["error"])
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "", "GROQ_API_KEY": ""}):
            self.assertIn("no speech-to-text key", ask()["results"][0]["error"])


class Uploads(unittest.TestCase):
    """/api/upload: audio only, transcription by piece, deletion. Audio is generated tones."""
    HDR = {"Content-Type": "application/octet-stream", "X-No-Patient-Data": "true"}

    def setUp(self):
        from triage import localasr
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "up"
        for target, name, kw in ((live, "UPLOADS", {"new": self.dir}),
                                 (localasr, "cuts", {"return_value": [(0.1, 0.5), (0.6, 0.9)]})):
            patch = mock.patch.object(target, name, **kw)
            patch.start()
            self.addCleanup(patch.stop)
        self.c = client(service(rate=1))

    @staticmethod
    def tone(rate=8000, seconds=1.0):
        import numpy as np
        from triage.speech import write_wav
        return write_wav(0.3 * np.sin(np.arange(int(rate * seconds)) * 0.3), rate)

    def upload(self):
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg not installed")
        r = self.c.post("/api/upload", content=self.tone(), headers=self.HDR)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def test_refused_uploads_leave_nothing_behind(self):
        self.assertEqual(self.c.post("/api/upload", json={}).status_code, 415)
        big = {**self.HDR, "content-length": str(live.MAX_UPLOAD + 1)}
        self.assertEqual(self.c.post("/api/upload", content=b"x", headers=big).status_code, 413)
        if shutil.which("ffmpeg"):
            playlist = b"#EXTM3U\n#EXTINF:1,\nC:/Windows/win.ini\n"  # would make ffmpeg open another file
            for body in (b"not audio", playlist):
                r = self.c.post("/api/upload", content=body, headers=self.HDR)
                self.assertEqual(r.status_code, 422, r.text)
        self.assertEqual(list(self.dir.glob("*")), [])

    def test_upload_play_transcribe_delete(self):
        from triage import localasr, speech
        up = self.upload()
        self.assertAlmostEqual(up["seconds"], 1.0, places=1)
        self.assertEqual(up["segments"], [[0.1, 0.5], [0.6, 0.9]])
        self.assertEqual([f.name for f in (self.dir / up["id"]).iterdir()], ["audio.wav"])  # the original is not kept
        x, rate = speech.read_wav(self.c.get(f"/api/uploads/{up['id']}/audio").content)
        self.assertEqual(rate, 16000)
        url = f"/api/uploads/{up['id']}/stt"
        body = {"start": 0.1, "end": 0.5, "engine": "local-conformer", "no_patient_data": True}
        with mock.patch.object(localasr, "transcribe", return_value="জ্বর আছে") as tr, \
                mock.patch.object(speech, "cached_call") as cache:
            for _ in range(3):  # the local engine is free: the rate limit (1 a minute here) does not apply
                r = self.c.post(url, json=body)
                self.assertEqual(r.json()["results"][0]["text"], "জ্বর আছে", r.text)
            self.assertAlmostEqual(len(speech.read_wav(tr.call_args.args[0])[0]) / 16000, 0.4, places=2)
            cache.assert_not_called()  # nothing of the recording is written to cache/ or logs/
        for bad in ({"engine": "nope"}, {"end": 0.1}, {"end": 100}):
            self.assertEqual(self.c.post(url, json={**body, **bad}).status_code, 422, bad)
        self.assertEqual(self.c.post("/api/uploads/delete", json={"id": up["id"]}).json(), {"deleted": 1})
        self.assertEqual(self.c.get(f"/api/uploads/{up['id']}/audio").status_code, 404)

    def test_ids_cannot_leave_the_upload_folder(self):
        self.upload()
        self.assertEqual(self.c.post("/api/uploads/delete", json={"id": "../up"}).status_code, 422)
        self.assertIn(self.c.get("/api/uploads/..%2F..%2Fsecret/audio").status_code, (404, 422))
        self.assertEqual(self.c.post("/api/uploads/delete", json={}).json(), {"deleted": 1})

    def test_missing_model_is_explained(self):
        from triage import localasr
        with mock.patch.dict("os.environ", {"LOCAL_ASR_DIR": str(self.dir / "none")}):
            self.assertIn("unavailable: ", self.c.get("/api/status").json()["stt"]["local-conformer"])
            with self.assertRaises(RuntimeError):
                localasr.transcribe(self.tone())


class LocalAsr(unittest.TestCase):
    def test_short_pauses_are_joined_up_to_the_limit(self):
        from triage.localasr import join
        self.assertEqual(join([(0, 2), (2.3, 4), (6, 7)]), [(0, 4), (6, 7)])
        self.assertEqual(join([(0, 10), (10.2, 16)]), [(0, 10), (10.2, 16)])
        self.assertEqual(join([]), [])


class PaidReader(FakeReader):
    """A remote reader that reports a cost per new call, like Jev."""
    remote = True

    def __init__(self, registry, cost):
        super().__init__(registry)
        self.cost = cost

    def read(self, turns, fids):
        readings, records = super().read(turns, fids)
        return readings, [{**records[0], "cost_usd": self.cost}]


class DailyCap(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.spend_file = self.tmp / "spend.json"
        for p in (mock.patch.object(live, "SPEND_FILE", self.spend_file),
                  mock.patch.dict("os.environ", {"TRIAGE_DAILY_CAP_USD": "0.10"}),
                  # decisions() would re-read the call and charge again: no rules here
                  mock.patch.object(live.LiveService, "study", return_value=(None, "no rules in this test"))):
            p.start()
            self.addCleanup(p.stop)

    def post(self, c, reader="jev"):
        return c.post("/api/score", json={"reader": reader, "turns": turns("জ্বর"), "no_patient_data": True})

    def test_cap_refuses_the_call_with_402(self):
        fake = PaidReader(load_registry(), cost=0.10)
        c = client(service(reader=fake))
        self.assertEqual(self.post(c).status_code, 200)
        r = self.post(c)
        self.assertEqual(r.status_code, 402)
        self.assertEqual(r.json()["error"], "daily spending cap reached: $0.10 of $0.10 spent today (UTC). "
                                            "Raise TRIAGE_DAILY_CAP_USD in .env and restart, or wait until tomorrow.")
        self.assertEqual(len(fake.seen), 1)  # refused before any call to the reader

    def test_spend_accumulates_and_survives_a_restart(self):
        c = client(service(reader=PaidReader(load_registry(), cost=0.04)))
        self.assertEqual(self.post(c).status_code, 200)
        self.assertEqual(self.post(c).status_code, 200)
        self.assertAlmostEqual(json.loads(self.spend_file.read_text())["usd"], 0.08)
        restarted = service(reader=PaidReader(load_registry(), cost=0.04))  # a new process, same file
        self.assertEqual(restarted.status()["spend"], {"today_usd": 0.08, "cap_usd": 0.10})
        c2 = client(restarted)
        self.assertEqual(self.post(c2).status_code, 200)  # 0.08 < 0.10: the call that crosses the cap is allowed
        self.assertEqual(self.post(c2).status_code, 402)  # 0.12 >= 0.10

    def test_a_new_day_starts_at_zero(self):
        self.spend_file.write_text(json.dumps({"date": "2000-01-01", "usd": 9.0}))
        svc = service(reader=PaidReader(load_registry(), cost=0.05))
        self.assertEqual(svc.status()["spend"]["today_usd"], 0.0)
        self.assertEqual(self.post(client(svc)).status_code, 200)
        saved = json.loads(self.spend_file.read_text())
        self.assertEqual(saved["date"], datetime.now(timezone.utc).date().isoformat())
        self.assertAlmostEqual(saved["usd"], 0.05)

    def test_non_remote_readers_are_never_capped(self):
        self.spend_file.write_text(json.dumps({"date": datetime.now(timezone.utc).date().isoformat(), "usd": 5.0}))
        svc = service(reader=PaidReader(load_registry(), cost=0.0))
        svc.readers["lexical"] = FakeReader(svc.registry)  # remote is False
        self.assertEqual(self.post(client(svc), reader="lexical").status_code, 200)
        self.assertEqual(self.post(client(svc), reader="jev").status_code, 402)  # the same spend caps jev


class Scripts(unittest.TestCase):
    def test_bad_expectation_fails_at_startup(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.yaml"
            p.write_text("version: t\nscripts:\n  - id: x\n    title: x\n    variant: bangla\n    tags: []\n"
                         "    lines:\n      - {speaker: CG, text: hi, expect: {fever: maybe}}\n"
                         "    source: {author: t}\n    status: PENDING_CLINICIAN_REVIEW\n", encoding="utf-8")
            with self.assertRaises(ConfigError):
                live.load_scripts(load_registry(), p)


if __name__ == "__main__":
    unittest.main()


class DemoCalls(unittest.TestCase):
    """/api/calls: the ranked real-call library, read only from the cleaned folder; calls without audio are left out."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        rows = [("aaaaaaaaaaa_01", "BD", "Seasonal_Fever", 5, True), ("bbbbbbbbbbb_01", "BD", "Dengue", 3, True),
                ("ccccccccccc_02", "BD", "Dengue", 9, True), ("ddddddddddd_01", "Kolkata", "Dengue", 10, True),
                ("eeeeeeeeeee_01", "BD", "Dengue", 10, False)]
        with open(self.dir / "demo_labels.jsonl", "w", encoding="utf-8") as f:
            for cid, region, cat, score, audio in rows:
                rel = f"{region}/{cat}/audio/{cid}.mp3"
                if audio:
                    (self.dir / rel).parent.mkdir(parents=True, exist_ok=True)
                    (self.dir / rel).write_bytes(b"ID3" + bytes(range(256)) * 4)
                f.write(json.dumps({"id": cid, "region": region, "category": cat, "score": score, "turns": 4,
                                    "duration_sec": 30.0, "audio_file": rel, "summary": "s", "child": False,
                                    "reason": "r", "lines": [{"start": 1.0, "end": 2.0, "speaker": "CG", "text": "জ্বর"}]}) + "\n")
        p = mock.patch.object(live, "DEMO_CALLS", self.dir)
        p.start()
        self.addCleanup(p.stop)
        self.c = client(service())

    def test_ranked_and_only_with_audio(self):
        body = self.c.get("/api/calls").json()
        self.assertEqual([x["id"] for x in body["calls"]], ["ccccccccccc_02", "bbbbbbbbbbb_01", "aaaaaaaaaaa_01", "ddddddddddd_01"])
        self.assertNotIn("lines", body["calls"][0])
        self.assertEqual(self.c.get("/api/calls/ccccccccccc_02").json()["lines"][0]["speaker"], "CG")
        self.assertEqual(self.c.get("/api/calls/eeeeeeeeeee_01").status_code, 404)  # audio not downloaded

    def test_audio_and_bad_ids(self):
        r = self.c.get("/api/calls/ccccccccccc_02/audio", headers={"Range": "bytes=0-9"})
        self.assertEqual((r.status_code, len(r.content)), (206, 10))  # seeking needs Range requests
        self.assertEqual(r.headers["content-type"], "audio/mpeg")
        for bad in ("..%2F..%2Fsecret_01", "x_1", "eeeeeeeeeee_01"):
            self.assertIn(self.c.get(f"/api/calls/{bad}/audio").status_code, (404, 422), bad)

    def test_not_configured(self):
        # the raw dataset still holds callers' names: naming it in .env must not make the app serve it
        with mock.patch.object(live, "DEMO_CALLS", self.dir / "none"), mock.patch.dict(os.environ, {"DEMO_CALLS_DIR": str(self.dir)}):
            self.assertEqual(self.c.get("/api/calls").json(), {"calls": [], "configured": False})


class Rooms(unittest.TestCase):
    """Two-person call rooms: two roles, the speaker of a turn is the sender's role, strangers are refused."""

    def setUp(self):
        self.c = client(service())

    def test_call_between_two_roles(self):
        a = self.c.post("/api/room", json={"role": "HW"}).json()
        self.assertRegex(a["code"], r"^\d{4}$")
        url = f"/api/room/{a['code']}"
        self.assertEqual(self.c.post(f"{url}/join", json={"role": "HW"}).status_code, 409)  # taken
        b = self.c.post(f"{url}/join", json={"role": "CG"}).json()
        self.assertEqual((a["creator"], b["creator"], b["role"]), ("HW", "HW", "CG"))  # the creator makes the WebRTC offer
        self.c.post(f"{url}/send", json={"token": a["token"], "kind": "signal", "data": {"type": "offer", "sdp": "x"}})
        self.c.post(f"{url}/send", json={"token": b["token"], "kind": "turn", "text": "  তিন দিন   জ্বর "})
        ev = self.c.get(f"{url}/events", params={"token": a["token"], "after": 0}).json()
        self.assertEqual((ev["role"], ev["creator"], ev["roles"]), ("HW", "HW", ["CG", "HW"]))
        self.assertEqual([(e["kind"], e["from"]) for e in ev["events"]], [("join", "CG"), ("signal", "HW"), ("turn", "CG")])
        self.assertEqual(ev["events"][2]["text"], "তিন দিন জ্বর")
        later = self.c.get(f"{url}/events", params={"token": b["token"], "after": 2}).json()
        self.assertEqual([e["n"] for e in later["events"]], [2])

    def test_refusals(self):
        a = self.c.post("/api/room", json={"role": "CG"}).json()
        url = f"/api/room/{a['code']}"
        stranger = "0" * 32
        self.assertEqual(self.c.get(f"{url}/events", params={"token": stranger}).status_code, 403)
        self.assertEqual(self.c.post(f"{url}/send", json={"token": stranger, "kind": "turn", "text": "x"}).status_code, 403)
        self.assertEqual(self.c.post(f"{url}/send", json={"token": a["token"], "kind": "turn", "text": "   "}).status_code, 422)
        self.assertEqual(self.c.post(f"{url}/send", json={"token": a["token"], "kind": "turn", "text": "x", "speaker": "HW"}).status_code, 422)
        self.assertEqual(self.c.post("/api/room/9999/join", json={"role": "HW"}).status_code, 404)
        self.assertEqual(self.c.post("/api/room", json={"role": "DR"}).status_code, 422)

    def test_wifi_address_allowed_only_with_lan(self):
        r = self.c.get("/api/health", headers={"host": "192.168.1.20:8600"})
        self.assertEqual(r.status_code, 400)
        lan = TestClient(live.create_app(service(), 8600, lan_ip="192.168.1.20"), base_url="https://192.168.1.20:8600")
        self.assertEqual(lan.get("/api/health").status_code, 200)
        self.assertEqual(lan.get("/api/status").json()["lan_url"], "https://192.168.1.20:8600/")
        self.assertIsNone(self.c.get("/api/status").json()["lan_url"])
        body = {"role": "HW"}
        self.assertEqual(lan.post("/api/room", json=body, headers={"origin": "https://192.168.1.20:8600"}).status_code, 200)
        self.assertEqual(lan.post("/api/room", json=body, headers={"origin": "https://evil.example"}).status_code, 403)

    def test_the_pages_own_question_is_never_the_caregivers_answer(self):
        # two laptops in one room: the caregiver's microphone also heard the health worker
        svc = service(reader=(fake := FakeReader(load_registry())))
        asked = svc.questions()["convulsions"]
        spoken = []
        fake.read, read = lambda turns, fids: (spoken.append([t["speaker"] for t in turns]), read(turns, fids))[1], fake.read
        heard = [{"speaker": "CG", "text": "জ্বর আছে"}, {"speaker": "CG", "text": asked.replace("?", "।")}]
        client(svc).post("/api/score", json={"reader": "jev", "turns": heard})
        self.assertEqual(spoken[0], ["CG", "HW"])
        yes = [heard[0], {"speaker": "CG", "text": asked.replace(" কি ", " ")}]  # "বাচ্চার খিঁচুনি হয়েছে": an answer
        client(svc).post("/api/score", json={"reader": "jev", "turns": yes})
        self.assertEqual(spoken[-1], ["CG", "CG"])
        d = client(svc).post("/api/score", json={"reader": "jev", "turns": heard[1:]}).json()["decision"]
        self.assertEqual((d["available"], d["heard"]), (False, False))  # nothing said yet: the page shows no level

    def test_public_host_needs_the_password(self):
        host = "triage.onrender.com"
        with self.assertRaises(SystemExit):
            live.create_app(service(), 8765, public_host=host)
        web = TestClient(live.create_app(service(), 8765, public_host=host, password="পাস:word"), base_url=f"https://{host}")
        self.assertEqual(web.get("/api/health").status_code, 200)  # the host's probe has no password
        for path in ("/", "/lab", "/api/status", "/api/calls", "/static/hw-core.js"):
            r = web.get(path)
            self.assertEqual(r.status_code, 401, path)
            self.assertIn("Basic", r.headers["www-authenticate"])
        body = {"role": "HW"}
        self.assertEqual(web.post("/api/room", json=body).status_code, 401)
        for bad in ("Basic", "Basic !", "Basic eA==", "Bearer x"):
            self.assertEqual(web.get("/", headers={"authorization": bad}).status_code, 401, bad)
        self.assertEqual(web.get("/", auth=("anyone", "wrong")).status_code, 401)
        web.auth = ("anyone", "পাস:word".encode())
        self.assertEqual(web.get("/").status_code, 200)
        self.assertEqual(web.get("/api/status").json()["lan_url"], f"https://{host}/")
        self.assertEqual(web.post("/api/room", json=body, headers={"origin": f"https://{host}"}).status_code, 200)
        self.assertEqual(web.post("/api/room", json=body, headers={"origin": "https://evil.example"}).status_code, 403)
        self.assertEqual(web.get("/", headers={"host": "evil.example"}).status_code, 400)
