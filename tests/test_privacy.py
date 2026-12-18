"""Call-text retention and log privacy (build plan B4, B7). No network: provider HTTP is mocked and
every cache and log path points into a temp folder."""
import io
import json
import os
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from test_live import client
from triage import cache, live

SENTINEL = "আমার মেয়ের জ্বর তিন দিন ধরে"  # a caregiver's words: must never reach logs/ or a response
WAV = b"RIFF\x00\x00\x00\x00WAVE" + b"\x00" * 64


def http_error(code, body):
    return urllib.error.HTTPError("https://example.invalid/", code, "error", {}, io.BytesIO(body))


class Privacy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        for p in (mock.patch.object(cache, "CACHE_DIR", self.tmp / "cache"),
                  mock.patch.object(cache, "LOG_PATH", self.tmp / "calls.jsonl"),
                  mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-test-secret-value"})):
            p.start()
            self.addCleanup(p.stop)
        self.svc = live.LiveService(use_laya=False, rate_per_minute=600)  # Jev is set up from the env above
        self.log_text = lambda: (self.tmp / "calls.jsonl").read_text(encoding="utf-8")

    def test_purge_removes_only_old_live_entries(self):
        old = self.tmp / "cache" / "live-jev" / "ab" / "old.json"
        new = self.tmp / "cache" / "live-jev" / "ab" / "new.json"
        research = self.tmp / "cache" / "jev" / "ab" / "research.json"
        for p in (old, new, research):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("{}", encoding="utf-8")
        past = time.time() - 13 * 3600
        os.utime(old, (past, past))
        os.utime(research, (past, past))
        self.assertEqual(cache.purge_expired(hours=12), 1)
        self.assertFalse(old.exists())
        self.assertTrue(new.exists())
        self.assertTrue(research.exists())  # research replays use cache/jev and are never purged

    def test_retention_hours_come_from_the_environment(self):
        f = self.tmp / "cache" / "live-jev" / "ab" / "two-hours.json"
        f.parent.mkdir(parents=True)
        f.write_text("{}", encoding="utf-8")
        past = time.time() - 2 * 3600
        os.utime(f, (past, past))
        with mock.patch.dict(os.environ, {"TRIAGE_CACHE_HOURS": "1"}):
            self.assertEqual(cache.purge_expired(), 1)

    def test_jev_error_echo_stays_out_of_logs_and_responses(self):
        echo = json.dumps({"error": {"message": "invalid request", "input": {"state": [SENTINEL]}}}).encode()
        body = {"reader": "jev", "no_patient_data": True, "turns": [{"speaker": "CG", "text": SENTINEL}]}
        with mock.patch("triage.adapters.urllib.request.urlopen", side_effect=http_error(400, echo)), \
                self.assertLogs("triage.live", "WARNING") as logs:
            r = client(self.svc).post("/api/score", json=body)
        self.assertEqual(r.status_code, 502)
        self.assertIn("Jev HTTP 400: invalid request", r.json()["error"])
        self.assertNotIn(SENTINEL, r.text)
        self.assertNotIn(SENTINEL, "\n".join(logs.output))
        self.assertNotIn(SENTINEL, self.log_text())

    def test_stt_error_echo_stays_out_of_logs_and_responses(self):
        echo = json.dumps({"error": {"message": "bad audio", "input": SENTINEL}}).encode()
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk-test"}), \
                mock.patch("triage.speech.urllib.request.urlopen", side_effect=http_error(400, echo)):
            r = client(self.svc).post("/api/stt?engine=groq-whisper-v3&bias=false", content=WAV,
                                      headers={"x-no-patient-data": "true", "content-type": "audio/wav"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("bad audio", r.text)
        self.assertNotIn(SENTINEL, r.text)
        self.assertNotIn(SENTINEL, self.log_text())

    def test_transcript_is_cached_but_not_logged(self):
        cache.cached_call("live-stt-groq-whisper-v3", {"audio": "x"},
                          lambda req: ({"text": SENTINEL}, {"model": "whisper"}))
        self.assertNotIn(SENTINEL, self.log_text())
        cached = next((self.tmp / "cache").rglob("*.json")).read_text(encoding="utf-8")
        self.assertIn(SENTINEL, cached)


if __name__ == "__main__":
    unittest.main()
