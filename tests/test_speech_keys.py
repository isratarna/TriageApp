"""Comma-separated API keys: a rejected or rate-limited key gives way to the next; other errors do not."""
import os
import unittest
from unittest import mock

from triage import speech


class KeyList(unittest.TestCase):
    def setUp(self):
        speech._first.clear()

    def send_with(self, bad):
        tried = []

        def send(key, retry_429):
            tried.append((key, retry_429))
            if key in bad:
                raise RuntimeError(bad[key])
            return key
        return send, tried

    def test_moves_past_bad_keys_and_remembers_the_good_one(self):
        with mock.patch.dict(os.environ, {"K": "a, b ,c"}):
            send, tried = self.send_with({"a": "HTTP 401 from x: API key not valid", "b": "HTTP 429 from x: slow down"})
            self.assertEqual(speech._with_key("K", send), "c")
            self.assertEqual(tried, [("a", False), ("b", False), ("c", False)])  # spare keys: no waiting on 429
            send, tried = self.send_with({})
            self.assertEqual(speech._with_key("K", send), "c")  # starts from the key that worked
            self.assertEqual(tried, [("c", False)])

    def test_other_errors_and_the_last_key_raise(self):
        with mock.patch.dict(os.environ, {"K": "a,b"}):
            send, _ = self.send_with({"a": "cannot reach x: timed out"})
            self.assertRaisesRegex(RuntimeError, "cannot reach", speech._with_key, "K", send)
            send, _ = self.send_with({"a": "HTTP 401 a", "b": "HTTP 401 b"})
            self.assertRaisesRegex(RuntimeError, "401 b", speech._with_key, "K", send)

    def test_one_key_keeps_429_retries(self):
        with mock.patch.dict(os.environ, {"K": "only"}):
            send, tried = self.send_with({})
            speech._with_key("K", send)
            self.assertEqual(tried, [("only", True)])
        with mock.patch.dict(os.environ, {"K": " , "}):
            self.assertRaisesRegex(RuntimeError, "not set", speech._with_key, "K", lambda k, r: k)


if __name__ == "__main__":
    unittest.main()
