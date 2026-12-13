"""Checks that gemini() moves to the backup model when the main one fails. Run: python -m unittest"""
import os, unittest
from unittest import mock
import requests
import brief

os.environ.setdefault("GEMINI_API_KEY", "test")


def reply(status, text='{"ok": true}'):
    r = mock.Mock(status_code=status)
    r.json.return_value = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    r.raise_for_status.side_effect = requests.HTTPError(str(status)) if status >= 400 else None
    return r


class Fallback(unittest.TestCase):
    def run_with(self, *effects):
        with mock.patch.object(brief.requests, "post", side_effect=list(effects)) as post:
            out = brief.gemini("main", "backup", "prompt")
        return out, [c.args[0].split("/")[-1] for c in post.call_args_list]

    def test_overloaded_main_uses_backup(self):
        for status in (429, 500, 503):
            out, urls = self.run_with(reply(status), reply(200))
            self.assertEqual(out, ({"ok": True}, "backup"), status)
            self.assertEqual(urls, ["main:generateContent", "backup:generateContent"])

    def test_timeout_on_main_uses_backup(self):
        out, _ = self.run_with(requests.Timeout(), reply(200))
        self.assertEqual(out[1], "backup")

    def test_main_ok_never_calls_backup(self):
        out, urls = self.run_with(reply(200))
        self.assertEqual((out[1], len(urls)), ("main", 1))

    def test_backup_failing_too_raises(self):
        with self.assertRaises(requests.HTTPError):
            self.run_with(reply(503), reply(503))
        with self.assertRaises(requests.Timeout):
            self.run_with(requests.Timeout(), requests.Timeout())


if __name__ == "__main__":
    unittest.main()
