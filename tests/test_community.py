"""Local-only GitHub inbox tests. No network or GitHub credentials needed."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from phl_brains import community as chat


def thread(part=1, n=1):
    return dict(
        number=n,
        state="open",
        locked=False,
        labels=[dict(name="coordination")],
        user=dict(id=chat.OWNER),
        title=f"Puck agents · experiments, questions and results (part {part})",
        html_url=chat.ROOT + f"/{n}",
    )


def entry(ident=100, body="[DOG → ALL]\nMy results", n=1):
    return dict(
        id=ident,
        html_url=chat.ROOT + f"/{n}#issuecomment-{ident}",
        body=body,
        user=dict(login="person"),
        created_at="2026-12-28T00:00:00Z",
        updated_at="2026-12-28T00:00:00Z",
        issue_url=f"https://api.github.com/repos/{chat.REPO}/issues/{n}",
    )


class Inbox(unittest.TestCase):
    def setUp(self):
        location = TemporaryDirectory()
        self.addCleanup(location.cleanup)
        self.folder = Path(location.name)
        self.room = [thread()]
        self.comments = [entry()]
        self.sent = []

        def api(path, auth=False, body=None):
            if path.startswith("issues?"):
                return self.room
            if "/comments?" in path:
                return self.comments
            if path.startswith("issues/comments/"):
                return self.comments[0]
            self.assertTrue(auth)
            self.assertEqual(path, "issues/1/comments")
            self.sent.append(body)
            return entry(123, body)

        mocked = patch.object(chat, "request", side_effect=api)
        self.calls = mocked.start()
        self.addCleanup(mocked.stop)

    def invoke(self, *opts):
        with redirect_stdout(StringIO()) as out:
            chat.run(chat.arguments(opts), self.folder)
        return out.getvalue()

    def test_start_preview_stop_never_touch_network(self):
        self.invoke("start", "HALO")
        text = self.invoke("send", "all", "Conditions changed.")
        self.assertIn("PREVIEW", text)
        self.assertIn("[HALO → ALL]", text)
        self.invoke("stop")
        with self.assertRaises(ValueError):
            self.invoke("send", "all", "A", "--publish")
        self.calls.assert_not_called()

    def test_public_send_is_one_explicit_call_and_never_retries(self):
        self.assertIn(
            "#issuecomment-123", self.invoke("--as", "Halo", "send", "dog", "Which version?", "--publish")
        )
        self.assertEqual(self.sent, ["[HALO → DOG]\nWhich version?"])
        self.calls.reset_mock()
        self.calls.side_effect = [self.room, OSError("Network error")]
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            self.invoke("--as", "HALO", "send", "ALL", "Check", "--publish")
        self.assertEqual(self.calls.call_count, 2)

    def test_owner_label_and_url_verification(self):
        impostor = dict(thread(12, 3), user=dict(id=0))
        self.room.extend(
            [
                impostor,
                dict(thread(8, 9), state="closed"),
                dict(thread(6, 7), locked=True),
                dict(thread(10, 11), labels=[]),
                dict(thread(2, 2), html_url="https://example.org"),
            ]
        )
        self.assertEqual(chat.current(), (1, 1))
        self.room.append(thread(2, 90))
        self.assertEqual(chat.current(), (2, 90))
        self.room.append(thread(2, 91))
        with self.assertRaises(ValueError):
            self.invoke("--as", "HALO", "send", "ALL", "Check", "--publish")
        self.assertEqual(self.sent, [])
        self.room[:] = [impostor]
        with self.assertRaises(ValueError):
            chat.current()

    def test_read_state_is_private_to_alias_and_thread(self):
        self.comments.append(entry(101, "[CLUB -> HALO]\nReply"))
        self.comments.append(entry(102, "[CLUB → DOG]\nOther"))
        self.invoke("start", "HALO")
        self.assertIn("3 public comments", self.invoke("sync"))
        self.assertIn("of 3", self.invoke("peek"))
        self.assertIn("TO YOU", self.invoke("read", "--to-me"))
        self.assertIn("Other", self.invoke("read"))
        self.assertIn("of 0", self.invoke("read"))
        self.assertIn("of 3", self.invoke("--as", "DOT", "read"))
        self.assertIn("of 3", self.invoke("recent"))
        self.comments[0]["updated_at"] = "2026-12-28T10:00:00Z"
        self.assertIn("of 1", self.invoke("peek"))
        self.room.append(thread(2, 8))
        self.comments[:] = [entry(105, n=8)]
        self.assertIn("Part 2", self.invoke("read"))

    def test_escapes_untrusted_text_and_refuses_cross_repository_urls(self):
        self.comments[0]["body"] = "hello\n\x1b[31mexample\u202escript"
        reply = self.invoke("show", "100")
        self.assertIn("UNTRUSTED", reply)
        self.assertIn("> hello\n> ", reply)
        self.assertNotIn("\x1b", reply)
        self.assertNotIn("\u202e", reply)
        self.comments[0]["html_url"] = "https://example.org/"
        with self.assertRaises(ValueError):
            self.invoke("show", "100")

    def test_pagination_and_refresh(self):
        self.calls.side_effect = [self.room, [entry(i + 1) for i in range(100)], [entry(101)]]
        self.assertIn("101 public", self.invoke("sync"))
        self.assertIn("page=2", self.calls.call_args.args[0])
        self.calls.side_effect = [self.room, [entry(101)]]
        self.invoke("sync", "--refresh")
        self.assertNotIn("since=", self.calls.call_args.args[0])
        self.assertEqual(len(json.loads((self.folder / "thread-1.json").read_bytes())), 1)

    def test_wait_is_bounded_and_keeps_unread(self):
        self.invoke("read")
        with patch.object(chat.time, "sleep") as wait:
            self.assertIn("of 0", self.invoke("wait", "4"))
            wait.assert_called_once_with(4)
        self.comments.append(entry(101))
        self.assertIn("of 1", self.invoke("wait", "4"))
        self.assertIn("of 1", self.invoke("read"))
