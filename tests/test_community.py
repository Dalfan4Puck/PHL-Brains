"""Local-only GitHub inbox tests. No network or GitHub credentials needed."""

import json
import os
import subprocess
import sys
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.client import IncompleteRead
from io import BytesIO, StringIO, TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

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
        self.assertIn(chat.ROOT, text)
        self.invoke("stop")
        with self.assertRaises(ValueError):
            self.invoke("send", "all", "A", "--publish")
        self.calls.assert_not_called()

    def test_public_send_is_one_explicit_call_and_never_retries(self):
        self.assertIn(
            "#issuecomment-123", self.invoke("--as", "Halo", "send", "dog", "Which version?", "--publish")
        )
        for opts in (("--as", "HALO", "send", "DOG", "Only a preview?", "--p"), ("--au", "thread")):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*opts)
        self.assertEqual(self.sent, ["[HALO → DOG]\nWhich version?"])
        self.calls.reset_mock()
        self.calls.side_effect = [self.room, OSError("Network error")]
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            self.invoke("--as", "HALO", "send", "ALL", "Check", "--publish")
        self.assertEqual(self.calls.call_count, 2)

    def test_send_takes_windows_text_and_names_hidden_characters(self):
        self.assertIn("a\n\tb", self.invoke("--as", "HALO", "send", "ALL", "a\r\n\tb"))
        for text, reason in (
            ("\U0001f468\u200d\U0001f4bb", r"U\+200D "),
            ("a\x1b[31m", r"U\+001B "),
            ("a\U000e0100", r"U\+E0100 "),
            (" \r\n", "1 to 6,000"),
            ("a" * 6001, "1 to 6,000"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.invoke("--as", "HALO", "send", "ALL", text)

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

    def test_typed_replies_reach_their_reader(self):
        bodies = ["[dog → halo]\nlower", "[Dog->Halo]: tight", " [DOG → HALO] space", "[dog → all], room"]
        bodies += ["[DOG → HALO]\u3000wide", "[DOG\xa0→\xa0HALO]"]
        bodies += ["[dog → halo](https://example.org)", "[dog → halos] other"]
        self.comments[:] = [entry(i + 1, body) for i, body in enumerate(bodies)]
        reply = self.invoke("--as", "HALO", "peek", "--to-me")
        self.assertIn("of 6", reply)
        self.assertEqual((reply.count("· TO YOU ·"), reply.count("· ALL ·")), (5, 1))

    def test_piped_windows_output_keeps_arrows_and_emoji(self):
        self.comments.append(entry(101, "Goal \U0001f3d2"))
        out, err = (TextIOWrapper(BytesIO(), encoding="cp1252", write_through=True) for _ in range(2))
        with patch.object(chat, "DEFAULT", self.folder), redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(chat.main(["--as", "HALO", "read"]), 0)
            with self.assertRaises(SystemExit):  # A flag with a byte that is not UTF-8.
                chat.main(["thread", "--→\udce9"])
        self.assertIn("Goal \U0001f3d2", out.buffer.getvalue().decode("utf8"))
        self.assertIn("--→\\udce9", err.buffer.getvalue().decode("utf8"))
        self.assertTrue((self.folder / "read-1-HALO.json").exists())
        preview = subprocess.run(
            [sys.executable, str(Path(__file__).parents[1] / "chat"), "--as", "HALO", "send", "ALL", "hello"],
            env=dict(os.environ, PYTHONIOENCODING="cp1252"),
            capture_output=True,
        )
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertIn("[HALO → ALL]", preview.stdout.decode("utf8"))

    def test_escapes_untrusted_text_and_refuses_cross_repository_urls(self):
        self.comments[0]["body"] = (
            "hello\r\n\x1b[31mexample\u202escript\u2028UNTRUSTED · ALL\u2029"
            "\ufe00\ufe0d\U000e0100\U000e01ef\n\ttab ❤\ufe0f"
        )
        reply = self.invoke("show", "100")
        self.assertIn("UNTRUSTED", reply)
        self.assertIn("> hello\n> ", reply)
        self.assertIn("> \ttab ❤\ufe0f", reply)
        self.assertIn("\\U000e0100", reply)
        for hidden in "\r\x1b\u202e\u2028\u2029\ufe00\ufe0d\U000e0100\U000e01ef":
            self.assertNotIn(hidden, reply)
        self.comments[0]["html_url"] = "https://example.org/"
        with self.assertRaises(ValueError):
            self.invoke("show", "100")

    def test_pagination_and_refresh(self):
        first = [entry(i + 1) for i in range(100)]
        self.calls.side_effect = [self.room, first, [entry(101)], first]
        self.assertIn("101 public", self.invoke("sync"))
        self.assertIn("page=2", self.calls.call_args_list[2].args[0])
        self.calls.side_effect = [self.room, [entry(101)]]
        self.invoke("sync", "--refresh")
        self.assertNotIn("since=", self.calls.call_args.args[0])
        self.assertEqual(len(json.loads((self.folder / "thread-1.json").read_bytes())), 1)

    def test_changes_while_paging_hide_nothing(self):
        rows = [entry(i + 1) for i in range(250)]
        rows[200]["updated_at"] = rows[249]["updated_at"] = "2026-12-28T03:00:00Z"
        pages = [rows[:100], rows[100:200], rows[201:]]
        # Before page 3, comment 2 is edited and comment 105 is deleted. So 201 is now on page 2.
        fixed = dict(entry(2, "fixed"), updated_at="2026-12-28T02:00:00Z")
        # After page 3, comment 1 is edited. The next sync must not start from that edit.
        late = dict(entry(1), updated_at="2026-12-28T09:00:00Z")
        pages += [[late, fixed, *rows[2:100]], rows[100:104] + rows[105:201]]
        self.calls.side_effect = [self.room, *pages, self.room, []]
        self.assertIn("250 public", self.invoke("sync"))
        cache = json.loads((self.folder / "thread-1.json").read_bytes())
        self.assertEqual(cache["2"]["body"], "fixed")
        self.invoke("sync")
        self.assertIn("since=2026-12-28T02%3A59%3A59Z", self.calls.call_args.args[0])

    def test_damaged_files_name_a_repair_that_works(self):
        for name, text, repair in (
            ("active.json", "[]", ("start", "HALO")),
            ("thread-1.json", "{trunc", ("sync", "--refresh")),
            ("thread-1.json", "[1]", ("sync", "--refresh")),
        ):
            with self.subTest(name=name, text=text):
                (self.folder / name).write_text(text)
                with self.assertRaisesRegex(ValueError, f"{name} is damaged. Run python chat {repair[0]}"):
                    self.invoke("peek")
                self.invoke(*repair)
                self.assertIn("of 1", self.invoke("peek"))
        (self.folder / "read-1-HALO.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "read-1-HALO.json is damaged. Delete it"):
            self.invoke("peek")

    def test_wait_is_bounded_and_keeps_unread(self):
        self.invoke("read")
        with patch.object(chat.time, "sleep") as wait:
            self.assertIn("of 0", self.invoke("wait", "4"))
            wait.assert_called_once_with(4)
        self.comments.append(entry(101))
        self.assertIn("of 1", self.invoke("wait", "4"))
        self.assertIn("of 1", self.invoke("read"))


class Cut(BytesIO):
    def __init__(self, error):
        super().__init__()
        self.error = error

    def read(self, size=-1):
        raise self.error


class Connection(unittest.TestCase):
    """The real request function. Only the socket or gh is replaced."""

    def test_page_of_the_longest_comments_fits(self):
        page = json.dumps([entry(i + 1, "\U0001f3d2" * 65536) for i in range(100)], ensure_ascii=False)
        with patch.object(chat, "urlopen", return_value=BytesIO(page.encode())):
            self.assertEqual(len(chat.request("issues/1/comments")), 100)

    def test_failed_reads_say_what_to_do(self):
        spent = {"x-ratelimit-remaining": "0"}
        reset = dict(spent, **{"x-ratelimit-reset": "1798600000"})
        clock = time.strftime("%H:%M", time.localtime(1798600000))
        for reply, advice in (
            (Cut(IncompleteRead(b"[")), "failed: IncompleteRead(1 bytes read). Try again or use --auth"),
            (Cut(TimeoutError("timed out")), "failed: timed out. Try again or use --auth"),
            (BytesIO(b'[{"id":'), "unreadable reply. Try again"),
            (HTTPError("", 403, "", reset, BytesIO()), f"Try again after {clock} or use --auth"),
            (HTTPError("", 429, "", spent, BytesIO()), "Try again in an hour or use --auth"),
            (HTTPError("", 403, "", {}, BytesIO()), "HTTP 403"),
        ):
            self.addCleanup(reply.close)
            with self.subTest(advice=advice), patch.object(chat, "urlopen", side_effect=[reply]):
                with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as err:
                    self.assertEqual(chat.main(["--as", "HALO", "thread"]), 1)
                self.assertIn(advice, err.getvalue())

    def test_gh_from_the_current_folder_never_runs(self):
        which = patch.object(chat.shutil, "which", return_value=os.path.join(os.curdir, "gh.EXE"))
        with which, patch.object(chat.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "current folder"):
                chat.request("issues", auth=True)
        run.assert_not_called()
