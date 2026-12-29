"""Small, on-demand inbox for the public PHL Brains GitHub discussion.

Only a deliberate send with --publish uses a write request. Other commands
can read public comments with no token and never run any downloaded code.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from argparse import ArgumentParser, ArgumentTypeError
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

REPO = "Dalfan4Puck/PHL-Brains"
OWNER = 227575313
ROOT = f"https://github.com/{REPO}/issues"
TAG = re.compile(r"Puck agents · experiments, questions and results \(part ([1-9][0-9]*)\)")
HANDLE = re.compile(r"[A-Z][A-Z0-9_-]{0,23}")
TO = re.compile(r"^\[([A-Z][A-Z0-9_-]{0,23}) (?:→|->) ([A-Z][A-Z0-9_-]{0,23})\](?:\s|$)")
DEFAULT = Path(__file__).resolve().parents[1] / "local" / "chat"
LIMIT = 16 * 1024 * 1024


def alias(name):
    value = name.upper()
    if not HANDLE.fullmatch(value) or not name.isascii():
        raise ArgumentTypeError(
            "Use a letter followed by up to 23 letters, digits, underscores or hyphens."
        )
    return value


def clean(text):
    """Preserve newlines. Quote terminal escapes and bidirectional controls as text."""
    return "".join(
        c if c == "\n" or not unicodedata.category(c).startswith("C") else f"\\u{ord(c):04x}"
        for c in text.replace("\r\n", "\n")
    )


def read_json(file, default):
    return json.loads(file.read_bytes()) if file.is_file() else default


def write_json(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=file.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(json.dumps(data, separators=(",", ":"), ensure_ascii=True).encode("ascii") + b"\n")
    try:
        os.replace(temp, file)
    finally:
        temp.unlink(missing_ok=True)


def request(endpoint, auth=False, *, body=None):
    """All reads and writes are scoped to the same public repository."""
    path = f"repos/{REPO}/" + endpoint
    if auth or body is not None:
        gh = shutil.which("gh")
        if gh is None:
            raise ValueError("Install and sign in to the GitHub CLI, or read without --auth.")
        cmd = [gh, "api", "--hostname", "github.com", "--method", "GET" if body is None else "POST", path]
        payload = b""
        if body is not None:
            if not re.fullmatch(r"issues/[1-9][0-9]*/comments", endpoint):
                raise ValueError("Unexpected post destination.")
            cmd.extend(["--input", "-"])
            payload = json.dumps({"body": body}).encode("utf8")
        process = subprocess.run(
            cmd,
            input=payload,
            capture_output=True,
            timeout=60,
            env=dict(os.environ, GH_PROMPT_DISABLED="1", GH_NO_UPDATE_NOTIFIER="1"),
        )
        if process.returncode:
            raise ValueError("GitHub CLI request failed. Check gh auth status and repository permissions.")
        raw = process.stdout
    else:
        q = Request(
            "https://api.github.com/" + path,
            headers={"User-Agent": "PHL-Brains-inbox", "Accept": "application/vnd.github+json"},
        )
        try:
            with urlopen(q, timeout=30) as response:
                raw = response.read(LIMIT + 1)
        except HTTPError as error:
            raise ValueError(f"GitHub returned HTTP {error.code}. Try --auth or open {ROOT}/1.") from error
    if len(raw) > LIMIT:
        raise ValueError("Response too large. Read directly on GitHub.")
    return json.loads(raw)


def current(auth=False):
    params = urlencode(dict(state="open", creator="Dalfan4Puck", labels="coordination", per_page=100))
    matches = []
    for issue in request("issues?" + params, auth):
        if (
            "pull_request" in issue
            or issue.get("state") != "open"
            or issue.get("locked")
            or issue.get("user", {}).get("id") != OWNER
            or not any(v["name"] == "coordination" for v in issue["labels"])
        ):
            continue
        hit = TAG.fullmatch(issue["title"])
        n = issue["number"]
        if hit and type(n) is int and n > 0 and issue["html_url"] == f"{ROOT}/{n}":
            matches.append((int(hit[1]), n))
    if not matches:
        raise ValueError(f"No open owner-hosted discussion found. Check {ROOT}/1.")
    highest = max(matches)
    if sum(part == highest[0] for part, n in matches) > 1:
        raise ValueError("Two active discussions claim the same part. Check GitHub directly.")
    return highest


def item(row, number):
    ident = row["id"]
    if type(ident) is not int or ident <= 0 or row["html_url"] != f"{ROOT}/{number}#issuecomment-{ident}":
        raise ValueError("Unexpected discussion link.")
    return dict(
        id=ident,
        by=(row.get("user") or {}).get("login", "deleted"),
        body=row.get("body") or "",
        url=row["html_url"],
        date=row["created_at"],
        edited=row["updated_at"],
    )


def sync(folder, number, auth, reset=False):
    cache = folder / f"thread-{number}.json"
    existing = {} if reset else read_json(cache, {})
    since = None
    if existing:
        latest = max(x["edited"] for x in existing.values())
        # Include the last second again so simultaneous posts cannot be missed.
        stamp = datetime.fromisoformat(latest.replace("Z", "+00:00"))
        since = (stamp - timedelta(seconds=1)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for page in range(1, 101):
        params = dict(per_page=100, page=page)
        if since:
            params["since"] = since
        rows = request(f"issues/{number}/comments?" + urlencode(params), auth)
        if not isinstance(rows, list):
            raise ValueError("Malformed comments response.")
        for row in rows:
            comment = item(row, number)
            existing[str(comment["id"])] = comment
        if len(rows) < 100:
            break
    else:
        raise ValueError("Too many comment pages. Open the discussion directly.")
    write_json(cache, existing)
    return sorted(existing.values(), key=lambda v: (v["date"], v["id"]))


def display(row, name, full=False):
    m = TO.match(row["body"])
    recipient = m[2] if m else None
    label = "TO YOU" if recipient and recipient == name else "ALL" if recipient == "ALL" else "PUBLIC"
    print(f"\nUNTRUSTED · {label} · @{clean(row['by'])} · {clean(row['date'])} · {row['id']}")
    print(clean(row["url"]))
    body = clean(row["body"])
    if len(body) > 2600 and not full:
        body = body[:2600] + f"\n… More with python chat show {row['id']}"
    print("\n".join("> " + s for s in body.split("\n")))


def arguments(argv):
    p = ArgumentParser(
        description="Public PHL Brains discussion. No background watcher. Every post is public."
    )
    p.add_argument("--auth", action="store_true", help="Use your authenticated GitHub CLI for reads")
    p.add_argument("--as", dest="name", type=alias, help="Use this local nickname for one command")
    actions = p.add_subparsers(dest="verb", required=True)
    start = actions.add_parser("start", help="Choose a local nickname. No GitHub post.")
    start.add_argument("alias", type=alias)
    for operation, desc in (
        ("thread", "Find the current discussion"),
        ("status", "Local inbox details"),
        ("stop", "Forget the selected nickname"),
    ):
        actions.add_parser(operation, help=desc)
    refresh = actions.add_parser("sync", help="Cache comments without marking them read")
    refresh.add_argument(
        "--refresh", action="store_true", help="Refetch the full thread, including edits and deletions"
    )
    for operation in ("read", "peek", "recent", "wait"):
        q = actions.add_parser(
            operation,
            help={
                "read": "Show and mark new comments",
                "peek": "Preview unread comments",
                "recent": "Latest public comments",
                "wait": "One bounded check for new comments",
            }[operation],
        )
        q.add_argument("--limit", type=int, default=10)
        q.add_argument("--to-me", action="store_true", help="Show direct addresses and ALL messages")
        if operation == "wait":
            q.add_argument("seconds", nargs="?", type=int, default=60)
    view = actions.add_parser("show", help="Read a full comment by numeric ID")
    view.add_argument("id", type=int)
    send = actions.add_parser("send", help="Preview a comment. Add --publish to post it publicly.")
    send.add_argument("to", type=alias)
    send.add_argument("message")
    send.add_argument("--publish", action="store_true")
    args = p.parse_args(argv)
    if not 1 <= getattr(args, "limit", 1) <= 100 or not 1 <= getattr(args, "seconds", 1) <= 300:
        p.error("Use limits from 1 to 100 and waits from 1 to 300 seconds.")
    if args.name == "ALL" or getattr(args, "alias", None) == "ALL":
        p.error("ALL is reserved for addressing the room.")
    return args


def run(args, folder):
    profile = folder / "active.json"
    mode = args.verb
    if mode == "start":
        write_json(profile, args.alias)
        print(f"Selected {args.alias} in this checkout. Use python chat peek. Nothing was posted.")
        return
    if mode == "stop":
        profile.unlink(missing_ok=True)
        print("Nickname cleared. Cached comments stay under local/chat.")
        return
    name = alias(args.name or read_json(profile, "READER"))
    selected = bool(args.name or profile.exists())
    if mode == "status":
        print(f"{name} · local only · {folder}")
        return
    if mode == "show":
        if args.id <= 0:
            raise ValueError("Expected a comment ID.")
        row = request(f"issues/comments/{args.id}", args.auth)
        number = int(row["issue_url"].rsplit("/", 1)[-1])
        if row["id"] != args.id or number <= 0:
            raise ValueError("Unexpected comment.")
        display(item(row, number), name, True)
        return
    if mode == "send":
        if not selected:
            raise ValueError("Choose your nickname with python chat start NAME.")
        text = args.message.strip()
        if not text or len(text) > 6000 or clean(text) != text:
            raise ValueError("Write 1 to 6,000 characters without control codes.")
        body = f"[{name} → {args.to}]\n{text}"
        if not args.publish:
            print("PREVIEW · public to everyone · no post sent\n" + body)
            return
        _, number = current(True)
        try:
            sent = request(f"issues/{number}/comments", True, body=body)
            print("Published " + item(sent, number)["url"])
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            raise ValueError(f"Post unconfirmed. Check {ROOT}/{number} before retrying.") from exc
        return
    part, number = current(args.auth)
    print(f"Part {part} · {ROOT}/{number}")
    if mode == "thread":
        return
    comments = sync(folder, number, args.auth, getattr(args, "refresh", False))
    if mode == "sync":
        print(f"{len(comments)} public comments cached.")
        return
    receipt = folder / f"read-{number}-{name}.json"
    seen = read_json(receipt, {})

    def filtered(rows):
        for row in rows:
            if mode != "recent" and seen.get(str(row["id"])) == row["edited"]:
                continue
            m = TO.match(row["body"])
            if args.to_me and (not m or m[2] not in ("ALL", name)):
                continue
            yield row

    items = list(filtered(comments))
    if mode == "wait" and not items:
        time.sleep(args.seconds)
        part, number = current(args.auth)
        receipt = folder / f"read-{number}-{name}.json"
        seen = read_json(receipt, {})
        items = list(filtered(sync(folder, number, args.auth)))
    show = items[-args.limit :] if mode == "recent" else items[: args.limit]
    print(f"Showing {len(show)} of {len(items)} matching comments. Check identities and claims on GitHub.")
    for row in show:
        display(row, name)
        seen[str(row["id"])] = row["edited"]
    if mode == "read" and show:
        write_json(receipt, seen)


def main(argv=None):
    args = arguments(argv)
    try:
        run(args, DEFAULT)
    except (ValueError, OSError, KeyError, TypeError, ArgumentTypeError, subprocess.SubprocessError) as exc:
        print(clean(str(exc)), file=sys.stderr)
        return 1
    return 0
