"""Check links, frozen files and the research index. Run python -m tools.check_repo.

The CTU runner hashes its own source. Editing any hashed file makes new match
results impossible to compare with the published ones. That should only happen
on purpose, in a pull request that also publishes a new baseline.
"""
from pathlib import Path
from urllib.parse import unquote
import hashlib
import json
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
SELF = "https://github.com/Dalfan4Puck/PHL-Brains/"
SKIP = {".git", ".venv", "local", "build", "dist", "node_modules"}
LINK = re.compile(r"\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
FENCE = re.compile(r"^(```|~~~).*?^\1[^\n]*$", re.M | re.S)
LARGEST = 1_000_000


def pages(root=ROOT):
    return sorted(p for p in root.rglob("*.md")
                  if not SKIP.intersection(p.relative_to(root).parts))


def anchors(text):
    """Heading IDs as GitHub writes them, including suffixes for repeats."""
    seen, found = {}, set()
    for line in FENCE.sub("", text).splitlines():
        match = re.match(r"#{1,6}\s+(.*?)\s*#*$", line)
        if not match:
            continue
        title = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", match[1]).lower()
        slug = re.sub(r"[^\w\- ]", "", title).replace(" ", "-")
        n = seen.get(slug, 0)
        seen[slug] = n + 1
        found.add(f"{slug}-{n}" if n else slug)
    return found


def problems(root=ROOT):
    """Broken relative links, broken links back to main and missing headings."""
    root = Path(root).resolve()
    out = []
    for page in pages(root):
        name = page.relative_to(root).as_posix()
        for link in LINK.findall(FENCE.sub("", page.read_text(encoding="utf-8"))):
            base = page.parent
            for prefix in ("blob/main/", "tree/main/"):
                if link.startswith(SELF + prefix):
                    link, base = link[len(SELF + prefix):], root
            if re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", link):
                continue
            path, _, heading = link.partition("#")
            target = (base / unquote(path)).resolve() if path else page
            if not target.is_relative_to(root) or not target.exists():
                out.append(f"{name}: missing {link}")
            elif heading and target.suffix == ".md":
                if heading not in anchors(target.read_text(encoding="utf-8")):
                    out.append(f"{name}: no heading {link}")
    return out


def runner(root=ROOT):
    """Compare the current runner identity with the published 5v5 baseline."""
    import phl_brains
    from phl_brains.ctu.series import revision
    record = Path(root) / "progress" / "runs" / "s5-dev.json"
    published = json.loads(record.read_text(encoding="utf-8"))["spec"]
    out = []
    if revision() != published["runner"]:
        out.append("phl_brains/ctu, sensors.py or runtime.py changed. New matches will not "
                   "compare with the published baseline. Restore them or propose a new baseline.")
    if phl_brains.__version__ != published["sdk"]:
        out.append("The version in phl_brains/__init__.py changed. New matches will not compare "
                   "with the published baseline.")
    return out


def frozen(root=ROOT):
    """Compare the other files that published results rest on. See frozen.txt."""
    out = []
    for line in (Path(root) / "tools" / "frozen.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        digest, name = line.split("  ", 1)
        path = Path(root) / name
        data = path.read_bytes() if path.exists() else b""
        if path.suffix not in (".gz", ".npz"):
            data = data.replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != digest:
            out.append(f"{name} changed. Published results depend on it. Restore it from main.")
    return out


def research(root=ROOT):
    """Every study has a page and a row in the index. Large files stay in local/."""
    home, out = Path(root) / "research", []
    index = (home / "README.md").read_text(encoding="utf-8")
    for folder in sorted(p for p in home.iterdir() if p.is_dir() and p.name != "__pycache__"):
        if not (folder / "README.md").exists():
            out.append(f"research/{folder.name} has no README.md")
        elif f"]({folder.name}/" not in index:
            out.append(f"research/README.md has no row for {folder.name}")
    for path in sorted(home.rglob("*")):
        if path.is_file() and path.stat().st_size > LARGEST:
            out.append(f"{path.relative_to(root).as_posix()} is over 1 MB. Keep it in local/.")
    return out


def main():
    found = problems() + runner() + frozen() + research()
    print("\n".join(found) or f"Checked {len(pages())} pages, the runner and the frozen files.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
