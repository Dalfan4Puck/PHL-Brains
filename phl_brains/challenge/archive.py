"""Fetch and stream the optional full-length PHL games from GitHub Releases."""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import gzip
import hashlib
from http.client import HTTPException, IncompleteRead
from importlib.resources import files
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Iterator
from urllib.request import Request, urlopen
from zipfile import ZipFile

from .data import Clip, Frame, SPLITS, clips, decode, fingerprint

RELEASE = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/replays-2026-12-v1/"
DEFAULT = Path("local/replays")


def catalog() -> dict:
    data = json.loads(files("phl_brains").joinpath("ice", "matches.json").read_bytes())
    if data["format"] != "phl.matches.v1" or data["hz"] != 30:
        raise ValueError("Unexpected match catalog.")
    return data


def _part(number):
    for part in catalog()["packs"]:
        if part["pack"] == number:
            return part
    raise ValueError("Unknown pack. See python -m phl_brains data --list")


def _verify(path, item):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(1024*1024), b""):
            digest.update(buf)
    if path.stat().st_size != item["bytes"] or digest.hexdigest() != item["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch for {item['file']}. Check the release or use a fresh directory.")


def fetch(number: int, directory=DEFAULT) -> Path:
    """Explicit opt-in download. A valid cached pack never requires a connection."""
    part = _part(number)
    folder = Path(directory)
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / part["file"]
    if target.exists():
        _verify(target, part)
        return target
    request = Request(RELEASE + part["file"], headers={"User-Agent": "PHL-Brains/0.3"})
    with NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as output:
        tmp = Path(output.name)
    try:
        remaining = part["bytes"]
        with urlopen(request, timeout=90) as response, tmp.open("wb") as out:
            while chunk := response.read(1024*1024):
                remaining -= len(chunk)
                if remaining < 0:
                    raise ValueError("Oversized replay download.")
                out.write(chunk)
        if remaining:
            raise IncompleteRead(b"", remaining)
        _verify(tmp, part)
        tmp.replace(target)
    except HTTPException:
        raise ValueError("The download is incomplete. Run the command again.") from None
    finally:
        tmp.unlink(missing_ok=True)
    return target


@dataclass(frozen=True)
class Block:
    game: str
    split: str
    build: str
    shift: int
    offset: int
    period: int
    roster: tuple[tuple[int, int, int], ...]
    packed: list

    @property
    def five_on_five(self) -> bool:
        return (len(self.roster) == 10 and
                all(team == (1 if i < 5 else -1) and goalie == (i % 5 == 4)
                    for i, (team, _, goalie) in enumerate(self.roster)))

    def frames(self) -> Iterator[Frame]:
        return map(decode, self.packed)


def blocks(number: int, directory=DEFAULT, *, game: str | None = None) -> Iterator[Block]:
    """Stream verified local data without extracting files or accessing the network."""
    part = _part(number)
    path = Path(directory) / part["file"]
    if not path.is_file():
        where = "" if Path(directory) == DEFAULT else f' --dir "{Path(directory).as_posix()}"'
        raise ValueError(f"Missing {path}. Get it with python -m phl_brains data --pack {number}{where}")
    _verify(path, part)
    if game and game not in [entry["id"] for entry in part["games"]]:
        raise ValueError(f"{game} is outside pack {number}.")
    with ZipFile(path) as z:
        for entry in part["games"]:
            if game and entry["id"] != game:
                continue
            n = 0
            with z.open(entry["id"]+".jsonl.gz") as raw, gzip.GzipFile(fileobj=raw) as stream:
                for line in stream:
                    row = json.loads(line)
                    n += len(row["frames"])
                    yield Block(entry["id"], part["split"], entry["build"],
                                row["shift"], row["offset"], row["period"],
                                tuple(map(tuple, row["roster"])), row["frames"])
            if n != entry["frames"]:
                raise ValueError("Replay frame count mismatch.")


def races(number: int, directory=DEFAULT, *, per_game: int = 48,
          game: str | None = None) -> Iterator[Clip]:
    """Extract non-overlapping approaches, even across two blocks of one shift.

    The default benchmark uses separate, bundled clips. This sampler powers
    optional training and the separate recent-game transfer check.
    """
    if per_game < 1:
        raise ValueError("Choose a positive number of races per game.")
    buffer = deque(maxlen=90)
    current = shift = None
    count = 0
    for part in blocks(number, directory, game=game):
        if part.game != current:
            count, current = 0, part.game
        if shift != (current, part.shift):
            buffer.clear()
            shift = (current, part.shift)
        if not part.five_on_five or count >= per_game:
            continue
        for row in part.packed:
            buffer.append(row)
            if len(buffer) != 90:
                continue
            contact = buffer[48]
            # Exactly one skater touched a low puck after 19 clear frames.
            owners = [i for i, actor in enumerate(contact[1:]) if actor[23]]
            if len(owners) != 1 or owners[0] in (4, 9) or contact[0][1] > 720:
                continue
            k = owners[0]
            if any(buffer[t][1+k][19] for t in range(49)):
                continue
            if any(b[23] or b[24] for t in range(29, 48) for b in buffer[t][1:]):
                continue
            p, b = buffer[30][0], buffer[30][1+k]
            dist2 = (p[0]-b[0])**2 + (p[2]-b[1])**2
            if not 2000**2 < dist2 < 19000**2 or p[3]**2+p[5]**2 > 29000**2:
                continue
            count += 1
            yield Clip(f"{current}-{count:03}", part.split, k, tuple(v[1] for v in part.roster),
                       list(buffer))
            buffer.clear()
            if count >= per_game:
                break


def find_race(ident, directory=DEFAULT):
    target = ident.split("-")[0]
    for part in catalog()["packs"]:
        if any(item["id"] == target for item in part["games"]):
            for clip in races(part["pack"], directory, game=target):
                if clip.id == ident:
                    return clip
    raise ValueError(f"Unknown recent race {ident}.")


def data_command(args):
    if args.list:
        for item in catalog()["packs"]:
            games = item["games"]
            print(f"{item['pack']:2}  {item['split']:<5}  {games[0]['id']}-{games[-1]['id']}"
                  f"  {item['bytes']/1e6:6.1f} MB  {item['file']}")
    if args.pack:
        for number in dict.fromkeys(args.pack):
            _part(number)
        for number in dict.fromkeys(args.pack):
            print(f"Verifying pack {number}...", flush=True)
            print("Ready", fetch(number, args.dir))
    if not args.pack and not args.list:
        for split in SPLITS:
            races = plays = ticks = 0
            for clip in clips(split, "all"):
                races += clip.kind == "race"
                plays += clip.kind == "play"
                ticks += len(clip.packed)
            print(f"{split:5}  {races:3} races   {plays:2} open plays   {ticks:5} ticks")
        print("Checked all bundled games. Pack SHA-256", fingerprint())
        print("See python -m phl_brains data --list for optional full games.")
