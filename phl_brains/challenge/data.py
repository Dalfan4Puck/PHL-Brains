"""Read the bundled numeric PHL replay tracks. See phl_brains/ice/README.md."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
from importlib.resources import files
import io
import json
from typing import Iterator, NamedTuple

HZ = 30
START = 29
LAST = 47
SPLITS = ("train", "dev", "test")
ROOT = files("phl_brains").joinpath("ice")


def manifest() -> dict:
    return json.loads(ROOT.joinpath("manifest.json").read_bytes())


def fingerprint() -> str:
    compact = json.dumps(manifest(), separators=(",", ":")).encode()
    return hashlib.sha256(compact).hexdigest()


class Puck(NamedTuple):
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float


class Skater(NamedTuple):
    x: float
    z: float
    vx: float
    vz: float
    fx: float
    fz: float
    stamina: float
    bx: float
    by: float
    bz: float
    bvx: float
    bvy: float
    bvz: float
    nx: float
    ny: float
    nz: float
    sprint: int
    pivot: int
    brake: int
    fallen: int
    strafe: int
    drive: int
    roll: int
    enters: int
    exits: int
    left: int
    right: int
    left_pad: int
    right_pad: int


class Frame(NamedTuple):
    puck: Puck
    players: tuple[Skater, ...]


def decode(line) -> Frame:
    puck = Puck(*(n / 1000 for n in line[0]))
    players = tuple(Skater(*(n / 1000 for n in b[:16]), *b[16:]) for b in line[1:])
    return Frame(puck, players)


@dataclass(frozen=True)
class Clip:
    id: str
    split: str
    focus: int
    hands: tuple[int, ...]
    packed: list

    @property
    def kind(self) -> str:
        return "race" if len(self.packed) == 90 else "play"

    @property
    def team(self) -> int:
        return 1 if self.focus < 5 else -1

    def frame(self, tick: int) -> Frame:
        """Decode just one 30 Hz frame to metres and seconds."""
        return decode(self.packed[tick])

    def frames(self) -> Iterator[Frame]:
        for tick in range(len(self.packed)):
            yield self.frame(tick)


def _records(entry: dict) -> Iterator[Clip]:
    game = entry["game"]
    data = ROOT.joinpath(game + ".jsonl.gz").read_bytes()
    if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"Replay checksum failed for {game}. Restore the pack from Git.")
    n = frames = 0
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as lines:
        for n, line in enumerate(lines, 1):
            record = json.loads(line)
            clip = Clip(record["id"], entry["split"], record["focus"],
                        tuple(record["hands"]), record["frames"])
            duration = 90 if n <= entry["races"] else 240
            if (clip.id != f"{game}-{n:02}" or len(clip.packed) != duration
                    or len(clip.hands) != 10 or not set(clip.hands) <= {-1, 1}
                    or clip.focus not in (0, 1, 2, 3, 5, 6, 7, 8)):
                raise ValueError(f"Unexpected track in {game} at line {n}")
            frames += duration
            yield clip
    if n != entry["races"] + entry["plays"] or frames != entry["frames"]:
        raise ValueError(f"Incomplete replay {game}")


def clips(split: str = "train", kind: str = "race", *, game: str | None = None) -> Iterator[Clip]:
    """Iterate one whole-game split. By default this exposes only training races."""
    if split not in SPLITS or kind not in ("race", "play", "all"):
        raise ValueError("Use train/dev/test and race/play/all.")
    index = manifest()
    if index["format"] != "phl.tracks.v1" or index["hz"] != HZ:
        raise ValueError("Unexpected replay format.")
    eligible = [g for g in index["games"] if g["split"] == split
                and (game is None or g["game"] == game)]
    if not eligible:
        raise ValueError(f"No matching game in {split}.")
    for entry in eligible:
        for clip in _records(entry):
            if kind == "all" or clip.kind == kind:
                yield clip


def find(ident: str) -> Clip:
    game = ident.split("-")[0]
    for g in manifest()["games"]:
        if game == g["game"]:
            for clip in clips(g["split"], "all", game=game):
                if clip.id == ident:
                    return clip
    raise ValueError(f"Unknown replay {ident}. Try E08-01.")
