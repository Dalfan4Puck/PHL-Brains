"""Our own forwards in the shape of a full game, 30 pictures a second, from the published recordings.

    python -m research.last_ten_metres.bots --fetch      downloads what is missing into local/last-ten (about 450 MB)

Two kinds: attacks of one skater against the house goalie (468 starts each), and whole shifts with both teams.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import io
import json

import numpy as np

from phl_brains import FIELDS
from research.approach.run import from_tape

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "progress" / "runs"
DEFAULT = Path("local/last-ten")
BASE = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/"
ATTACKS = {"drive": "Drive", "same": "Finish at Drive's moment", "wait25": "Finish, waits for 25%"}
# Release, name, and the player. Our forward is red in the odd shifts and blue in the even ones
DUELS = {"pocket-two-inside": ("ctu-pocket-v1", "Pocket 2"), "pocket-inside": ("ctu-pocket-v1", "Pocket"),
         "drive-duels": ("ctu-drive-games-v1", "Drive"), "setup-duels": ("ctu-setup-v1", "Drive, sets up early"),
         "active": ("ctu-flow-v1", "Active"), "smooth": ("ctu-flow-v1", "Smooth"),
         "inside-touch": ("ctu-entries-v1", "Inside and Touch"), "none-touch": ("ctu-entries-v1", "Cradle's feet and Touch"),
         "short-touch": ("ctu-entries-v1", "Short and Touch"), "short-base": ("ctu-entries-v1", "Short"),
         "cradle-gather": ("ctu-lines-v1", "Cradle"), "gather-1v1": ("ctu-practice-v1", "Gather"),
         "advance-gather": ("ctu-practice-v1", "Advance"), "tempo-gather": ("ctu-practice-v1", "Tempo"),
         "patient-gather": ("ctu-practice-v1", "Patient"), "bend-gather": ("ctu-practice-v1", "Bend"),
         "route-gather": ("ctu-practice-v1", "Route"), "team-1v1-g": ("ctu-practice-v1", "Edge")}
LINES = {"cradle-lines": ("ctu-lines-v1", "Cradle Lines, 2v2"), "lines-rush": ("ctu-lines-v1", "Gather Lines, 2v2"),
         "cradle-full": ("ctu-lines-v1", "Cradle Lines, 5v5"), "lines-full": ("ctu-lines-v1", "Gather Lines, 5v5")}


def exits(contact, ends, still=3):
    """Pictures in which the puck left a stick: contact at 100 Hz, then none for three steps."""
    n = len(contact)
    later = np.zeros_like(contact)
    for k in range(1, still + 1):
        later[:n - k] |= contact[k:]
    out, a = [], 0
    for z in ends:
        out.append((contact[a:z] & ~later[a:z]).any(0))
        a = z
    return np.array(out)


def shifts(name, folder=DEFAULT):
    """Every shift of a series: its number, the slot of our forward, and the clip as keywords for measure.clip_of."""
    legs = json.loads(((RUNS if (RUNS / f"{name}.json").exists() else Path(folder)) / f"{name}.json").read_bytes())["legs"]
    with ZipFile(Path(folder) / f"{name}.zip") as z:
        for j, leg in enumerate(legs, 1):
            with np.load(io.BytesIO(z.read(f"leg-{j:02d}.npz")), allow_pickle=False) as f:
                tape = dict(f)
            roles = np.array(leg["roles"])
            g = from_tape(tape, roles)
            g.body[:, :, 6] = tape["b"][:len(g.body), :, 17]            # stamina
            n, end = len(g.puck), tape["b"][0, 0, 0]
            count = tape["ticks"][:, 19:619].reshape(-1, 10, 60)[:, :, 50:52]
            ends = np.rint(np.arange(1, n + 1) * 10 / 3).astype(int)
            ends[-1] = len(count)
            # The counters start again at every decision
            starts = np.r_[0, ends[:-1]]
            rise = np.diff(count, axis=0, prepend=np.zeros_like(count[:1]))
            rise[starts] = count[starts]
            touch = np.zeros((n, 10, 2), int)
            touch[:, :, 1] = exits((rise[..., 0] > 0) | (rise[..., 1] > .002), ends)
            yield j, 0 if j % 2 else 5, leg["start"], dict(puck=g.puck, body=g.body, touch=touch, hand=g.hand[0], on=roles > 0,
                                                          flag=g.flag, won=int(leg["goal"] * end))


def attacks(name, folder=DEFAULT):
    """The 468 attacks of a player. He is slot 0 and the goalie slot 9. A picture is what the game shows after its decision."""
    with np.load(Path(folder) / f"attack-{name}.npz", allow_pickle=False) as f:
        d = {k: f[k] for k in ("row", "game", "first", "obs", "pos", "ticks", "data")}
    hand = FIELDS.index("hand")
    for i, row in enumerate(d["row"]):
        t = d["data"][d["ticks"][i]:d["ticks"][i + 1]].astype(float)
        n = int(round(len(t) * .3))
        ends = np.minimum(np.rint(np.arange(1, n + 1) * 10 / 3).astype(int), len(t))
        q = t[ends - 1]
        body = np.zeros((n, 10, 13))
        body[:, 0, :6] = q[:, [18, 20, 23, 25, 21, 22]]
        body[:, 0, 7:13] = q[:, 10:16]
        body[:, 9, :4] = q[:, [26, 28, 29, 31]]
        body[:, 9, 7:10] = q[:, 32:35]
        touch = np.zeros((n, 10, 2), int)
        touch[:, [0], 1] = exits((t[:, [6]] > 0) | (t[:, [7]] > .002), ends)
        yield int(row), int(d["game"][i]), int(d["first"][i]), dict(
            puck=q[:, :6], body=body, touch=touch, hand=np.full(10, d["obs"][d["pos"][i], hand]), on=np.isin(np.arange(10), (0, 9)),
            won=int((t[:, 16] > 0).any()))
