"""More whole shots and passes of the house player, from the matches of level.py in the real game (releases level-1, level-2 and level-4, 404 shifts).

Loop 3 learned from 364 different ones, and what he lacks is the direction (CLAUDE-DOUBTER). Different swings teach that better than the same ones again. In LEVEL's
matches the house player had nearly every seat, and each shift says what he was busy with, so whole swings of his can be found there as in our own shifts.

    python -m research.brain.matches            fetches the three packs, once, 97 MB, and says what is in them

The learner of apprentice.py does the same when it begins (--more) and takes only its lessons about whole swings and ways from there. Without the packs it goes on as before.
All openings are moments of games of people that everybody learns from, G001 to G104 without G085 to G089. None is of D01, D02, an exam or the lists of fixed.py.
"""
from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile
import io
import json

import numpy as np

from . import catches
from .house import SEATS, cut

FOLDER = Path("local/matches")
BASE = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/"
PACKS = {"level-1.zip": (32612160, "c1281f13942ef961c4d50f45bc18c6eba5ee29a76ae7e8a4ef0543b11a1b7c4f"),
         "level-2.zip": (38761361, "c1f77617bce6c393ff286a12c35124abd5a20ba75f3e8df99819103a11bbc085"),
         "level-4.zip": (25407562, "a7fad0560fc7d6625bfa02e09f2067bd7af73cda5bc97dbdf410e651f92d8d9b")}
FORMAT = "phl.brain.level.v1"


def shifts(folder=FOLDER, fetch=True, packs=None):
    """Name, facts and arrays of every shift."""
    from examples.drive.duels import verified
    Path(folder).mkdir(parents=True, exist_ok=True)
    packs = PACKS if packs is None else packs
    for name in packs:
        with ZipFile(io.BytesIO(verified(Path(folder), name, fetch, assets=packs, base=f"{BASE}{name[:-4]}/"))) as z:
            for n in sorted(n for n in z.namelist() if n.startswith("shifts/") and n.endswith(".npz")):
                facts = json.loads(z.read(n[:-4] + ".json"))
                if facts.get("format") != FORMAT:
                    raise ValueError(f"{name} has another form")
                with np.load(io.BytesIO(z.read(n)), allow_pickle=False) as q:
                    yield f"{name[:-4]}-{n[7:-4]}", facts, dict(q)


def allowed(start):
    """Is this opening, like 5v5-G096-21247, from a game that everybody learns from?"""
    game = str(start).split("-")[1:2]
    return bool(game) and game[0][:1] == "G" and game[0][1:].isdigit() and (1 <= int(game[0][1:]) < 85 or 90 <= int(game[0][1:]) <= 104)


def sheet(q):
    """A shift of level.py in the shapes of house.sheet: other is what the house player would have done, as the difference to what was played."""
    T, roles, two = len(q["commands"]), q["roles"].astype("i8"), lambda x: np.stack([x[:, s] for s in SEATS], 1)
    there, orders, t = roles != 0, q["commands"] + q["other"], np.arange(T) / 30
    return dict(puck=q["puck"][:T], body=q["body"][:T], flag=q["flag"][:T], hand=q["hand"], roles=roles, time=t.astype("f4"), remaining=(T / 30 - t).astype("f4"),
                body_past=np.repeat(q["body"][:1], 3, 0), flag_past=np.repeat(q["flag"][:1], 3, 0), controls=two(orders * there[:, None]),
                mask=two(there & ~cut(orders, q["busy"], q["aim"][:T])), played=two(q["commands"]))


def fill(shelf, folder=FOLDER, fetch=True, packs=None):
    """Puts every shift with a whole swing of the house player, or with a whole way of Link or Pickup to a loose puck, on a Shelf of apprentice.py. Gives how many shifts there were."""
    many = 0
    for name, facts, q in shifts(folder, fetch, packs):
        many += 1
        if allowed(facts.get("start")):
            s = shelf.ready(sheet(q), facts, q["busy"][:, np.concatenate([np.arange(10)[s] for s in SEATS])].reshape(-1, 2, 4))
            if not isinstance(s, str):
                catches.put(s, catches.whole(q), many % catches.CHECK == 0)
                if s["swings"] or s["catches"] or s["asks"]:
                    shelf.add("advice", name, s)
    return many


def main(argv=None):
    from . import apprentice
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--smoke", action="store_true", help="only says what would be fetched")
    a = p.parse_args(argv)
    if a.smoke:
        print(", ".join(f"{k} {n / 1e6:.0f} MB" for k, (n, _) in PACKS.items()))
        return 0
    shelf = apprentice.Shelf({}, out=["loose", "roads"])
    many = fill(shelf, a.folder)
    print(f"SUMMARY {many} shifts: {len(shelf.swings)} whole shots and passes of the house player, {len(shelf.catches)} whole ways of Link and Pickup to a loose puck, {len(shelf.asks)} more only to check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
