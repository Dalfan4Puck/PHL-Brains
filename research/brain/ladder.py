"""A ladder for men alone: who is the best one against one? CODEX's Read, Link and the house player, from the same starts.

    python -m research.brain.ladder FOLDER --limit-minutes 90     the real game (Windows). The same line goes on after a stop
    python -m research.brain.ladder FOLDER --table                what is there, without playing
    python -m research.brain.ladder --smoke                       four shifts of two seconds in our pond, a model of the game

Read meets the house player, Link meets the house player and Read meets Link, all from both sides of the same 16 starts, 30 seconds
each, with goalies. The house player meets himself once from every start: seen from the other side it is the same shift. That makes
seven shifts for each start. The starts are the list "ladder" of fixed.py: new moments, no player has practised from them.

WHAT DECIDES, written down before anybody has played: shots on target for minus against. A goal without a counted shot is one too. The
range comes from drawing whole starts. One player is better than another only if his range leaves out 0. Goals, shots and the seconds with
the puck stand beside it and decide nothing.

Read is research/response of the tag read-1, variant "read", style "teacher". His dice are the number of the start. His nine files (11 MB)
come from the releases of this repository, each checked by its fingerprint. Link is the player of the bar, see bar.py. No card.
"""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.request import Request, urlopen
from zipfile import ZipFile
import json
import os

import numpy as np

from phl_brains.ctu import skater
import research.teamplay as hook
from research import response
from research.brain import bar, exam, fixed

PAIRS = {"read-house": ("read", None), "link-house": ("link", None), "read-link": ("read", "link"), "house-house": (None, None)}
NAMES = {"read": "Read", "link": "Link", None: "house"}
RELEASES = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download"
FILES = {name: (tag, code) for tag, files in (("response-2", response.CHECKSUMS | response.RECOVERY), ("joint-1", response.JOINT), ("read-1", response.RELEASE))
         for name, code in files.items()}


def plan(starts):
    """Start by start, each pair from both sides: (pair, number of the start, side of the first name). All four pairs come first."""
    return [(pair, number, side) for number in range(1, starts + 1) for side in (0, 1) for pair in PAIRS if side == 0 or pair != "house-house"]


def load(path, tag, code):
    """One file of a release, if it is not there. A wrong file is loaded again and never used."""
    path, trouble = Path(path), "another fingerprint"
    path.parent.mkdir(parents=True, exist_ok=True)
    for k in range(5):
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == code:
            return path
        try:
            with urlopen(Request(f"{RELEASES}/{tag}/{path.name}", headers={"User-Agent": "phl-brains"}), timeout=60) as r:
                data = r.read()
        except OSError as e:
            trouble = type(e).__name__
            sleep(3 * k)
            continue
        if sha256(data).hexdigest() == code:
            part = path.with_name(path.name + ".part")
            part.write_bytes(data)
            os.replace(part, path)
            return path
    raise SystemExit(f"SUMMARY IT DOES NOT WORK HERE: {path.name} of the release {tag} could not be loaded ({trouble})")


def fetch(folder):
    """Read's files, from the releases if they are not there."""
    for name, (tag, code) in FILES.items():
        load(Path(folder) / name, tag, code)
    return response.verify(folder, release=True)


class Duel(hook.Shift):
    """The hook of research/teamplay with one skater on each side: a team policy like Read, a league player like Link, or None for the house
    player. Both answer to the same moment, and neither hears what the other one orders."""

    def __init__(self, opening, ticks, red=None, blue=None, *, entry_only=False):
        from phl_brains.ctu.cli import entry
        teams = [p if hasattr(p, "reset") else None for p in (red, blue)]
        guests = [None if hasattr(p, "reset") else p for p in (red, blue)]
        super().__init__(opening, ticks, *teams, entry_only=entry_only)
        self.pair = skater.Pair(opening, [p or entry("house") for p in guests], ticks)
        self.guests = [slot for slot, p in zip(skater.SLOTS, guests) if p]
        self.mask[self.guests] = True

    def step(self, frame, commands, wrists, record=None):
        league, paths = self.pair.apply(frame, commands, wrists, self.n)
        out, kept = super().step(frame, commands, wrists, record)
        for slot in self.guests:
            out[slot] = league[slot]
            if slot in paths:
                kept[slot] = paths[slot]
        return out, kept


def leg(pair, number, weights):
    """The function that exam.play wants: one shift of this pair. side is the colour of the first name."""
    make = {"read": lambda: response.skater(weights, style="teacher", seed=number, variant="read"), "link": bar.link, None: lambda: None}

    def shift(where, opening, side, seconds, game=True):
        if game:
            from research.teamplay.play import leg as play
        else:
            from research.brain.apprentice import pond_leg as play
        first, second = (make[name]() for name in PAIRS[pair])
        with bar.solo(Duel):
            result = play(where, opening, seconds, *((second, first) if side else (first, second)))
        if hasattr(first, "events"):                    # what Read tried, for his maker
            exam.write(where / "tries.json", json.dumps(first.events, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))
        return result
    return shift


@lru_cache(maxsize=None)
def code(pair):
    """What plays, as it stands in every mark: another version of a player does not go on in the same folder."""
    words = {"read": lambda: "read-1 " + sha256(json.dumps(sorted(FILES.items())).encode()).hexdigest()[:16], "link": lambda: "link " + bar.link().digest[:16],
             None: lambda: "house"}
    return " against ".join(words[name]() for name in PAIRS[pair])


def ahead(row):
    """Shots on target of the first name minus those of the second. A goal without a counted shot is one too."""
    a, b = row["mine"], row["theirs"]
    return max(a["targets"], a["gf"]) - max(b["targets"], b["gf"])


def drawn(values):
    """Mean of the starts, and where 95 of 100 means lie when whole starts are drawn."""
    v = np.asarray(values, float)
    means = v[np.random.default_rng(0).integers(len(v), size=(4000, len(v)))].mean(1)
    return float(v.mean()), *np.percentile(means, [2.5, 97.5]).tolist()


def told(values):
    """For ten shifts, with the range and the word that the rule allows."""
    if len(values) < 2:
        return "too few starts"
    mean, low, high = (5 * x for x in drawn(values))        # two shifts for each start
    word = "BETTER" if low > 0 else "WORSE" if high < 0 else "not known"
    return f"{mean:+.1f} ({low:+.1f} to {high:+.1f}) in 10 shifts: {word}"


def lines(out):
    """The table: every pair, and Read's margin over the house player next to Link's from the same starts."""
    done, both, table = {}, {}, []
    for pair, names in PAIRS.items():
        now = code(pair)
        rows = done[pair] = [r for r in exam.marks(Path(out) / pair) if r["brain"] == now]
        if not rows:
            continue
        sums = {}
        for r in rows:
            sums.setdefault(r["start"], []).append(ahead(r))
        both[pair] = {start: sum(v) for start, v in sums.items() if len(v) == 2}
        total = {k: [sum(r[who][k] for r in rows) for who in ("mine", "theirs")] for k in exam.TOTALS}
        minutes = sum(r["frames"] for r in rows) / exam.HZ / 60
        cell = "-".join(f"{v / 100 / minutes:.0f}" for v in total["controlTicks"])
        table.append(f"{NAMES[names[0]] + ' - ' + NAMES[names[1]]:14}{len(rows):>6}{'-'.join(map(str, total['gf'])):>8}{'-'.join(map(str, total['shots'])):>8}"
                     f"{'-'.join(map(str, total['targets'])):>11}{cell:>13}   " + (told(list(both[pair].values())) if names != (None, None) else "level by definition"))
    if not table:
        return ["Nothing is there yet"]
    count = sum(map(len, done.values()))
    seconds = {r["seconds"] for rows in done.values() for r in rows}
    head = f"One against one with goalies, {count} shifts of {'/'.join(map(str, sorted(seconds)))} s from {len({r['start'] for rows in done.values() for r in rows})} starts"
    if not all(r["game"] for rows in done.values() for r in rows):
        head += ", IN OUR POND AND NOT IN THE GAME"
    table = [head, f"{'':14}{'shifts':>6}{'goals':>8}{'shots':>8}{'on target':>11}{'puck, s/min':>13}   on target for minus against", *table]
    if same := sorted(set(both.get("read-house", ())) & set(both.get("link-house", ()))):
        table.append(f"Read's margin over the house player minus Link's, from the same {len(same)} starts: " + told([both["read-house"][k] - both["link-house"][k] for k in same]))
    return table


def pack(out):
    """The marks, and puck, bodies and orders of every shift, thirty times a second. Nothing but our own names."""
    out = Path(out)
    path, part = out / f"{out.name}.zip", out / "zip.part"
    with ZipFile(part, "w") as z:
        z.write(out / "SUMMARY.md", "SUMMARY.md")
        for pair in PAIRS:
            for row in exam.marks(out / pair):
                where, name = out / pair / row["folder"], f"{pair}/{row['folder']}"
                with np.load(where / "tape.npz", allow_pickle=False) as t:
                    s, orders = exam.from_tape({k: t[k] for k in ("f", "b")}, row, row["side"]), t["commands"]
                data = BytesIO()
                np.savez_compressed(data, puck=s.puck.astype("f4"), body=s.body.astype("f4"), flag=s.flag.astype("f4"), roles=np.asarray(row["roles"]), commands=orders.astype("f4"))
                z.writestr(f"{name}.json", json.dumps(row))
                z.writestr(f"{name}.npz", data.getvalue())
                if (where / "tries.json").exists():
                    z.write(where / "tries.json", f"{name}-tries.json")
    os.replace(part, path)
    return path


def go(a, out):
    from research.brain.tonight import lock
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    held = lock(out)
    try:
        weights = None if a.table else fetch(a.weights)
        shifts = [] if a.table else [("read-house", 1, 0), ("link-house", 1, 1), ("read-link", 1, 1), ("house-house", 1, 0)] if a.smoke else plan(a.starts)
        ids = [play.id for *_, play in fixed.fixed("ladder", a.starts)]
        begin, longest, broken, there, end = monotonic(), 0, 0, 0, ""
        for k, (pair, number, side) in enumerate(shifts):
            if a.limit_minutes and monotonic() - begin + 1.2 * longest > 60 * a.limit_minutes:
                end = "The time is over. The same line goes on where it stopped"
                break
            clock = monotonic()
            ok = exam.play(out / pair, None, [("1v1", ids[number - 1], side)], seconds=2 if a.smoke else a.seconds, game=not (a.no_game or a.smoke), hide="no",
                           say=lambda text, pair=pair, **how: print(f"{pair:12}{text}", **how), rule=(code(pair), leg(pair, number, weights)))
            longest, broken, there = max(longest, monotonic() - clock), 0 if ok else broken + 1, there + ok
            if broken == 3:
                end = "THREE SHIFTS IN A ROW WENT WRONG" if there else "IT DOES NOT WORK HERE"
                break
            if k == 3 and there == 4:
                print("SUMMARY READY. The game, Read and Link work", flush=True)
        text = lines(out) + ([f"{there} of {len(shifts)} shifts are there" + (". " + end if end else "")] if shifts else [])
        print("\n".join(f"SUMMARY {line}" for line in text), flush=True)
        if shifts:
            exam.write(out / "SUMMARY.md", "```\n" + "\n".join(text) + "\n```\n")
            path = pack(out)
            print(f"SUMMARY {path.name}: {path.stat().st_size / 1e6:.0f} MB", flush=True)
        return int(broken == 3 or a.smoke and there < len(shifts))
    finally:
        held.close()


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("folder", type=Path, nargs="?", help="where the shifts go. Only the small run may leave it out")
    p.add_argument("--limit-minutes", type=float, help="start no shift after this time. The same line goes on later")
    p.add_argument("--starts", type=int, default=16, choices=range(1, 25), metavar="1..24")
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--weights", type=Path, default=Path("local/response"), help="where Read's files are or shall go")
    p.add_argument("--no-game", action="store_true", help="in our pond, a model of the game")
    p.add_argument("--smoke", action="store_true", help="four shifts of two seconds, without the game")
    p.add_argument("--table", action="store_true", help="play nothing")
    a = p.parse_args()
    if a.folder is None and not a.smoke:
        p.error("the following arguments are required: folder")
    if a.folder is None:
        with TemporaryDirectory() as box:
            return go(a, Path(box) / "ladder")
    return go(a, a.folder)


if __name__ == "__main__":
    raise SystemExit(main())
