"""The house player watches people's games and says at every moment what HE would do, for every skater on the ice, in every line-up.

    python -m research.brain.comments --out local/comments --lessons local/lessons --minutes 60 --processes 3
    python -m research.brain.comments --smoke                          # half a minute, from the clips in the checkout
    python -m research.brain.comments --out local/comments --table     # how often he is sure, for each line-up, from the files

Our brain can learn from this before it has played a single shift: thirty hours of real situations with one clear teacher. Half of the
windows stay full lines. From the others men are taken off the ice until a line-up drawn by lot is left, 4v1 and 1v4 as often as 3v3:
the nearest to the puck stay, and everybody who plays it. There his word is the only right one. The man in the film skates as if his
mates were still there.

HOW. A window is an unbroken piece of a game. He gets a second of the past (34 pictures) and one second more to get into the play, because
he keeps plans and memories. Then COUNT decisions are written down, one file for each window, whole or not at all:

    puck T,6   body T,10,13   flag T,10,7   hand 10   roles 10   time T   remaining T   body_past, flag_past 3,10,..
    controls   T,2,4,8   what the house player orders at t in this seat. It would show up in the state of t + 1
    mask       T,2,4     True: learn from it. False: nobody there, he lies on the ice, he is alone on his side (Link teaches him), or the
                         house player was in the middle of a pass or a shot of his own that the man in the film did not make
    played     T,2,4,8   what the man in the film really ordered
    facts                a line of JSON: comment, game, tick, line-up, cut, sure (the share of his skaters' decisions with a sure answer)

These are the shapes of house.py, so apprentice.py reads the files like the answers of a match. A small line-up fills the places from 0 on,
the nearest to the puck first, as the starts of the game do. No window comes from the check games G085 to G089, from the attack starts of
the game test (G105 to G112) or from a closed game. After a stop, type the same line again: it goes on with new windows.

Needs the lessons (python -m research.brain.corpus build), PyTorch and the house weights (python -m phl_brains match verify).
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json
import os
import subprocess
import sys
import time

import numpy as np

GAMES = tuple(f"G{i:03d}" for i in (*range(1, 85), *range(90, 105)))     # nobody comments on a game that tests somebody
COUNT, LEAD, PAST = 150, 30, 34                 # decisions in a file, decisions in which he only gets into the play, pictures of his past
SMALL = .5                                      # so many windows get a small line-up
LINEUPS = tuple((a, b) for a in (1, 2, 3, 4) for b in (1, 2, 3, 4) if 2 < a + b < 8)
SKATERS = np.array([0, 1, 2, 3, 5, 6, 7, 8])


def low():
    """One thread, and everybody else first."""
    import torch
    torch.set_num_threads(1)
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = ctypes.c_void_p, ctypes.c_ulong
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)
    else:
        os.nice(10)


def stay(puck, body, owner, roles, want):
    """Who is still on the ice in a small line-up: the slots of red and of blue, the nearest to the puck first.

    puck, body: the window. owner T: who controlled the puck. want: how many skaters of each side. Who plays the puck always stays."""
    far = np.linalg.norm(body[..., :2] - puck[:, None, [0, 2]], axis=-1)
    out = []
    for k, n in enumerate(want):
        men = [i for i in range(5 * k, 5 * k + 4) if roles[i]]
        play = [i for i in men if (owner == i).any()]
        rest = sorted((i for i in men if i not in play), key=lambda i: far[0, i])
        out.append(sorted(play + rest[:max(n - len(play), 0)], key=lambda i: far[0, i]))
    return out


def places(kept, roles):
    """The same men in the places 0, 1, .. of their side, as the game numbers a small line-up. Old slot of each new one (-1 nobody), and the new roles."""
    old, new = np.full(10, -1), np.zeros(10, int)
    for k, men in enumerate(kept):
        for j, i in enumerate(men):
            old[5 * k + j], new[5 * k + j] = i, 1 if j == 0 else roles[i]
        if roles[5 * k + 4]:
            old[5 * k + 4], new[5 * k + 4] = 5 * k + 4, 3
    return old, new


def draw(book, rng, small=SMALL):
    """One window of the lessons as NumPy arrays with the time first, or None if this stretch is too short."""
    import torch
    book.random.manual_seed(int(rng.integers(2 ** 62)))
    at, s, _ = book.draw(1, COUNT)
    begin, end = int(book.start[s]), int(book.stop[s])
    at = max(int(at), begin + 3 + LEAD)
    first = max(begin + 3, at - LEAD - PAST + 1)
    if at + COUNT > end:
        return None
    b = book.window(torch.tensor([first]), s, torch.ones(1), at + COUNT - first, torch.zeros(1, dtype=torch.bool))
    w = {k: getattr(b, k)[0].numpy() for k in ("puck", "body", "flag", "time", "remaining", "controls", "mask", "sure", "owner")}
    w.update(hand=b.hand[0, 0].numpy(), roles=b.roles[0, 0].numpy(), first=PAST - 1 - (at - LEAD - first), lead=at - first, cut=False,
             game=book.names[int(b.game[0])], tick=int(b.tick[0]) + at - first)
    if rng.random() < small:
        want = LINEUPS[rng.integers(len(LINEUPS))]
        kept = stay(w["puck"][w["lead"]:], w["body"][w["lead"]:], w["owner"][w["lead"]:], w["roles"], want)
        w["cut"] = sum(map(len, kept)) < (w["roles"] % 3 > 0).sum()
        if w["cut"]:
            old, w["roles"] = places(kept, w["roles"])
            there = old >= 0
            for k in ("body", "flag"):
                w[k] = w[k][:, old] * there[:, None]
            w["hand"] = w["hand"][old] * there
            seat = old[SKATERS]
            for k in ("controls", "mask", "sure"):
                a = w[k].reshape(len(w[k]), 8, *w[k].shape[3:])[:, np.searchsorted(SKATERS, seat.clip(0))]
                w[k] = (a * (seat >= 0).reshape(8, *[1] * (a.ndim - 2))).reshape(w[k].shape).astype(w[k].dtype)
    return w


def tape(w):
    """The window as house.answers() reads a recorded shift. If the game begins just before, its first picture stands for the past before that."""
    from phl_brains.ctu.protocol import angles
    from research.brain import house
    b, _ = house.rows(w["puck"], w["body"], w["flag"], w["hand"], w["roles"])
    T, miss = len(b), w["first"]
    commands, extra = np.zeros((T, 10, 12), "f4"), np.zeros((T, 10, 12), "f4")
    commands[:, SKATERS, :8] = w["controls"].reshape(T, 8, 8)
    extra[..., :2] = np.stack([angles(row) for row in b])                 # where the sticks were last told to aim: read off the blade ...
    told, known = commands[:-1, :, 6:8], np.zeros((T - 1, 10), bool)
    known[:, SKATERS] = (w["mask"] & w["sure"]).reshape(T, 8)[:-1]
    extra[1:, :, :2] = np.where(known[..., None], told, extra[1:, :, :2])   # ... or the order itself, where the lessons know it
    f, spin = np.zeros((T, 12), "f4"), np.tile(np.array([0, 0, 0, 1, 0, 0, 0], "f4"), (T, 1))
    f[:, 4:10] = w["puck"]
    return {k: np.concatenate([np.repeat(a[:1], miss, 0), a]) for k, a in dict(f=f, b=b, spin=spin, extra=extra, commands=commands).items()}


def comment(team, w):
    """What he would have done in this window: a file as a dict, without the facts."""
    from phl_brains.ctu.openings import Opening
    from research.brain import house
    t, first, roles = tape(w), PAST - 1, np.asarray(w["roles"], "i4")
    f = t["f"][:PAST].copy()
    f[:, 0] = np.arange(1 - PAST, 1)
    play = Opening("film", "film", int(np.flatnonzero(roles)[0]), f, t["b"][:PAST].copy(), roles, t["spin"][0].copy())
    s = house.sheet(t, play, *house.answers(team, t, play, first), first)
    now, a = slice(first + LEAD, None), w["lead"]
    out = {k: s[k][now] for k in ("controls", "mask", "busy")} | {k: w[k][a:].astype("f4") for k in ("puck", "body", "flag", "time", "remaining")}
    out.update(hand=w["hand"].astype("f4"), roles=roles.astype("i8"), body_past=w["body"][a - 3:a].astype("f4"), flag_past=w["flag"][a - 3:a].astype("f4"),
               played=w["controls"][a:].astype("f4"))
    up, men = w["mask"][a:], (roles.reshape(2, 5)[:, :4] > 0).sum(1)
    out["steady"] = out["mask"] & up                                     # he was sure, whoever will learn from it
    out["mask"] = out["steady"] & (men > 1)[None, :, None]
    out["here"] = up
    return out


def lineup(roles):
    return "v".join(str(n) for n in (np.asarray(roles).reshape(2, 5)[:, :4] > 0).sum(1))


KEEP = "puck", "body", "flag", "hand", "roles", "time", "remaining", "body_past", "flag_past", "controls", "mask", "played", "busy"


def write(path, s, facts):
    if not all(np.isfinite(s[k]).all() for k in KEEP):
        raise ValueError("a number is missing")
    part = path.with_name(path.name + ".part")
    with part.open("wb") as f:
        np.savez_compressed(f, **{k: s[k] for k in KEEP}, facts=np.array(json.dumps(facts)))
    os.replace(part, path)


def share(s):
    """The numbers of one window that the table needs: decisions of skaters who are up, sure ones, with the same keys as the man in the film."""
    m = s["steady"]
    same = (np.abs(s["controls"][..., :5] - s["played"][..., :5]).max(-1) == 0)
    return dict(here=int(s["here"].sum()), steady=int(m.sum()), teach=int(s["mask"].sum()), same=int((same & m).sum()))


def watch(out, lessons, turn=0, of=1, until=None, seed=0, small=SMALL, most=None, games=None, say=print):
    """One process: windows from its part of the games until the time is up. Returns the moments and the seconds."""
    from phl_brains.ctu import cli, house
    from research.brain.corpus import Corpus
    low()
    cli.numerics()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in Path(lessons).glob("*.npz")}
    names = [g for g in (games or GAMES) if g in have]
    if not names:
        say(f"SUMMARY comments: no game in {lessons} that he may comment on")
        return 0, 0.
    mine = names[turn % len(names)::of]
    book, team = Corpus(lessons, games=mine), house.load()
    k = 1 + max((int(p.stem.split("-")[1]) for p in out.glob(f"c{turn:02d}-*.npz")), default=-1)
    say(f"SUMMARY comments {turn + 1} of {of}: {len(mine)} games, window {k} is next")
    begin, told, moments, made, broken = time.time(), time.time(), 0, 0, 0
    while (until is None or time.time() + (time.time() - begin) / max(made, 1) < until) and (most is None or made < most):
        w = draw(book, np.random.default_rng([seed, turn, k]), small)
        path = out / f"c{turn:02d}-{k:06d}.npz"
        k += 1
        if w is None or not ((w["roles"].reshape(2, 5)[:, :4] > 0).sum(1) > 1).any():
            continue
        try:
            s = comment(team, w)
            write(path, s, dict(comment=True, game=w["game"], tick=w["tick"], lineup=lineup(w["roles"]), cut=bool(w["cut"]), **share(s)))
        except Exception as error:              # one strange moment does not stop the others
            broken += 1
            say(f"SUMMARY comments: window {k - 1} went wrong, {type(error).__name__} {error}")
            if broken > 20 + made // 10:
                raise
            continue
        made, moments = made + 1, moments + COUNT + LEAD
        if time.time() - told > 600:
            told = time.time()
            say(f"SUMMARY comments {turn + 1}: {made} windows, {moments / (told - begin):.1f} moments a second")
    spent = time.time() - begin
    say(f"SUMMARY comments {turn + 1} of {of}: {made} windows of {COUNT / 30:.0f} s, {moments / max(spent, 1e-9):.1f} moments a second on one processor")
    return moments, spent


def table(out, say=print):
    """How often he is sure in films, for each line-up, and how often he presses the keys of the man in the film."""
    rows = defaultdict(lambda: np.zeros(5))
    for p in sorted(Path(out).glob("c*.npz")):
        with np.load(p, allow_pickle=False) as z:
            f = json.loads(str(z["facts"]))
        a, b = sorted(map(int, f["lineup"].split("v")), reverse=True)
        for name in (f"{a}v{b}", "all"):
            rows[name] += 1, f["here"], f["steady"], f["teach"], f["same"]
    for name, (n, here, steady, teach, same) in sorted(rows.items()):
        say(f"SUMMARY {name}: {n:.0f} windows, {here:.0f} decisions of skaters, sure in {steady / max(here, 1):.1%}, {teach:.0f} to learn from, "
            f"the man in the film pressed the same keys in {same / max(steady, 1):.1%}")
    return {k: v.tolist() for k, v in rows.items()}


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=Path("local/comments"))
    p.add_argument("--lessons", type=Path, default=Path("local/lessons"))
    p.add_argument("--minutes", "--limit-minutes", dest="minutes", type=float, default=60, help="Stop after this time. The same line goes on later")
    p.add_argument("--until", type=float, help="Stop at this time, in seconds as time.time() gives them")
    p.add_argument("--processes", type=int, default=1)
    p.add_argument("--turn", type=int, help="This is process number TURN, from 0, of --of")
    p.add_argument("--of", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--windows", type=int, help="Stop after so many windows")
    p.add_argument("--table", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.table:
        table(a.out)
        return 0
    say = lambda text: print(text, flush=True)
    if a.smoke:
        return smoke(a, say)
    until = a.until or time.time() + 60 * a.minutes
    if a.turn is not None or a.processes < 2:
        watch(a.out, a.lessons, a.turn or 0, a.of, until, a.seed, most=a.windows, say=say)
        return 0
    line = [sys.executable, "-m", "research.brain.comments", "--out", str(a.out), "--lessons", str(a.lessons), "--until", str(until), "--seed", str(a.seed), "--of", str(a.processes)]
    some = ["--windows", str(-(-a.windows // a.processes))] if a.windows else []
    team = [subprocess.Popen([*line, *some, "--turn", str(k)]) for k in range(a.processes)]
    codes = [q.wait() for q in team]
    table(a.out, say)
    return max(codes, key=abs)


def smoke(a, say):
    """Two short windows from the clips that lie in the checkout: a full line and a small line-up."""
    global COUNT, LEAD
    import tempfile
    from phl_brains.ctu import assets
    from research.brain import corpus
    COUNT, LEAD = 50, 10
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        if not a.lessons.is_dir() or not list(a.lessons.glob("[GE][0-9]*.npz")):
            a.lessons = folder / "lessons"
            corpus.build(a.lessons, smoke=True)
        names = [p.stem for p in sorted(a.lessons.glob("*.npz")) if p.stem in (*GAMES, "E08")][:3]
        book = corpus.Corpus(a.lessons, games=names)
        windows, k = [], 0
        while len(windows) < 2 and k < 200:
            w = draw(book, np.random.default_rng([a.seed, k]), small=len(windows))
            k += 1
            if w is not None and w["cut"] == bool(windows):
                windows.append(w)
        try:
            assets.weights(None)
        except ValueError:                      # a machine without the game: only the drawing can be tried
            say(f"SUMMARY comments, only the wires, no house weights here: windows in {', '.join(lineup(w['roles']) for w in windows)}")
            return 0
        from phl_brains.ctu import cli, house
        low()
        cli.numerics()
        team, begin = house.load(), time.time()
        for k, w in enumerate(windows):
            s = comment(team, w)
            write(folder / f"c00-{k:06d}.npz", s, dict(comment=True, game=w["game"], tick=w["tick"], lineup=lineup(w["roles"]), cut=bool(w["cut"]), **share(s)))
        say(f"SUMMARY comments: {len(windows)} windows, {len(windows) * (COUNT + LEAD) / (time.time() - begin):.1f} moments a second on one processor")
        table(folder, say)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
