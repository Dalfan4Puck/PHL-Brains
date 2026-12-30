"""Cut every public 1v1 shift with goalies into spells: who had the puck, how he got it, how he lost it, what came next.

    python -m research.shift_ledger.ledger            # everything that lies in this repo, rows of the downloads stay
    python -m research.shift_ledger.ledger --fetch    # also the series that only exist as downloads, 130 MB once

It writes spells.csv and shifts.csv next to this file. Needs NumPy. One rule serves all series: the recording says
who had control and who shot (100 Hz), the film says where everybody was (30 Hz).
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import csv
import gzip
import io
import json
import re
import zipfile

import numpy as np

from phl_brains import FIELDS
from phl_brains.ctu import geometry, report

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCAL = ROOT / "local" / "shift_ledger"
NET, HZ = 40.25924, 30                          # metres from the middle of the rink to a goal line, pictures per second
BOARDS = 22.5, 45.75, 12.0                      # half the width, half the length and the corner radius of the rink, from the films
TAKEN = 0.8                                     # the puck was taken: the other blade is this close when control ends
ALONE = 1.25, 3.0                               # lost alone: the other blade and the other body are both farther away
SOFT = 8                                        # ticks, control shorter than this is not a spell
GIFT = 0.3                                      # seconds. Who has the puck this early was given it by the start
FRONT = 15.0, 60.0                              # in front of the net: this close, at most so many degrees off the middle line
FIVE = 5.0                                      # seconds after a spell in which we look at what the other side does
PAGES = {"drive-duels": ("Drive", "docs/drive/games.html"), "inside-touch": ("Inside", "docs/entries/inside-touch.html"),
         "none-touch": ("None", "docs/entries/none-touch.html"), "short-touch": ("Short", "docs/entries/short-touch.html"),
         "short-base": ("Short, old wrist", "docs/entries/short-base.html"), "pocket-inside": ("Pocket", "docs/entries/pocket.html"),
         "pocket-two-inside": ("Pocket 2", "docs/entries/pocket-two.html"), "release-duel": ("Release", "docs/release/duel.html"),
         "finish": ("Finish", "docs/drive/flow-finish.html"), "course": ("Finish + Course", "docs/drive/flow-course.html"),
         "coach": ("Finish + Smooth", "docs/drive/flow-coach.html"), "smooth": ("Finish + Course + Smooth", "docs/drive/flow-smooth.html"),
         "active": ("Finish + Course + Active", "docs/drive/flow-active.html"), "snap": ("Snap + Course + Smooth", "docs/drive/flow-snap.html")}
PACKS = {"setup-duels": ("Setup", "ctu-setup-v1")}      # series that only exist as downloads
WRISTS = {"drive-duels": ("ctu-drive-games-v1", "drive-reads.npz"), "setup-duels": ("ctu-setup-v1", "setup-reads.npz"),
          "pocket-inside": ("ctu-pocket-v1", "pocket-inputs.npz"), "pocket-two-inside": ("ctu-pocket-v1", "pocket-two-inputs.npz"),
          "smooth": ("ctu-flow-v1", "smooth-inputs.npz"), "active": ("ctu-flow-v1", "active-inputs.npz"),
          "finish": ("ctu-routes-v1", "finish-inputs.npz"), "course": ("ctu-routes-v1", "course-inputs.npz"),
          "coach": ("ctu-routes-v1", "coach-inputs.npz"), "snap": ("ctu-routes-v1", "snap-inputs.npz")}
FILES = {"setup-duels.json": [128772, "441f3999a3b665070522e3b4121987089bbe141c8659122f9c3c16db7b7d89b6"],
         "setup-duels.zip": [23872829, "491427c0e66b3e2283248f786e1272f4b02fbb899f77f9ad4297788664553dcb"],
         "setup-reads.npz": [3556431, "8c7adfcf9fdcaee148cbe0b3a718b3deb645aa7922c0d6e9d21c74093c091cf9"],
         "drive-reads.npz": [3643312, "0cbc3bfd48dd2c633349d14f99dba456b1f307cbd33ac6a0192be468317ddbb3"],
         "pocket-inputs.npz": [2185043, "801f0b313a4d1ae00f692bd7e3351c372f6101eb62ac2031729fce1b97013312"],
         "pocket-two-inputs.npz": [3126613, "6937bc4c8eb9bf20dc5cc4909c997699979b87f7d48d08609e483619cacb371b"],
         "smooth-inputs.npz": [3727213, "412eb9497e9f6a39546a0b67cf33ebcdefd12942cb76c130c74bdbbc0e076bc6"],
         "active-inputs.npz": [3607091, "f8f2ed05e4f1744cde8ceca4a90a69874d990d342912639a405073f8ddceb6f3"],
         "finish-inputs.npz": [3709655, "c6b49da97ad47c8383cd4bcddf845dcc0a3360b35b73071f01a0fb36dd947cfd"],
         "course-inputs.npz": [3724161, "68ae5c9baa8dc17988c1ff5aaea253737165f0a16d108ae7981e600ae2a11520"],
         "coach-inputs.npz": [3721530, "89dd400ecbd3e9ec708f90b80030afa479e6912650803e31dae3272ca2b9a9be"],
         "snap-inputs.npz": [3661874, "b888d41adae62361279ff16cc1eac80428f0494b75e2e0f6428967777cc4a7c7"]}
OLD = "Gather", "Route", "Bend", "Patient", "Tempo", "Advance", "Stride", "Glide", "Edge"      # they let go of a slow puck
SPELL = ("series", "shift", "nr", "who", "from", "to", "kind", "began", "wait", "out0", "x0", "rival", "out1", "x1", "near", "front", "best", "deep",
         "ended", "blade", "body", "five", "mine", "his", "shot", "out", "x", "speed", "target", "result", "goal", "behind", "left", "late",
         "back", "lane", "close", "wrist", "copy")
SHIFT = "series", "shift", "start", "colour", "candidate", "opponent", "seconds", "goal", "had", "other", "same"
ROUGH = {"out0", "x0", "rival", "out1", "x1", "near", "best", "body", "mine", "his", "out", "x", "speed", "behind", "left", "late", "back",
         "close"}                               # one digit after the point is enough


def fetched(tag, name, fetch):
    """A download, checked against the size and the SHA-256 written down above. None if it is not there."""
    path = LOCAL / name
    if not path.exists():
        if not fetch:
            return None
        with urlopen(f"https://github.com/Dalfan4Puck/PHL-Brains/releases/download/{tag}/{name}", timeout=120) as f:
            body = f.read(FILES[name][0] + 1)
        LOCAL.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    body = path.read_bytes()
    if [len(body), sha256(body).hexdigest()] != FILES[name]:
        raise ValueError(f"{path} is not the published file")
    return body


def film(tape):
    """Puck, bodies and blades of a 100 Hz tape in centimetres, the way progress/runs keeps them."""
    b = tape["b"]
    people = np.concatenate((b[..., [4, 6]], geometry.blade(b)[0][..., [0, 2]]), axis=-1)
    return np.rint(np.column_stack((tape["f"][:, 4:7], people.reshape(len(b), -1))) * 100).astype(int)


def series(fetch=False):
    """Yield name, candidate, opponent, the record and the films of every public 1v1 series with goalies."""
    with (ROOT / "progress" / "experiments.csv").open(encoding="utf-8", newline="") as f:
        names = {r["id"]: r for r in csv.DictReader(f)}
    runs = [(p.stem, names[p.stem]["candidate"], names[p.stem]["opponent"], p) for p in sorted((ROOT / "progress" / "runs").glob("*.json"))]
    runs.append(("film-test", "Film", "Gather", ROOT / "examples" / "release" / "runs" / "film-test.json"))
    for name, a, b, path in runs:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc["spec"]["mode"] == "1v1-g":
            yield name, a, b, doc, json.loads(gzip.decompress(Path(f"{path}.gz").read_bytes()))
    for name, (who, page) in PAGES.items():
        text = (ROOT / page).read_text(encoding="utf-8")
        doc = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', text, re.S)[1])
        yield name, who, "Gather", doc, doc["movies"]
    for name, (who, tag) in PACKS.items():
        doc, tapes = fetched(tag, name + ".json", fetch), fetched(tag, name + ".zip", fetch)
        if doc is None or tapes is None:
            continue
        legs, films = json.loads(doc)["legs"], []
        with zipfile.ZipFile(io.BytesIO(tapes)) as z:
            for j in range(len(legs)):
                with np.load(io.BytesIO(z.read(f"leg-{j + 1:02d}.npz")), allow_pickle=False) as t:
                    films.append(film(t).tolist())
        spec = dict(starts=[[leg["start"], leg["pose"]] for leg in legs[::2]], game="B1692", ctu="0.6a-b1127", mode="1v1-g", solo=False,
                    frames=900, roles=[leg["roles"] for leg in legs[::2]], brains=[p["brain"] for p in legs[0]["players"]])
        yield name, who, "Gather", dict(legs=legs, spec=spec, summary=report.summarize(spec, legs)), films


def wrists(name, fetch=False):
    """For every shift, decision by decision: did the candidate's own code move the wrist (1) or the house player (0)?"""
    body = fetched(*WRISTS[name], fetch) if name in WRISTS else None
    if body is None:
        return None
    with np.load(io.BytesIO(body), allow_pickle=False) as z:
        if "phase" in z:
            own = z["phase"] > 0
        elif "assigned" in z:
            own = z["assigned"][:, 5:8].any(1)
        else:                                   # Flow: his own wrist whenever the puck is in reach
            x = z["obs"][:, [FIELDS.index(k) for k in ("fallen", "stick.gap", "puck.height")]]
            own = (x[:, 0] == 0) & (x[:, 1] < 1.45) & (x[:, 2] < 0.42)
        return [own[a:b].astype(float) for a, b in zip(z["offset"][:-1], z["offset"][1:])]


def agrees(doc, films):
    """Do the goals and shots of the published sheet follow from the shifts and the films?"""
    goals, shots, targets = [0, 0], [0, 0], [0, 0]
    for j, (leg, x) in enumerate(zip(doc["legs"], films)):
        if leg["goal"]:
            goals[(leg["goal"] < 0) ^ (j % 2)] += 1
            if not (abs(x[-1][0]) < 190 and x[-1][2] * leg["goal"] > 3950):
                return False
        for e in leg["events"]:
            if e["event"] == "shot":
                shots[e["actor"] // 5 ^ j % 2] += 1
                targets[e["actor"] // 5 ^ j % 2] += e["onTarget"]
        if len(x) != leg["frames"] + 1:
            return False
    sheet = doc["summary"]
    return sheet["goals"] == goals and [[t[k] for t in sheet["teams"]] for k in ("shots", "targets")] == [shots, targets]


def spells(leg):
    """Control, and shots or hard passes without control, in the order of the clock. A shot belongs to the control before it."""
    events = sorted(leg["events"], key=lambda e: e["tick"])
    out = [dict(side=e["actor"] // 5, a=e["tick"], b=e["end"], kind="control", shot=None, hard=None) for e in events if e["event"] == "carry"]
    shots = [e for e in events if e["event"] == "shot"]
    hard = [e for e in events if e["event"] == "release" and not any(s["actor"] == e["actor"] and abs(s["tick"] - e["tick"]) <= 12 for s in shots)]
    for word, found in (("shot", shots), ("hard", hard)):
        for e in found:
            before = [o for o in out if o["a"] <= e["tick"]]
            last = max(before, key=lambda o: o["a"], default=None)
            if last and last["side"] == e["actor"] // 5 and e["tick"] <= last["b"] + 50 and last["shot"] is None and last["hard"] is None:
                last[word] = e
            else:
                out.append(dict(side=e["actor"] // 5, a=e["tick"], b=e["tick"], kind="touch", shot=None, hard=None) | {word: e})
    return sorted(out, key=lambda o: o["a"])


class Film:
    """Metres on the ice, seen by the side that attacks: out is the distance from the attacked goal line, x is sideways."""

    def __init__(self, rows):
        self.raw = np.asarray(rows, float) / 100
        self.n = len(self.raw)

    def at(self, tick):
        return min(int(round(tick * HZ / 100)), self.n - 1)

    def view(self, side, where):
        s = 1 if side == 0 else -1
        return np.stack((where[..., 0] * s, NET - s * where[..., 1]), -1)

    def puck(self, side):
        return self.view(side, self.raw[:, [0, 2]])

    def body(self, side, who):
        return self.view(side, self.raw[:, 3 + 20 * who:5 + 20 * who])

    def blade(self, side, who):
        return self.view(side, self.raw[:, 5 + 20 * who:7 + 20 * who])


def length(v):
    return np.hypot(v[..., 0], v[..., 1])


def last_touch(film, side, after):
    """Some goals are pushed in without a shot event. Find the scorer's last push on the film."""
    p, stick, rival = film.puck(side), film.blade(side, side), film.blade(side, 1 - side)
    v = np.diff(p, axis=0) * HZ
    push = np.r_[0, length(np.diff(v, axis=0)), 0] > 3
    mine = length(stick - p)
    k = np.flatnonzero(push & (mine < 0.7) & (mine < length(rival - p)) & (np.arange(film.n) > after))
    if not len(k):
        return None
    first = k[-1]
    for i in k[::-1]:
        if first - i > HZ // 2:
            break
        first = i
    return int(first)


def cut(leg, film, own=None):
    """The spells of one shift with everything the tables need."""
    n, items = leg["physics"]["ticks"], spells(leg)
    if leg["goal"]:
        side = int(leg["goal"] < 0)
        last = max((max([o["b"]] + [o[k]["tick"] for k in ("shot", "hard") if o[k]]) for o in items), default=0)
        k = last_touch(film, side, film.at(last) + HZ * 0.3)
        if k is not None:
            items.append(dict(side=side, a=round(k / HZ * 100), b=round(k / HZ * 100), kind="touch", shot=None, hard=None, film=True))
    rows = []
    for i, o in enumerate(items):
        side, rival = o["side"], 1 - o["side"]
        p, me, him, tip = film.puck(side), film.body(side, side), film.body(side, rival), film.blade(side, rival)
        a, b = film.at(o["a"]), film.at(o["b"])
        blade, body = float(length(tip[b] - p[b])), float(length(him[b] - p[b]))
        nxt = items[i + 1] if i + 1 < len(items) else None
        ended = ("shot" if o["shot"] else "hard" if o["hard"] else "end" if nxt is None and not leg["goal"] and o["b"] >= n - 2 else
                 "taken" if blade < TAKEN else "alone" if blade > ALONE[0] and body > ALONE[1] else "near")
        way = p[a:b + 1]
        slot = (length(way) <= FRONT[0]) & (way[:, 1] > np.cos(np.radians(FRONT[1])) * length(way))
        r = dict(nr=i + 1, side=side, **{"from": o["a"] / 100, "to": o["b"] / 100}, kind="film" if o.get("film") else o["kind"], ended=ended,
                 out0=p[a, 1], x0=p[a, 0], out1=p[b, 1], x1=p[b, 0], near=float(np.where(way[:, 1] > 0, length(way), 99).min()), blade=blade,
                 body=body, rival=float(length(him[a] - p[a])))
        if slot.any():                          # seconds with the puck in front of the net, and how close
            r |= dict(front=float(slot.sum() / HZ), best=float(length(way)[slot].min()))
        if (way[:, 1] < 0).any():               # seconds behind the goal line
            r["deep"] = float((way[:, 1] < 0).sum() / HZ)
        if i == 0:
            r |= dict(began="given" if r["from"] < GIFT else "first", wait=r["from"])
        else:
            q = rows[-1]
            gone = q["shot"] if q["ended"] == "shot" else q["to"]
            r |= dict(began=("own " if q["side"] == side else "his ") + q["ended"], wait=r["from"] - gone)
            f = film.at(gone * 100)
            spot = film.raw[a, [0, 2]]          # how far was each of them from the place where it was picked up?
            q |= dict(mine=float(np.hypot(*(film.raw[f, 3 + 20 * q["side"]:5 + 20 * q["side"]] - spot))),
                      his=float(np.hypot(*(film.raw[f, 23 - 20 * q["side"]:25 - 20 * q["side"]] - spot))))
        # Where is the other one? "behind" is how much farther from his own net he is than the puck, below zero he is goal side.
        gap = length(him) - length(p)
        r["behind"], r["left"] = float(gap[a]), float(gap[b])
        if i == 0 or rows[-1]["side"] != side:
            late = np.flatnonzero(gap[a:] < 0)
            r["back"] = float(late[0] / HZ) if len(late) else ""
        s = o["shot"]
        if s:
            f = film.at(s["tick"])
            here = np.array((p[f, 0], s["depth"]))
            way, rel = -here / max(float(np.hypot(*here)), 0.1), him[f] - here
            along = float(rel @ way)
            r |= dict(shot=s["tick"] / 100, out=s["depth"], x=float(p[f, 0]), speed=s["speed"], target=int(s["onTarget"]), result=s["result"],
                      late=float(gap[f]), close=float(min(length(him[f] - here), length(tip[f] - here))),
                      lane=int(0 < along < float(np.hypot(*here)) and abs(float(rel[0] * way[1] - rel[1] * way[0])) < 1.0))
        elif o.get("film"):
            r |= dict(shot=r["from"], out=p[a, 1], x=p[a, 0], result="film")
        if own is not None and side == own[0] and len(own[1]):
            stop = min(len(own[1]), round(((r.get("shot") or r["to"])) * HZ))
            r["wrist"] = float(np.mean(own[1][max(0, stop - HZ // 2):max(stop, 1)]))
        r.setdefault("shot", "")
        rows.append(r)
    if leg["goal"] and rows:
        rows[-1]["goal"] = 1 if rows[-1]["side"] == int(leg["goal"] < 0) else -1
    for i, r in enumerate(rows):                # the best thing the other side did in the next five seconds
        gone = max(r["to"], r["shot"] or 0)
        them = [q for q in rows[i + 1:] if q["side"] != r["side"] and q["from"] <= gone + FIVE]
        shot = [q for q in them if q["shot"] and q["shot"] <= gone + FIVE]
        r["five"] = "goal" if any(q.get("goal") == 1 for q in shot) else "shot" if shot else "puck" if them else ""
    return rows


def short(k, v):
    if isinstance(v, (float, np.floating)):
        v = round(float(v), 1 if k in ROUGH else 2)
        return "0" if v == 0 else f"{v:g}"
    return "" if v is None else str(v)


def again(r, before):
    """Does an earlier shift from this start hold the same spell? Times within a tenth of a second, places within half a metre."""
    place = np.array([r[k] for k in ("out0", "x0", "out1", "x1")])
    return any(q["side"] == r["side"] and abs(q["from"] - r["from"]) < 0.11 and abs(q["to"] - r["to"]) < 0.11 and bool(q["shot"]) == bool(r["shot"])
               and abs(place - [q[k] for k in ("out0", "x0", "out1", "x1")]).max() < 0.5 for q in before)


def build(fetch=False):
    """All rows. The same start and the same brains give the same film. A shift that we already have gets no spells of its own
    ("same" names the first one), and a spell that an earlier shift from the same start already holds is marked as a copy."""
    rows, shifts, seen, starts, found = [], [], {}, {}, {}
    for name, a, b, doc, films in series(fetch):
        found[name] = agrees(doc, films)
        own = wrists(name, fetch)
        for j, (leg, raw) in enumerate(zip(doc["legs"], films)):
            film, us = Film(raw), j % 2
            key = sha256(json.dumps(raw).encode()).hexdigest()
            same = seen.get(key, "")
            seen.setdefault(key, f"{name} {j + 1}")
            before = starts.setdefault(leg["start"], [])
            cuts = cut(leg, film, None if own is None else (us, own[j]))
            for r in cuts:
                r |= dict(series=name, shift=j + 1, who="us" if r["side"] == us else "them", copy=int(again(r, before)))
            had = [sum(r["to"] - r["from"] for r in cuts if r["side"] == s) for s in (us, 1 - us)]
            shifts.append(dict(series=name, shift=j + 1, start=leg["start"], colour=("red", "blue")[us], candidate=a, opponent=b,
                               seconds=leg["physics"]["ticks"] / 100, goal=0 if not leg["goal"] else 1 if (leg["goal"] < 0) == us else -1,
                               had=had[0], other=had[1], same=same))
            if not same:
                rows += cuts
                before += cuts
    return rows, shifts, found


def write(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(fields)
        out.writerows([short(k, r.get(k)) for k in fields] for r in rows)


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fetch", action="store_true", help="Download the series and the wrist files that are not in the repo")
    args = p.parse_args()
    rows, shifts, found = build(args.fetch)
    have = {s["series"] for s in shifts}
    blind = {n for n in WRISTS if n in have and not any("wrist" in r for r in rows if r["series"] == n)}
    if (HERE / "spells.csv").exists():
        old, before = read("spells.csv"), read("shifts.csv")
        rows += [r for r in old if r["series"] not in have]
        shifts += [s for s in before if s["series"] not in have]
        kept = {(r["series"], r["shift"], r["nr"]): r["wrist"] for r in old if r["series"] in blind}
        for r in rows:
            if r["series"] in blind:
                r["wrist"] = kept.get((r["series"], str(r["shift"]), str(r["nr"])))
    write(HERE / "spells.csv", SPELL, rows)
    write(HERE / "shifts.csv", SHIFT, shifts)
    print(f"{len(found)} series read, goals and shots follow from the shifts in {sum(found.values())}. {len(shifts)} shifts, "
          f"{sum(not s['same'] for s in shifts)} different, {len(rows)} spells, {sum(str(r['copy']) == '1' for r in rows)} of them copies")


if __name__ == "__main__":
    main()
