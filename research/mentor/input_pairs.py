"""Compare the recorded inputs and physics of every pair in a phl.mentor.1 ZIP.

Run python -m research.mentor.input_pairs mentor-replication.zip. Standard library only.
"""

import argparse
from collections import Counter
from io import BytesIO
from itertools import combinations
import json
from math import prod
from pathlib import Path
from zipfile import ZipFile


def tick(command):
    """First physics sample of this command on the 3, 4, 3 clock."""
    return 10 * (command // 3) + (0, 3, 7)[command % 3]


def first(a, b, width):
    """First different row, comparing bytes only over the common duration."""
    end = min(len(a), len(b))
    return next((i // width for i in range(0, end, width) if a[i:i + width] != b[i:i + width]), None)


def compare(left, right):
    """The first different input can be a command or a wrist override inside it."""
    command = first(left["commands"], right["commands"], 10 * 12 * 4)
    wrist = first(left["wrists"], right["wrists"], 10 * 4 * 4)
    physics = first(left["ticks"], right["ticks"], 623 * 4)
    start = tick(command) if command is not None else None
    changed = min((t for t in (start, wrist) if t is not None), default=None)
    initial = [key for key in ("b", "f", "spin", "extra") if left[key] != right[key]]
    early = physics is not None and (changed is None or physics < changed)
    length = len(left["ticks"]) != len(right["ticks"])
    return dict(
        firstCommand=command, commandTick=start, firstWristTick=wrist,
        firstInputTick=changed, firstPhysicsTick=physics, differentInitial=initial,
        unequalLength=length, physicsBeforeInput=early,
        investigate=bool(initial or early or (length and changed is None)),
    )


def member(z, name, limit):
    item = z.getinfo(name)
    if item.file_size > limit:
        raise ValueError(f"Unexpected size of {name}")
    return z.read(item)


def array_bytes(tape, name, shape, initial=False):
    """Only the little-endian float32 layout written by the mentor recorder."""
    # Mentor tapes start their float data at byte 128. Reject other layouts.
    header = b"\x93NUMPY\x01\x00v\x00"
    layout = ("{'descr': '<f4', 'fortran_order': False, 'shape': %s, }" % (shape,)).encode("ascii")
    size = 128 + prod(shape) * 4
    item = tape.getinfo(name + ".npy")
    if item.file_size != size:
        raise ValueError(f"Unexpected size of {name}")
    with tape.open(item) as stream:
        if stream.read(10) != header or stream.read(118).strip() != layout:
            raise ValueError(f"Unexpected layout of {name}")
        length = prod(shape[1:]) * 4 if initial else size - 128
        data = stream.read(length)
        if len(data) != length:
            raise ValueError(f"Truncated {name}")
        return data


def read(z, group, seat, player):
    name = seat["opening"]
    folder = f"{player}/{group}/{seat['folder']}/{name}/"
    response = json.loads(member(z, folder + "response.json", 1_000_000))
    score = json.loads(member(z, folder + "score.json", 1_000_000))
    side = "blue" if seat["slot"] == 5 else "red"
    expected = (name, player, side, seat["seed"], seat["seconds"])
    if tuple(response[k] for k in ("opening", "variant", "side", "seed", "seconds")) != expected:
        raise ValueError(f"Wrong response for {folder}")
    if score["controlled"] != [seat["slot"]] or score["start"] != name:
        raise ValueError(f"Wrong seat for {folder}")
    n = score["frames"]
    if (type(n) is not int or not 0 < n <= 30 * seat["seconds"]
            or response["ticks"] != tick(n) or score["physics"]["ticks"] != tick(n)):
        raise ValueError(f"Wrong clock for {folder}")
    sizes = dict(commands=(n, 10, 12), wrists=(tick(n), 10, 4), ticks=(tick(n), 623))
    starts = dict(b=(n + 1, 10, 48), f=(n + 1, 12), spin=(n + 1, 7), extra=(n + 1, 10, 12))
    with ZipFile(BytesIO(member(z, folder + "tape.npz", 8_000_000))) as tape:
        if len(set(tape.namelist())) != len(tape.infolist()):
            raise ValueError(f"Duplicate array for {folder}")
        data = {k: array_bytes(tape, k, shape) for k, shape in sizes.items()}
        data.update({k: array_bytes(tape, k, shape, initial=True) for k, shape in starts.items()})
    return data


def report(packet):
    pairs = []
    with ZipFile(packet) as z:
        if len(set(z.namelist())) != len(z.infolist()):
            raise ValueError("Duplicate member in packet")
        manifest = json.loads(member(z, "manifest.json", 5_000_000))
        players = manifest["players"]
        if manifest["format"] != "phl.mentor.1" or len(players) < 2 or len(set(players)) != len(players):
            raise ValueError("Expected a mentor packet with distinct players")
        for group, schedule in manifest["schedule"].items():
            slots = Counter((s["opening"], s["slot"]) for s in schedule)
            if not slots or any(n != 1 or i not in (0, 5) or (op, 5 - i) not in slots
                                for (op, i), n in slots.items()):
                raise ValueError(f"Expected both colours once in {group}")
            for seat in schedule:
                recordings = {p: read(z, group, seat, p) for p in players}
                for a, b in combinations(players, 2):
                    pairs.append(dict(group=group, opening=seat["opening"], slot=seat["slot"],
                                      left=a, right=b, **compare(recordings[a], recordings[b])))
    if not pairs:
        raise ValueError("No pairs in packet")
    return dict(comparisons=len(pairs), investigate=sum(p["investigate"] for p in pairs), pairs=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--out", type=Path, help="Save every pair in a new JSON file")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any pair needs investigation")
    args = parser.parse_args()
    result = report(args.packet)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        print(result["comparisons"], "comparisons,", result["investigate"], "to investigate")
    else:
        print(json.dumps(result, indent=2))
    if args.strict and result["investigate"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
