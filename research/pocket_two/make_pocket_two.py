"""Pocket 2: the files of research/pocket_wrist with new hands. Standard library only.

    python -m research.pocket_two.make_pocket_two                the four files, the same bytes as in this folder

Rules, limits and feet are those of make_pocket.py. New is what the network knows (weights-none.json for Cradle's feet,
weights-inside.json for the feet that turn to the net) and one number that it hands to itself: output 10 goes into memory cell 1
and comes back as input 28 in the next decision. Input 28 was the rise of the puck. Without the puck the cell is 0.
"""
from pathlib import Path
import json

from phl_brains import compile_brain
from research.approach import make_feet
from research.pocket_wrist import make_pocket

HERE = Path(__file__).resolve().parent
OWN = 28                                        # the input that is the network's own number


def build(players="teams", feet="none", network=None):
    network = network or json.loads((HERE / f"weights-{feet}.json").read_text(encoding="utf-8"))
    brain = make_pocket.build(players, feet, network)
    if brain["network"]["inputs"][OWN] != make_pocket.held("puck.rise"):
        raise ValueError("make_pocket.py has other inputs now")
    brain["network"]["inputs"][OWN] = "mem.1"
    brain["memory"]["1"] = make_pocket.held("net.10")
    brain["name"] = "Pocket 2 Turn" if feet != "none" else "Pocket 2"
    return brain


def text(players, feet):
    return json.dumps(build(players, feet), separators=(",", ":")) + "\n"


def main():
    folder = Path("local/pocket-two")
    folder.mkdir(parents=True, exist_ok=True)
    for players in make_feet.FORMATS:
        for feet in make_pocket.FILES:
            name, now = f"{players}-{feet}.brain.json", text(players, feet)
            (folder / name).write_text(now, encoding="utf-8", newline="\n")
            same = (HERE / name).is_file() and now.encode() == (HERE / name).read_bytes()
            print(folder / name, compile_brain(now).digest, make_pocket.nodes(json.loads(now)), "nodes,",
                  "same bytes as here" if same else "differs from the file here")


if __name__ == "__main__":
    main()
