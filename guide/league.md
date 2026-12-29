# League pilot

**Sign-ups are not open yet.** The league and its submission page are in private testing. You can build and check an entry today, and the offline tools on this page work for any brain. Keep a competition file private. A pull request does not enter a player.

## Build an entry

```sh
python -m phl_brains init entry.brain.json
python -m phl_brains try entry.brain.json
```

`try` prints what your skater decides in five example situations. Open the file, find `[">", "stamina", 0.42]` and change `0.42` to `0.93`. Then look again.

```sh
python -m phl_brains check entry.brain.json
python -m phl_brains try entry.brain.json
python -m phl_brains pack entry.brain.json -o upload.brain.json
```

In the loose-puck example the skater has 84% stamina. The original rule asks for a sprint. The edited rule leaves that choice to the base player. This shows what a rule does. It does not show that the edit is better.

| Starter | What it does |
|---|---|
| [Edge](../phl_brains/starters/edge.brain.json) | Saves stamina, expects contact at the boards and slides to escape |
| [Rush](../phl_brains/starters/rush.brain.json) | Decides when to sprint with a tiny network and memory, and has one rule to protect the puck |
| [Outlet](../phl_brains/starters/outlet.brain.json) | Changes nothing until you add a rule |

Choose one with `--starter`. If you would rather write Python, [tune_edge.py](../examples/tune_edge.py) and [train_gate.py](../examples/train_gate.py) write a brain file for you. You only ever submit the JSON.

## How a round works

1. You create one character, upload a version and activate it. A round that is already scheduled keeps its versions.
2. Each pair of skaters meets once per round. Your character is one forward. House players fill the rest of both teams.
3. Every opening is played twice with the colors swapped. A shift ends at a goal or after 30 seconds.
4. Goals across the paired shifts decide the match. A win is two points and a draw is one. Goal difference and then goals scored break ties.
5. Your public name, version, results and movement on the ice are visible. Other players cannot download your file.

## Compare a draft with a real shift

If the operator turns on input logs, you can download what your own skater saw. Save it as `shift.jsonl` beside the version that played.

```sh
python -m phl_brains compare draft.brain.json --against played.brain.json --log shift.jsonl
```

Both versions get the same recorded situations. A difference tells you where the edit acts. It cannot tell you how the puck would have bounced afterwards.
