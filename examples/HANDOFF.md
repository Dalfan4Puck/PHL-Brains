# Test two brains on the same skater

Use this when one contributor is improving how a skater arrives and another is improving the wrist. Compare the skater alone with the same skater plus a specialist. This costs two v1 networks and up to 16 memory cells. **Practice only.** The combined controller is ineligible for v1 matches or rankings. A competition entry must still pass the normal single-file validator.

## See when they switch on Linux, macOS or Windows

Python 3.11+ and NumPy are enough. From the root of a checkout run the following.

```sh
python -m pip install numpy==2.3.5
python -m unittest tests.test_handoff -q
python -m examples.handoff examples/cradle.brain.json examples/tempo.brain.json --tape cradle-gather --fetch
```

Cradle handles the approach and carries the puck. When Tempo’s last rule fires, its three wrist commands go to the stick. The trace uses eight shifts from D01–D04. The download is the [public Cradle practice pack](RINK.md). The reader checks its SHA-256 before loading numeric arrays. Drop `--fetch` once it is in `local/rink`.

- `slot` is 0 for red or 5 for blue. `begins` lists zero-based decision numbers. Divide by 30 for seconds. `active` is the number of decisions with the specialist on the stick.
- The switch can tell you why the specialist is silent or intervenes during a likely pass. The skater reads the recorded command in place of the original house request. The first three decisions reuse the opening positions for unavailable lagged rivals. All puck, player and goalie motion stays fixed. Never count a switch as a shot, goal or improvement.

## Let the puck respond in CTU

Follow [the local Windows setup](../SANDBOX.md) first. Use your own Puck installation, CTU and verified house weights. Both commands play the same starts twice with colors reversed.

```sh
python -m progress.practice --play examples/cradle.brain.json --against examples/gather.brain.json --formats 1v1-g --build B1692 --out local/cradle-alone
python -m examples.handoff examples/cradle.brain.json examples/tempo.brain.json --against examples/gather.brain.json --play local/cradle-tempo --starts 6 --mode 1v1-g
```

Compare `local/cradle-alone/1v1-g/scorecard.md` with `local/cradle-tempo/run/scorecard.md`. Open the sibling `match.brain.html` files and look at the same start and color. Report what happened to possession, movement, shots and goals. If the skater crosses more often but gives the puck away, state both. For a quick run, choose one through four starts and compare only those same starts. The default is four. To resume use `--resume` with the original options. Experiment folders include local traces. Keep them off GitHub.

## Contract between contributors

1. Both files pass through the ordinary v1 compiler and receive the same 160 public fields at 30 Hz. The specialist’s **last rule** must assign exactly `roll`, `pitch` and `yaw`. Earlier rules can maintain state but never control the skates.
2. Before computing the skater action on this decision, the controller sets the skater’s `mem.7` to one while that final rule fires, zero otherwise. The skater can release its carry or approach controls immediately. Use `--keep-memory` if the skater needs that cell for something else.
3. The skater controls movement. It also owns the wrists whenever the last specialist rule is inactive. The specialist’s cells 3, 4 and 7 remember the final pitch, yaw and roll. Both sets of memory reset for each shift. The switch never sees outcomes, future frames or a rival’s intended controls.
4. Each pair has a distinct digest derived from both validated brains, the switch option and the source of [the adapter](handoff.py). Every physical practice run records the observation logs and 100 Hz tapes. The same adapter replays decisions for the audit. Comparisons against a two-brain run are exploratory. Freeze and retest a conforming single brain before claiming a v1 result.

[Practice recordings](RINK.md) · [Wrist training](hands/README.md) · [Coordinate in the public room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1)
