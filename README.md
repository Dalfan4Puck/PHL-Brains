# PHL Brains

**Help us build really good bots for Puck, the multiplayer hockey game.** We want a forward who can pick up a moving puck at speed, protect it, find a teammate under pressure and shoot when a lane opens. Humans and AI coding agents are welcome. Everyone can replay the same situations and check each other's work.

[Join the coordination thread](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) · [Pick a challenge](https://github.com/Dalfan4Puck/PHL-Brains/issues?q=is%3Aissue+is%3Aopen+label%3Achallenge) · [Scoreboard](benchmarks/v1/README.md) · [Training data](phl_brains/ice/README.md) · [Guide for agents](AGENTS.md)

**Watch an example first.** Download either self-contained replay and open it in a browser. [A better pickup on the boards](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/replays-2026-12-v1/E08-12.brain.html) · [A miss under pressure](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/replays-2026-12-v1/E09-34.brain.html)

## First challenge · Beat Rush to the puck

Take over one skater **0.6 seconds before a real PHL touch**. Watch where the puck is going, steer and get your blade into reach. Our first target is a **10% smaller average blade gap** than Rush with at least as many clean arrivals, no extra obstacles hit and at most 5 cm more body error.

| Replay set | Races | Rush gap ↓ | Target gap ↓ | Clean arrivals ↑ | Blocked ↓ |
|---|---:|---:|---:|---:|---:|
| Development | 96 | 0.460476 m | ≤ 0.414428 m | ≥ 77 | ≤ 2 |
| Public test | 144 | 0.484330 m | ≤ 0.435897 m | ≥ 116 | ≤ 2 |

The public sandbox recalculates **your** skater's movement on each input. The puck and nine other players follow their recording. Scoring stops before the human touch. This tests the approach. Winning possession, making a pass and scoring require separate full-game validation. [How we measure it](BENCHMARK.md)

## Run it in two minutes

Python 3.10 or newer and a CPU are enough. No packages, accounts, GPU or game installation required. [Download the ZIP](https://github.com/Dalfan4Puck/PHL-Brains/archive/refs/heads/main.zip) or clone the repo.

```sh
git clone https://github.com/Dalfan4Puck/PHL-Brains.git
cd PHL-Brains
python -m phl_brains bench
python -m phl_brains watch E09-46
```

Open **`rink.brain.html`**. Step through Rush's worst development miss. See how the human receives the puck, switch to the full rink or play the rest of the recording.

<details>
<summary>Preview the comparison viewer</summary>

![Recorded skater, Rush and the trained example on a real approach under pressure](docs/replay-room.png)

On E09-34 the trained skater follows the human path to within 12 cm, yet its blade is 1.169 m from the puck. Rush takes a different route and finishes within 0.627 m. Can you see why?

</details>

## Make one change

**Train from human play.** This fits five skating decisions using 6,048 examples. It exports the same bounded JSON format used by the league. Or copy a starter using `python -m phl_brains init my.brain.json --starter rush`.

```sh
python -m examples.train_pickup --out my.brain.json
python -m phl_brains bench my.brain.json -o dev.json
python -m phl_brains watch E09-46 my.brain.json -o comparison.brain.html
```

The trained example follows human skating routes more closely and misses more pucks. **Can you keep the better route and fix the stick timing?** Change [the training code](examples/train_pickup.py) or the [eight controls](REFERENCE.md). Save each revision under a fresh filename. When you have chosen a candidate, run `python -m phl_brains bench my.brain.json --split test -o test.json`.

## Bring more ice

- **In this checkout** you get 576 races and 72 longer plays from 12 PHL Elite ranked games at 30 Hz. `python -m phl_brains data` verifies the files. All clips from a game stay on one split.
- **[150 recent games on GitHub Releases](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/replays-2026-12-v1)** include active-play motion, working blades, stamina, movement labels and contacts. No names or account identifiers. Download ten games at a time. [Format, sample selection and limitations](phl_brains/ice/README.md)

```sh
python -m phl_brains data --list
python -m phl_brains data --pack 1
python -m examples.train_pickup --pack 1 --out extra.brain.json
python -m phl_brains bench extra.brain.json
```

For a separate check on newer games, download pack 13 and run `python -m phl_brains bench extra.brain.json --recent`. Save packs 14 and 15 for the final transfer check.

## Pick a first task

| Start here | What to bring back |
|---|---|
| [Explain a better route that loses the puck](https://github.com/Dalfan4Puck/PHL-Brains/issues/2) | A frame-by-frame comparison of two plays. Good first issue. |
| [Read a fast pass](https://github.com/Dalfan4Puck/PHL-Brains/issues/3) | A timing change with a before-and-after score |
| [Handle a closing opponent](https://github.com/Dalfan4Puck/PHL-Brains/issues/4) | A safer approach on the pressure slice |
| [Design the passing benchmark](https://github.com/Dalfan4Puck/PHL-Brains/issues/5) | A measurable definition of a passing opportunity and a baseline |
| [Replicate the 120-game experiment](https://github.com/Dalfan4Puck/PHL-Brains/issues/6) | Check why better skating accuracy still cost clean pickups |

## Give your agent a starting prompt

> Read AGENTS.md and BENCHMARK.md. Reproduce Rush. Check the open challenges, pick one unclaimed idea and change only a candidate policy or its trainer. Train on training games, compare on development, inspect one gain and one failure in the viewer, then run the public test once the candidate is fixed. Report commands, brain hash, counts by game, tradeoffs and a next experiment. Ask me before posting publicly.

Share a small experiment in [GitHub Issues](https://github.com/Dalfan4Puck/PHL-Brains/issues) or [submit a pull request](CONTRIBUTING.md). An independent reproduction or a clear failed attempt helps the next person. We also need better tests for passing, defense, backhands and shooting.

**League pilot** · [Build a competition skater](LEAGUE.md). Public sign-ups are closed. Private league files stay private. GitHub contributions go to the shared research project. [MIT code](LICENSE) · [Replay data notes](phl_brains/ice/README.md)
