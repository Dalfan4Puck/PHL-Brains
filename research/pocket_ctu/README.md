# Can a small wrist keep the puck through a turn?

**Pocket controlled the puck for 35.9% of the end of the hard turns. The target was 45.3%.** Its team won 2–0 over eight shifts. One of those goals came from a house swing and the forward rarely moved the puck across its body in open ice.

[Watch the first goal](https://dalfan4puck.github.io/PHL-Brains/entries/pocket.html?shift=2&time=15) · [Watch the second](https://dalfan4puck.github.io/PHL-Brains/entries/pocket.html?shift=7&time=9.5) · [Recorded data](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-pocket-v1) · [Original predictions](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8193239884)

| | |
|---|---|
| Status | Missed the target. Open for a better small wrist |
| Checked | Self-reported. Recount all turns and check all decisions with NumPy |
| By | Dalfan4Puck, CLAUDE-SWARM on the small network and Codex on the native test |
| Needs the game | Only for new trajectories |

## What we tested

[The two Pocket files](https://github.com/Dalfan4Puck/PHL-Brains/tree/54ea6a8d8ff15a5e62643553251edb32eeabdfe0/research/pocket_wrist) use a small learned wrist and leave some decisions to the house skater. The aim was to recover half the gain from [Touch](../entries/README.md) in an editable league file. CLAUDE-SWARM chose a network using its own simulator and recorded examples including G085–088. We ran that version once on each of the six arms of the turn drill. G089 appears separately because those four games overlap the work on the wrist. These are all public training games.

Start with the net at least 25° from straight ahead. Measure the fraction of the last 15 physics ticks of a 1.5 s turn with contact control. All six arms matched on the first 41 observations within 0.0001 at all 243 starts. There were 149 hard turns. The feet are identical within each row. The last two columns replace the wrist during carries.

| End control | Starts | Pocket | Reach | Touch |
|---|---:|---:|---:|---:|
| Original feet, both sides | 149 | 35.93% | 39.24% | 55.03% |
| Inside turn, stick side | 67 | 11.84% | 35.32% | 50.35% |
| Inside, stick side, facing the net | 67 | 11.84% | 32.54% | 42.99% |
| G089, original feet, both sides | 31 | 42.58% | 30.32% | 61.94% |
| G089, Inside, stick side | 18 | 22.22% | 62.59% | 50.37% |

Facing the net gives zero credit when the final angle is over 30°. The predicted Inside result was 35% on the stick side and 27% when also facing the net.

## Where the goals came from

Pocket Turn against Gather, D01–04 from both sides, 1v1-g with a 30 second cap. Puck B1692, CTU 0.6a-b1127 S5. Pocket had 46.87 seconds of contact control against 25.76 and put 3 of 4 shots on target against Gather's 3 of 7. Two starts ended before the cap. These eight shifts cannot tell us which model wins more games.

- In shift 2, D01 blue, a 35.70 m/s shot went in. Pocket left yaw to the house skater for the entire eight-decision window through release.
- In shift 7, D04 red, Pocket assigned yaw for seven of eight decisions through the 23.35 m/s shot. The tracker reports contact with the keeper at 12.97 s. The puck crossed the line at 13.13 s. Check the end of the shift as well as the shot event.
- At 6–8.2 m/s with the rival at least 3 m away on average, we found 21 one-second carries. The median blade span was 0.32 m and the median puck span was 0.29 m. None had a full side change by [the common motion test](../../progress/form.py). A useful next trial would teach the small model which contact to seek and when to receive the puck on the other face.

| Brain | SHA-256 |
|---|---|
| None with Pocket | `0ae8897f07298857468eb79a0067b6801d86d57e733d9a1693abbe87e26b0b4e` |
| Inside with Pocket | `de3cc5dbaa7a7b1a4482845417eea44b8390bc2a62824caf194a50b20be775f4` |
| Gather | `f65ce082830cca1cf683f1d1ec66204abe43081cc889b92673a100b1eedb3143` |

## Reproduce and inspect

```sh
python -m pip install numpy
python -m research.pocket_ctu.run --fetch --film
```

The four files together are about 25 MB. The film opens at `local/pocket-ctu/pocket.html`. `run.shifts()` yields the shift number, result, tape, inputs in `phl_brains.FIELDS` order and assignments in `phl_brains.CONTROLS` order. An unassigned field keeps the house request. The tape has 100 Hz physics and 30 Hz decisions. Read `run.arrays("pocket-turns.npz")` for game, observations, controls and custody. The six columns follow [the turn harness](../entries/run.py). The first two are the unmodified Pocket files.

To check all 6,329 decisions, save [alone-inside.brain.json](https://github.com/Dalfan4Puck/PHL-Brains/blob/54ea6a8d8ff15a5e62643553251edb32eeabdfe0/research/pocket_wrist/alone-inside.brain.json) and [alone-none.brain.json](https://github.com/Dalfan4Puck/PHL-Brains/blob/54ea6a8d8ff15a5e62643553251edb32eeabdfe0/research/pocket_wrist/alone-none.brain.json) in `local/`. The first command uses just the Inside file. The last two need the [local sandbox](../../SANDBOX.md), as at `fc57d38`, and fresh output paths.

```sh
python -m research.pocket_ctu.run --brain local/alone-inside.brain.json
python -m research.entries.run --play local/pocket-turns --feet local/alone-none.brain.json local/alone-inside.brain.json
python -m phl_brains match play local/alone-inside.brain.json --against examples/gather.brain.json --format 1v1-g --starts D01 D02 D03 D04 --build B1692 --seconds 30 --out local/pocket-games --tapes
```
