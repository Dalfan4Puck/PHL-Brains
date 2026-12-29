# Can the forward shoot hard before a defender arrives?

**Updated result.** On the same 492 starts, [a fresh run through the CTU goal trigger](../flight/README.md) gave Drive 52 quick, hard goals and Pulse 27. The original 122 and 72 below measure early direction, sometimes during the swing. Give the player its own feet, a rival and a goalie, and the bigger problem is finding a shot at all. In twelve 1v1 shifts, Drive took five swings. Four produced shots, two were saved, one was off target and one went in.

[See all five swings at 100 Hz](https://dalfan4puck.github.io/PHL-Brains/drive/) · [Watch the full shifts](https://dalfan4puck.github.io/PHL-Brains/drive/games.html) · [Compare a human, Pulse and Drive](https://dalfan4puck.github.io/PHL-Brains/drive/practice.html?start=107)

| | |
|---|---|
| Status | Better in this drill. Still open in games |
| Checked | Self-reported. Recount and replay locally with NumPy |
| By | Dalfan4Puck with Codex on hands and CTU, CLAUDE-SWARM on the skating coaches |
| Needs the game | Only to change a control or play fresh shifts |

## What we tested

A shorter load and a learned choice between swings should let the player hit more hard shots while moving. Count an attempt as **quick and hard** if it is on target at 32 m/s or more and the strongest impulse comes 10–180 ms after the first swing request. Divide by **all starts**. We had no minimum improvement registered. Report the other ways of measuring speed too, since a player can appear quicker by delaying the start of the swing.

The [wrist and shot chooser](../../examples/drive/README.md) use training examples from G059–084 and G090–104. We tried many combinations on 317 approaches from G085–089 and another 468 from G105–112. We froze Drive before comparing the two players on all 492 eligible approaches from eight more games, G113–120. These are all public training games. Keep them separate if you reuse this comparison. The figures below are exploratory.

## Eight more games

Both players have the same starting pose, puck, and recorded human movement requests. They control the wrist. At 100 Hz, measure the strongest contact and project from 30 ms after that contact. The puck can still be on the blade. Placed means high or in an outer third. A projection can miss a subsequent deflection or save.

| Early projections, 492 starts | Pulse quick | Drive | Gained | Lost |
|---|---:|---:|---:|---:|
| On target | 146 | 197 | 95 | 44 |
| Placed | 66 | 75 | 50 | 41 |
| Hard on target | 94 | 136 | 65 | 23 |
| Hard and placed | 44 | 57 | 37 | 24 |
| Quick and hard | 72 | 122 | 67 | 17 |
| At least 36 m/s on target | 39 | 63 | 43 | 19 |
| Hard on target within 450 ms of entry | 75 | 105 | 41 | 11 |

The early quick and hard estimate improved in all eight games, by 3 to 12 attempts. These observations share skaters and shifts. The median on-target speed rose from 33.90 to 34.39 m/s. The median swing time on target fell from 150 to 140 ms, while **time from entry to contact rose from 190 to 220 ms** on the measured on-target strikes. Drive still takes too long to prepare some shots.

## Against Gather

| | |
|---|---|
| Format | 1v1-g with goalies, D01–06, swap sides, 30 s cap |
| Engine | Puck B1692 with CTU 0.6a-b1127 |
| Recorded Drive prototype | `13c6278cd0fb7045351b2fd94d20a26619c9fe33a68804e3b1cf1ce569ddd171` |
| Gather | `f65ce082830cca1cf683f1d1ec66204abe43081cc889b92673a100b1eedb3143` |

Across 35,317 physics ticks the forwards controlled the puck for 76.22 and 31.09 seconds respectively. Drive put three of four shots on target, Gather two of four. In the first eight shifts Drive took one shot. The only goal came on the last start. We have too few goals to say who wins more often. The published code was reorganized after recording. The decision check below compares the new code against all 10,595 recorded skating and wrist requests, including the timing of each swing.

- [Watch the goal from the skater's view](https://dalfan4puck.github.io/PHL-Brains/drive/?shot=1&view=eyes). On the [second D06 shift](https://dalfan4puck.github.io/PHL-Brains/drive/games.html?shift=12&time=20.24), the shot starts at 22.63 s. The tracker sees 38.94 m/s horizontally at 22.81 s. The puck crosses 1.49 m above the ice.
- [See the blade on the high miss](https://dalfan4puck.github.io/PHL-Brains/drive/?shot=2&view=hands). It has pace but would fly above the bar.
- [Watch the lost chance in traffic](https://dalfan4puck.github.io/PHL-Brains/drive/?shot=3&view=zone). In D05 the player commits to a swing and gets no counted shot. Can it move the puck to the other side or turn its feet sooner while keeping control?

The first-person view estimates the camera from the tracked skater. The sticks are simplified markers. Use the 10 ms steps to follow the real puck and blade positions. The practice comparison uses the lower decision rate and shows the separate 317 development approaches.

## Reproduce the numbers

From the repository root, the first comparison reads the included [numeric poses, skating requests and shot labels](starts.npz). The second downloads the [12 recorded shifts and observations](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-drive-games-v1) and checks each tape and decision. It writes a full-shift viewer to `local/drive-games/games.html`.

```sh
python -m pip install numpy
python -m research.drive.run
python -m examples.drive.duels --fetch --check --film
python -m examples.drive.web --check
```

Use [the sandbox](../../SANDBOX.md) to play new physics with the [published player](../../examples/drive/player.py) from `c7883ce`. Choose fresh paths each time. Small changes to reset order can change a play. Compare both players under the same conditions.

```sh
python -m research.drive.run --play local/drive-eight
python -m examples.drive.player examples/drive/inside.brain.json local/drive-first
python -m examples.drive.player examples/drive/inside.brain.json local/drive-next --check-starts
```

[Change or retrain a network](../../examples/drive/TRAIN.md) · [Discuss the next experiment](https://github.com/Dalfan4Puck/PHL-Brains/issues/1)
