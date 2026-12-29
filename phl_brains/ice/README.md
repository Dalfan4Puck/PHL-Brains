# PHL replay data

These are real 30 Hz PHL ranked recordings converted to numeric trajectories for training Puck bots. They include the puck, every active skater, their blades and the goalies, movement labels and stick contact events. The data opens directly in Python. You do not need a game installation, a PHL account or access to a server.

[Download the full games on GitHub](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/replays-2026-12-v1) · [Small pack manifest](manifest.json) · [Full game catalog](matches.json) · [Challenge](../../BENCHMARK.md)

## Two datasets

| | Games in the checkout | Full-game release |
|---|---|---|
| Scope | 12 separate PHL Elite ranked games | 150 PHL ranked games from December 19–28, 2026 |
| Content | 576 three-second approaches and 72 eight-second plays | 4,344,240 active-play frames, 40.22 hours |
| Game builds | 1572 | 58 games on 1572 and 92 on 1692 |
| Training | E01–E07 | Packs 1–12, G001–G120 |
| Development | E08–E09 | Pack 13, G121–G130 |
| Public test | E10–E12 | Packs 14–15, G131–G150 |
| Size | 26.7 MB, included | 1.73 GB in 15 optional ZIPs of ten games |

Each game belongs to only one split and the two datasets use different source recordings. People may recur across games. Test and development material are public to make scoring reproducible. Fit models and estimate normalization constants on training games only. For the recent games, newer matches are reserved for development and test. Keep build changes in mind when interpreting a difference.

## Read the starter data

```python
from phl_brains.challenge import clips

race = next(clips())                         # training only by default
frame = race.frame(29)                      # first decision
me = frame.players[race.focus]
print(race.id, me.x, me.z, me.bx, me.bz, frame.puck)
for clip in clips("train", "play"):          # eight-second plays
    for frame in clip.frames():
        if any(b.enters for b in frame.players):
            print(clip.id, frame.puck.vx)
            break
```

Each compressed JSON Lines file holds 54 non-overlapping clips from one game. The first 48 use a single recorded stick entry at tick 48, a puck height up to 0.72 m at contact and at least 19 prior ticks without a recorded stick entry or exit. At tick 30, the skater is 2–19 m away horizontally and puck speed is at most 29 m/s. The skater is upright through contact. These clips deliberately select successful human approaches. They are unsuitable for estimating the real-world frequency of missed pickups.

The six longer plays per game include a stick entry at tick 120 and a puck speed of at least 18 m/s within the following 12 samples, counting that tick. They are examples of fast puck motion. A shot, completed pass or intentional release cannot be inferred from speed alone.

## Use the full-game release

Run these commands in a checkout. The first lists sizes. The second downloads only pack 1, verifies its SHA-256 and keeps it under the ignored `local/replays/` directory. A valid cached pack is reusable offline. You can also download the matching ZIP manually and keep it unopened in that folder. Use `--dir` to change the location.

```sh
python -m phl_brains data --list
python -m phl_brains data --pack 1
python -m examples.train_pickup --pack 1 --out larger.brain.json
python -m phl_brains bench larger.brain.json
```

The optional trainer adds up to 48 non-overlapping races per game to the seven original training games. Pass multiple pack numbers separated by spaces. For models that can learn from all the shifts, stream the entire archive.

```python
from phl_brains.challenge.archive import blocks, races

for block in blocks(1, game="G001"):
    if not block.five_on_five:
        continue
    for offset, frame in enumerate(block.frames(), start=block.offset):
        # (game, shift, offset) identifies a recorded frame.
        assert len(frame.players) == len(block.roster)
        # Train on the measurement fields here.

approach = next(races(1))
print(approach.id, approach.frame(29).puck)
```

`blocks` and `races` never download files. They stream local ZIPs directly without extracting paths or executing serialized programs. Each ZIP contains ten gzip-compressed JSON Lines files. The [catalog](matches.json) gives build, tier, period count, tick count, 5v5 tick count, blocks, shifts, stick entries, byte sizes and checksums. Full games cover **active play**. Warmups, intermissions, stopped clocks, spectator footage and chat are omitted.

### Selection and continuity

We checked recent PHL Elite and NA ranked v8 recordings in reverse date order, screening out objects under 16 MB. Each selected game reached GameOver with a decisive score, has at least three periods, 26,000 live ticks and at least 96% standard 5v5 frames. The set contains 39 Elite and 111 NA ranked games. 4,316,242 frames have four skaters plus a goalie on each team. Brief lineup changes, substitutions or pulled goalies can produce other formations in the remaining frames. The selection favors completed, mostly full-strength games, so it does not represent all hockey.

A **shift** in the data is a continuous recording interval. A new period, gap, roster or hand change, replacement puck or large position jump starts a new shift. A block contains up to 240 frames of one shift. Join consecutive blocks only if game, shift, roster and offset agree. Reset recurrent state when these boundaries change. Slot order can change across intervals.

## Schema for any language

Each line is a JSON object. In the small pack it contains `id`, `focus` (zero-based player slot), `hands` and `frames`. Players 0–3 and 5–8 are skaters, 4 and 9 goalies. The first team attacks positive Z. The second attacks negative Z. The focus is selected using future contact information. **Do not feed that label to a model trying to predict who will get the puck.**

In a full game the keys are `shift`, `offset`, `period`, `roster` and `frames`. Each roster entry is `[attack_sign, hand_sign, goalie_flag]`. A positive hand sign means right-handed. These files have no focus label.

Every frame is an array `[puck, player0, player1, ...]`. Coordinates use X across the rink, Y up and Z down its length. World distances are metres, velocities metres per second. The files store scaled integers. Python's `frame()` and `frames()` already convert them. If parsing raw JSON, divide **every puck value and player indices 0–15 by 1000**. Keep the remainder as integers.

| Zero-based fields | Python names and meaning |
|---|---|
| Puck 0–5 | `x, y, z, vx, vy, vz` |
| Player 0–3 | `x, z, vx, vz` for the body |
| 4–5 | `fx, fz` horizontal unit facing vector before rounding |
| 6 | `stamina` clamped to 0–1 |
| 7–12 | `bx, by, bz, bvx, bvy, bvz` working blade center and velocity reconstructed from rigid-body pose |
| 13–15 | `nx, ny, nz` hand-oriented blade-face axis estimated from pose and blade notch |
| 16–19 | `sprint, pivot, brake, fallen` observed states |
| 20–22 | `strafe, drive, roll` digital skating axes and blade notch |
| 23–24 | `enters, exits` recorded stick-puck event counts this tick |
| 25–28 | `left, right, left_pad, right_pad` goalie extension flags and pad states |

Raw mouse deltas, private decisions, precise collision normals and the identity of an intended receiver are unavailable. An observed state can differ from a requested control. A stick event alone does not prove possession. The face axis is an estimate. Keep future frames, contact labels and other players' inputs out of causal policy observations. Use [Race.view](../challenge/race.py) for the challenge's public sensor timing.

## Sharing

This release supplies derived numeric tracks for bot training, evaluation and collaboration. Original game containers, player names, chat, Steam and network identifiers, server metadata, game binaries and private league entries are excluded. Slot order is local to each clip or interval. Do not try to identify players or link their motions to accounts. The [MIT license](../../LICENSE) covers the code. Cite the PHL Brains replay release, its version, data splits and pack numbers when reporting experiments.
