# Pickup drill, version 2

**Can your brain get its blade on a loose puck, softly and soon?** Version 1 swung the stick on the wrong side. This one has the game's stick, sprint and skating, and your brain plays on top of a copy of the house player. It needs Python and NumPy, and takes about 20 seconds.

It is a quick first check. It has no rivals and ends at the first touch, so it cannot tell you whether you keep the puck or win. [Test that in the game](../../BENCHMARK.md).

## Scores

| Brain | Points | Soft, 100 slow pucks | Soft, 100 races | Points on the real house player | Pack 13: copy / real |
|---|--:|--:|--:|--:|--:|
| [Bend](../../examples/bend.brain.json) | **38** [33, 42] | 69 | 59 | 33 [29, 38] | 37 / – |
| [Gather](../../examples/gather.brain.json) | **36** [32, 41] | 69 | 56 | 34 [29, 38] | 35 / 28 |
| [Route](../../examples/route.brain.json) | **36** [32, 41] | 68 | 57 | 33 [29, 38] | 35 / – |
| [Glide](../../examples/glide.brain.json) | **21** [17, 26] | 30 | 41 | 18 [14, 23] | 20 / 18 |
| [Rush](../../phl_brains/starters/rush.brain.json) | **10** [6, 14] | 6 | 22 | 11 [7, 15] | 6 / 12 |
| House player alone | **9** [6, 13] | 6 | 20 | 11 [8, 15] | 6 / 12 |
| [Stride](../../examples/stride.brain.json) | **9** [5, 12] | 3 | 20 | 12 [8, 16] | 8 / 10 |
| [Edge](../../phl_brains/starters/edge.brain.json) | **8** [5, 12] | 3 | 19 | 12 [8, 16] | 8 / 10 |
| *Four useless brains* | | | | | |
| [Parker](cheats/parker.brain.json) stops an arm's length away | **2** [0, 3] | 0 | 6 | 2 [0, 3] |  |
| [Hoverer](cheats/hoverer.brain.json) holds the blade above the puck | **1** [0, 2] | 0 | 2 | 1 [0, 2] |  |
| [Sprinter](cheats/sprinter.brain.json) sprints through, stick straight ahead | **9** [6, 12] | 12 | 14 | 9 [6, 13] |  |
| [Slider](cheats/slider.brain.json) throws itself at the puck | **0** [0, 0] | 0 | 0 | 0 [0, 0] |  |
| *Two simple chasers, see the limits* | | | | | |
| [Chaser](probes/chaser.brain.json) skates straight at the puck, blade on it | **38** [33, 44] | 69 | 39 | 38 [33, 44] |  |
| [Charger](probes/charger.brain.json) the same at a sprint | **38** [32, 43] | 64 | 40 | 38 [32, 43] |  |

Points on training starts with 95% intervals from redrawing whole games. Pack 13 was scored once, after the rules were fixed.

**Does it agree with the game?** Partly. Against Rush in twelve 1v1 shifts each, these brains [got to the puck first](../../progress/recovery.md):

| | Edge | Stride | Glide | Gather |
|---|--:|--:|--:|--:|
| Game, first to the puck | 10 of 36 | 13 of 39 | 16 of 33 | 36 of 39 |
| Game, and kept it for 0.2 s | 5 | 6 | 15 | 32 |
| Drill on the copy, reached the slow puck, of 100 | 4 | 4 | 32 | 73 |
| Drill on the real house player | 36 | 36 | 71 | 90 |
| ... and softly | 12 | 12 | 31 | 71 |

Edge, Glide and Gather come out in the right order and Gather's lead is large. Edge and Stride tie. We knew these results when we built the drill, so this is a check and not a prediction. The copy is a weaker player than the real one, so it makes Edge look worse than it is. Compare brains, not levels. It cannot separate Gather, Route and Bend. In the game Route got there first more often than Gather in the same six starts (32 of 38 against 24 of 33) and Bend less often in 18 others (79 of 105 against 80 of 96).

## Run it

From the repository root:

```sh
python benchmarks/v2/drill.py my.brain.json --against examples/gather.brain.json
python benchmarks/v2/drill.py my.brain.json --house
python benchmarks/v2/drill.py my.brain.json --split dev
```

`--house` uses the real house player. It needs PyTorch and the weights that `python -m phl_brains match verify` downloads, but not the game, and takes one to two minutes. Check a promising brain with it. Run `--split dev` once, when nothing will change any more.

## What happens

1. Your skater is alone with a loose puck. He starts with the speed, stamina and stick of a recorded person.
2. Of the 200 starts, 100 are **races** from full games, where the puck follows the recording while no stick touched it. The other 100 have a **slow puck**, at rest or up to 4 m/s, 3 to 9 m away. [How they were drawn](make_starts.py)
3. The base player and your brain decide 30 times a second for 2.5 seconds. Against 4,792 real skating intervals [the drill's skater](feet.json) is 7 cm off after a second. Version 1's skater is 53 cm off, even with the right sprint rule.
4. A start ends when the puck is within 0.30 m of the blade, a line half a metre long, that is at most 0.12 m above it.

**Points:** 100 for a soft touch at once, falling evenly to 0 at 2.5 seconds. Anything else is 0. **Soft** means on skates for the last three ticks, with the blade under 9 m/s against the body and at most 8 m/s against the puck. The program also prints rough touches, misses and the seconds spent waiting near a slow puck.

## Know its limits

- **The base player decides the result.** On a simple player that skates straight at the puck, Edge scored 40 and Gather 7. Gather repairs a fault of the house player, and the simple one does not have it. That is why the drill carries a [copy](copy.json) of the real one, learned from 638 other training starts.
- **Below about 12 points you see no difference.** Sprinting through with a stiff stick scores as much as Edge.
- **It is blind to everything after the touch.** Two brains that do nothing but chase the puck score as much as Gather. We played them against Rush in the [pond](../pond/README.md), a simulated 1v1. They were no trick of the drill: there too they got and held the puck about as often as Gather. But they did not take one shot. Neither has played the real game.

| Simulated: six starts, both sides, one seed | Edge | Gather | Chaser | Charger |
|---|--:|--:|--:|--:|
| First to the puck | 15 of 50 | 41 of 46 | 39 of 40 | 41 of 41 |
| Kept it for 0.2 s | 7 | 36 | 32 | 34 |
| Control a minute | 2.3 s | 7.9 s | 9.6 s | 8.1 s |
| Shots | 2 | 5 | 0 | 0 |

This was version 3 of the pond. The project's own count of approaches leaves out a skater whose blade is already near the puck when he comes in, so it shows none for the two chasers. This table counts them for everyone, and also counts pucks a skater pushed ahead himself.

## Learn the two networks again

[train.py](train.py) rebuilds both files from [the real skating table](../../examples/retrieval/README.md) and packs 1-12. The [skater](feet.json) takes two minutes on one core, the [copy](copy.json) six. The copy comes out byte for byte the same on our machine. The skater does not, because its first training was stopped by a clock. The script counts steps, so two rebuilds give the same file. A rebuilt skater is 6.8 cm off after a second instead of 6.5. On it, seven brains scored within 1.3 points of the table.

These files are frozen. A correction belongs in a version 3.
