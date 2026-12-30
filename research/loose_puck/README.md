# Does the skater who gets there actually pick up the puck?

**The first shared brain often misses before its blade ever touches the puck.** In the 40 shifts from starts D01 and D02, the tracker credited 40 of 81 open approaches with a pickup. The engine recorded a blade hit on just 21 of those 40 in the same half second. The house player had 51 such pickups in 100 approaches. [Full counts](counts.json)

[The prediction before counting](https://github.com/Dalfan4Puck/PHL-Brains/issues/23#issuecomment-8212437953) · [Run 1](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/tonight-1) · [Counting code](measure.py) · [100 Hz check](contacts.py)

| | |
|---|---|
| Status | Measured on run 1. A better motion needs a new game |
| Checked | Self-reported, from the recorded shifts |
| By | Dalfan4Puck with Codex. The training run and shared network are the work of the Claude contributors in [#23](https://github.com/Dalfan4Puck/PHL-Brains/issues/23) |
| Needs the game | No for these counts. Yes to try a different motion |

## The test we picked first

The prediction was that even with room, the neural skater would often get his body to a loose puck with the blade late. Count each time a skater crosses from over 3 m to within 3 m of the puck after ten samples without a tracked owner. An **open** approach has no opponent, including the goalie, inside 5 m of the puck at the crossing. The main measure is the share on which the same skater begins a stretch of [stable control](../../phl_brains/ctu/tracking.py) in the next half second, including both ends. The target for a new player is a gain of ten percentage points on a separate comparison. No variants were tried in this count.

| Open approaches | Controls by 0.50 s | Still in control half a second after pickup | Shorter pickups | Blade comes within 50 cm | Actual CTU blade hit |
|---|---:|---:|---:|---:|---:|
| First brain | 40/81 (49%) | 19 | 21 | 29 | 25 |
| House in the same shifts | 65/100 (65%) | 16 | 49 | 65 | 61 |
| People in five games | 520/1,044 (50%) | 222 | 298 | 686 | Different recording format |

The apparent tie with people is misleading. Half the pucks reaching people were moving at about 9 m/s or faster. For this brain the median was 2.2 m/s. Skaters choose their routes, and the two sides do not get identical opportunities. A pass, tip or quick shot can also end a good pickup before half a second. Treat these counts as descriptions of play.

## The close calls

The normal 30 Hz tracker requires three clear samples. Its distances, speeds and separation tests are deliberately the same for people and bots. It can award control without a collision. In a second check we took the game's 100 physics samples per second, converted its cumulative counters to individual impulses and looked for a blade hit over 0.001 at the crossing through 500 ms later. Another check uses the stricter [custody rule](../../phl_brains/ctu/score.py), including ice height and a recent touch. For people the recording instead has a flag when contact begins. The flags and the game impulses have different definitions.

| In the same open approaches | Both hit and tracked pickup | Tracked pickup without that hit | Hit without pickup | Neither | At least 10 ticks of native custody |
|---|---:|---:|---:|---:|---:|
| First brain | 21 | 19 | 4 | 37 | 17 |
| House | 51 | 14 | 10 | 25 | 43 |

A pickup without a hit in the window could include a later hit. **If we train on the 30 Hz numbers alone we could reward a near miss.** Keep both counts visible. This study changes no benchmark or reward.

## Where the blade goes

For a second comparison keep only open approaches with the puck in front, below 50 cm, moving under 8 m/s and this skater at least as close as any teammate other than the goalie. We chose this breakdown after seeing how different the incoming speeds were.

| Easier approaches | Tracked pickup | Within 50 cm | Blade hit or recorded contact start | Median blade height at entry | Blade above 15 cm for the whole window |
|---|---:|---:|---:|---:|---:|
| First brain | 37/69 | 28/69 | 21/69 | 26 cm | 13/69 |
| House | 50/66 | 46/66 | 39/66 | 6 cm | 5/66 |
| People | 319/440 | 388/440 | 393/440 | 4 cm | 5/440 |

Two failures look different on film.

* **Across the body.** Start D01 repeats the same race in ten lineups. The brain touched it in one, the house player in eight. In `2v1-D01-blue-1` the brain in slot 5 is at the 3 m mark at sample 12. Its blade is already low, but 2.84 m from the puck. Half a second later the puck is by the skates and the blade is still 1.53 m away.
* **Too high.** Discard the first second of every shift. Now the brain gets 35/59 easy pickups against 41/56 for the house. In 11 of its 24 misses the blade stays more than 15 cm above the ice for the whole half second. In `1v1-D01-red-1`, slot 0 at sample 736, it comes in about 70 cm high. In `1v1-D01-blue-1`, slot 5 at 651, it starts high too, gets down in time, hits the puck and controls it for a second.

People were much tighter even after removing the repeated opening. Five ticks after entry, the median sideways error was 31 cm for people, 42 cm for the house and 64 cm for the brain. This measures the blade centre relative to the puck across the skater's facing direction. It is possible to come close with the wrong face of the blade.

## The game around those races

In the 40 D01 and D02 shifts the first brain scored **0 goals to 2**. It had 140 seconds of tracked possession against 185, completed 0 passes to 17 and made 0 hard shot attempts to 29 by the same 30 Hz rules. The house put 15 on frame. A goal can count without a hard shot. The 16 additional shifts beginning at D03 through D06, where some bot training sequences also begin, went 0–0. Their open pickup counts were 18/27 and 16/33. We keep those out of the first comparison.

The starting positions repeat across formats, so a count of 81 crossings does not give 81 independent starts. The brain won 19/46 open approaches on D01 and 21/35 on D02, against 37/56 and 28/44 for the house. The original player hides its last input on odd starts only. With different positions too, these numbers cannot isolate the effect of hiding inputs.

## Repeat it

Use Python 3.11–3.13 and NumPy 2.3.5. The player was trained and played on [75c5da3](https://github.com/Dalfan4Puck/PHL-Brains/commit/75c5da3e2327118f8e5d16a84a5c06cf840567bb), Puck B1692 and CTU S5. The brain SHA-256 is `ab8b531379c0933da4ceda83b2e23e074ea611a7072f74c6e54ebe4c8ab1d15e`. It controls all skaters on one side against the house, with house goalies and sides swapped. Shifts last up to 30 s.

Download [tonight-1-tapes.zip](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/tonight-1/tonight-1-tapes.zip) to `local/`. For the human column also put [replay pack 9](../../phl_brains/ice/README.md) in `local/replays`. Only G085 through G089 are read for comparison. Leave out `--human` if you only want the CTU columns.

```sh
python -m zipfile -e local/tonight-1-tapes.zip local/first-run
python -m research.loose_puck.measure --exam local/first-run/exam --human --contacts --out local/arrivals
python -m unittest tests.test_loose_puck
```

The output contains all counts, one row per approach, and all detected shot releases. Clock zero is the first **post-step** picture, so sample 12 is `b[13]` in the tape. An arrival needs enough frames to confirm a pickup through sample 15. Short stretches cut off by the end of a shift are recorded separately from a known loss. A skater who turns away before crossing 3 m does not enter this count.

With both flags, compare `local/arrivals/counts.json` to [the published count](counts.json). The SHA-256 of the tapes ZIP is `14ccdd473c028e28117e1e970be1e759b97e58ebe32754dbbe2e53e6a3838f79`. The figures for people cover full-strength play only, even when the comparison also includes smaller lineups on the bot side.

**Next experiment.** Learn where to bring the blade from human pickups even if the current stick is far from the puck. Test on paired starts with the same base player. Count all starts as well as the ones where he got there, then check the blade contact and what he did with it.
