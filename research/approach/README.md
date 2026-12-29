# What do people do with their feet before a shot under pressure?

**Close to the net, nothing that we can see. In the second before, they point at the net and arrive fast.** We looked at 3,674 times that a player brought the puck inside 22 metres in 120 games. With a rival near and the puck already inside, no habit of the feet told the good carries from the others. In the last second outside, those who turned toward the net and came in with speed toward it got off more shots.

**Our bots come in too wide.** 38% of the entries by people gave a shooter a chance with a good look at the net, and 7% of those by bots. Over 88 recorded shifts the [learned shooter](../../examples/release/MOVING.md) would have had 25 chances in 42 minutes, 13 of them with a good look.

| | |
|---|---|
| Status | Answered for human play. The first new feet did not help in practice. [Short turns](#next-short-turns) are up for a test |
| Checked | Self-reported. A second look with a better test changed the answer once, see [what failed](#what-failed) |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code. Codex sent the exact conditions of its shooter and found the hole in them |
| Needs the game | No |

## What pays in the second before the line

We follow the skater from one second before the puck crosses 22 metres until he shoots, loses it or gives it away: 2,300 carries. The table shows how much more often each ending came, in points, for one spread more of a habit. One spread is a typical difference between two carries. The place, the speed, the facing and the rivals at the start are taken out of both sides.

| In the second before the line | Hard shot | On target | Lost to a rival |
|:--|--:|--:|--:|
| **Speed toward the net at the line** | **+8.9 [7.5, 10.2]** | **+4.3 [3.3, 5.3]** | +0.9 [−0.8, 2.6] |
| **Body turns to the net** | **+5.2 [3.7, 6.8]** | **+2.8 [1.7, 3.9]** | +1.5 [−0.3, 3.3] |
| **Path turns to the net** | **+5.1 [3.6, 6.7]** | **+2.7 [1.6, 3.9]** | +2.4 [0.5, 4.3] |
| Forward key | **+5.1 [3.4, 6.7]** | **+2.4 [1.1, 3.8]** | −1.5 [−3.1, 0.2] |
| Speeds up | **+5.4 [3.8, 7.0]** | +2.6 [1.5, 3.7] | −2.4 [−4.4, −0.4] |
| Pivot key | **−3.1 [−4.5, −1.7]** | −1.5 [−2.4, −0.6] | 0.0 [−1.9, 1.9] |
| Strafe key | −3.5 [−5.4, −1.5] | −1.9 [−3.5, −0.3] | **+4.4 [2.7, 6.1]** |
| Turning, either way | 0.0 [−1.7, 1.8] | −0.2 [−1.5, 1.2] | +2.0 [0.3, 3.7] |

Bold: it shows clearly in packs 1 to 8 and again in packs 9 to 12. Brackets are 95% intervals by games. For scale, 14% of all entries end with a shot on target, 32% with a hard shot and 24% with the puck lost to a rival.

- **It also pays with a rival near.** With one within 5 metres, turning the path to the net was worth 5.1 points more hard shots [2.6, 7.6]. With nobody there it was 5.2 [3.2, 7.1].
- **Inside the line nothing holds.** 823 carries had a rival blade within 3 metres. There are fewer of them, so an effect of the same size could hide. Speed toward the net has the same sign there, +3.0 on target [0.7, 5.3].
- **This is watching, not testing.** Somebody who wants to shoot turns to the net. The turn may be the plan and not the cause. Only a bot that does it can tell.

## Where he crosses the line matters more

With a rival blade within 3 metres at the line:

| | Entries | On target | Lost to a rival |
|:--|--:|--:|--:|
| Under 20 degrees off the middle | 322 | 16% | 27% |
| 20 to 40 degrees | 276 | 11% | 26% |
| **Over 40 degrees** | 438 | **4%** | 32% |
| His body between the rival and the puck | 410 | 15% | 29% |
| The rival on the puck's side | 626 | 7% | 29% |

These rows compare different situations, so part of the gap is that some chances are simply better.

**23 of 26 such entries by bots came from over 40 degrees.** The middle bot crosses the line 60 degrees off the middle, and people 36. The net is 43 degrees off his nose there, and 31 for people. The speed is the same, 7.5 and 7.6 m/s. The bots are our forwards, Rush and the house players on [eleven recorded series](../../examples/RINK.md), 58 entries in all.

## Can a shooter start, and does he see the net?

Codex gave us the exact conditions under which its shooter may start. One decision is enough for it, a thirtieth of a second. Then it found a hole in them: [a bot held the pose for nine decisions](https://dalfan4puck.github.io/PHL-Brains/film/cradle-full.html?shift=5&time=1.55) while it slid past the goal line. So we also ask how much net is in view: the angle between the posts, seen from where the puck will be 0.15 seconds later. From 20 metres straight in front that is 10 degrees, and 5 from the same distance at 60 degrees to the side.

| Share of entries | People | Bots |
|:--|--:|--:|
| A chance for the shooter | 44% [43, 46] | 31% [21, 42] |
| **A chance with 5 degrees of net or more** | **38% [36, 40]** | **7% [2, 14]** |
| A chance with a rival blade within 3 m | 19% [18, 21] | 24% [14, 34] |
| Our main measure | 15% [14, 16] | 26% [15, 36] |

- **When a bot gets a chance, there is little net to shoot at.** The middle chance shows 3.8 degrees of it, and 10.9 for people.
- **Most of the gap is that a bot never sees the net.** People have it in view, with the puck, for at least five decisions in 51% of their entries [50, 53]. Bots do in 17% [9, 28]. Once a person sees it, a chance follows in 72%. For bots it is 40% [10, 70], but that is only 10 entries.
- **Net in view pays.** People put 32% of their hard shots on target with less than 9 degrees in view, 39% from 9 to 12, 46% from 12 to 20 and 59% beyond that.
- **Our main measure misses this.** We fixed it before we looked: a slightly narrower pose, held for three decisions in a row, with a rival blade within 3 metres of the puck. By that measure the bots are not behind people at all. So we keep it, and do not trust it alone.
- **What is missing most often** with a rival near is the angle between the puck and the net. It is too small in 48% of the decisions of bots and 52% of those of people. Next comes the blade, which is not behind the puck in 50% and 43%.
- **For bots it is mostly the feet.** If distance and angle were always right, 69% of the entries with a rival near would have a chance, and not 39%. If only the hands were always right it would stay at 39%. That is 36 entries, so take it as a direction.

**Chances are rare.** In [36 real shifts](../../examples/release/MOVING.md) the shooter started seven swings in 18 minutes. That is the rate we count here on recordings, 16 in 42 minutes. This table counts every chance of our own forward, also after a pickup near the net. These are the starts D01 to D04 of each series:

| Recorded series | Minutes | Chances | With 5 degrees of net | Film would shoot |
|:--|--:|--:|--:|--:|
| Gather against Rush, 1v1 | 3.4 | 10 | 3 | 5 |
| Cradle against Gather, 1v1 | 4.0 | 3 | 2 | 2 |
| Edge against Rush, 2v2 | 3.3 | 1 | 0 | 1 |
| Gather Lines against Rush, 2v2 | 3.7 | 1 | 0 | 0 |
| Cradle Lines against Rush, 2v2 | 3.7 | 1 | 1 | 1 |
| Edge against Rush, 5v5 | 3.8 | 0 | 0 | 0 |
| Gather Lines against Rush, 5v5 | 4.0 | 2 | 2 | 1 |
| Cradle Lines against Rush, 5v5 | 4.0 | 2 | 1 | 1 |
| All eleven series | 41.6 | 25 | 13 | 16 |

This is Film, the first shooter. The next one, [Pulse](../../examples/pulse/README.md), accepts more poses and waits for 5 degrees of net by itself. It finds 49 chances on these recordings, 21 of them with net in view, and would shoot 17 times. So the hands accept more now, and the shots are as rare as before: one swing in two and a half minutes. Codex counted both shooters [with its own script](../../examples/pulse/README.md#does-the-forward-see-the-net) and got the same numbers.

## His weak side

**When the net is on his stick side, Cradle does not turn to it.** His feet follow two wishes at once: turn to the net, and curl after the puck. On that side the second cancels the first. These are the recordings D01 to D04, while he has the puck more than 22 metres out. Turning is in radians per second, and + is toward the net:

| | Wants to turn | Curls after the puck | Really turns | Puck on the backhand |
|:--|--:|--:|--:|--:|
| 1v1 against Gather, net on the stick side | 0.82 | −0.80 | **0.01** | 64% |
| 1v1 against Gather, other side | 1.08 | −0.36 | 0.39 | 18% |
| 2v2 against Rush, net on the stick side | 1.13 | −1.33 | **−0.14** | 97% |
| 2v2 against Rush, other side | 0.80 | 0.08 | 0.27 | 38% |
| People, last 1.5 seconds before the line, stick side | | | 0.46 | 71% |
| People, other side | | | 0.33 | 33% |

People have the puck on the backhand there too, but they turn anyway. The 2v2 rows are only 5 and 7 seconds, so take them as a direction.

**For people there is no weak side.** 13.5% of their entries end with a hard shot on target when the net was on the stick side a second before the line, and 13.9% when it was on the other. They lose a few more pucks there, 54% against 51% [+1, +6].

## How people turn

**Short and hard, not slow and steady.** We followed 7,855 carries for 1.5 seconds each. They start 22 to 45 metres out, with the puck under control for 0.3 seconds and the net 25 to 100 degrees off the nose.

| | Net on the stick side | Other side |
|:--|--:|--:|
| Mean turn toward the net | 0.40 | 0.34 |
| Hardest 0.2 seconds, middle carry | **1.36** | **1.21** |
| Part of the turning done faster than 0.75 | **80%** | **77%** |
| Still has the puck if he hardly turns, under 0.25 on average | 44% | 40% |
| Still has it at 0.25 to 0.6 on average | 51% | 44% |
| Still has it at more than 0.9 on average | 35% | 26% |

Then we took 4,539 single hard turns, faster than 0.75, and asked who still has the puck 0.2 seconds after the turn:

| | Net on the stick side | Other side |
|:--|--:|--:|
| Had it for less than 0.2 seconds before the turn | 42% | 36% |
| For 0.2 to 0.4 seconds | 56% | 47% |
| For longer | 59% | 52% |
| Turned for 0.2 to 0.7 seconds | 58% | 52% |
| Turned for longer | 43% | 35% |

**So let the puck settle, turn once, and stop.** A longer turn also leaves more time to lose it, and people turn when they feel safe. So this shows what good turns look like and not what causes them. Codex found the other half in the game: its [new wrist](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8188772300) keeps the puck better than the old hands in a sharp turn, and worse in a gentle one.

## So what should a bot do?

**From about 30 metres out, point the path at the net and cross the line with speed toward it.** Strafing costs pucks. Inside the line the feet can stay as they are.

### Next: short turns

`short` in [make_feet.py](make_feet.py) turns the way people do. The puck has to be settled for 0.3 seconds. Then he turns to the net with the full key, for 0.4 seconds at most, and goes straight until the puck has settled again. Outside the turn he is Cradle, decision for decision. We took the four numbers from people before any run of it.

```sh
python -m research.approach.make_feet teams short
python -m research.approach.make_feet alone short
```

Memory cell 1 is below zero while he turns, so a learned wrist can take over for just that time. The way to beat this page is a brain that gives the shooter more chances with net in view and does not lose more pucks.

## What failed

- **Our first test was too kind.** It compared each good carry with the five most similar others. It said that turning loses pucks, and that a skater with a rival near should go straight on. Then we shuffled the outcomes so that the feet could not matter. The test still found a habit in 7 to 9% of the tries for lost pucks. (`run.py` has only the new test.) Its error bars were 1.2 to 1.8 times too small. We replaced it, and both findings went away. The new test finds 3 habits in 9,600 shuffled tries.
- **The feet do not tell a hit from a miss.** Among 223 hard shots under pressure, no habit separated shots on target from the others. `run.py` does not repeat this.

## Limits

- **No plan is visible.** We see where people went, not what they wanted.
- **The 58 bot entries are a mix.** 27 are by our forward, 19 by the other one and 12 by house players. They are too few to split.
- **We chose 5 degrees after we saw the numbers.** With 7 it is 35% for people and still 7% for bots.
- **22 metres is our choice,** and so are 3 and 5 metres for a rival. The gate of the shooter ends at 21.5.
- Packs 13 to 15 and the starts D05, D06 and T01 to T18 were not read.

## Run it

```sh
python -m pip install numpy==2.3.5
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12
python -m examples.rink all lines --fetch
python -m research.approach.run --shooter film pulse
```

It takes about five minutes and writes [results.json](results.json). Leave out `--shooter` for the first tables only.

```sh
python -m research.approach.sides
```

One minute more for the two sides and the turns, in [sides.json](sides.json).
