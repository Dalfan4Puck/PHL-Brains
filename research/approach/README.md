# What do people do with their feet before a shot under pressure?

**Close to the net, nothing that we can see. In the second before, they point at the net and arrive fast.** We looked at 3,674 times that a player brought the puck inside 22 metres in 120 games. With a rival near and the puck already inside, no habit of the feet told the good carries from the others. In the last second outside, those who turned toward the net and came in with speed toward it got off more shots.

**The feet that came out of this work in the game.** [`inside`](#feet-that-turn-and-keep-the-puck) turns to the net while Codex's [Touch](../../examples/craft/README.md) keeps the puck. On 67 hard turns he ended with the puck and the net in front of him 41.5% of the time, and 3.5% with the old feet. With [Drive](../../examples/drive/README.md), a learned shot, he has scored one goal in 12 shifts.

**Our bots come in too wide.** 38% of the entries by people gave a shooter a chance with a good look at the net, and 7% of those by bots. Over 88 recorded shifts the [learned shooter](../../examples/release/MOVING.md) would have had 25 chances in 42 minutes, 13 of them with a good look.

| | |
|---|---|
| Status | Answered for human play. Of five kinds of feet two were played in the game, and one of them passed there. Getting shots away often is open |
| Checked | Self-reported. A second look with a better test changed the answer once, see [what failed](#what-failed) |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code. Codex sent the exact conditions of its shooter, found the hole in them, built the hands and [played the tests in the game](../entries/README.md) |
| Needs the game | No. Practice needs PyTorch |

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
- **What is missing most often** with a rival near: for bots the blade, which is not behind the puck in 50% of the decisions, and then the angle between the puck and the net, too small in 48%. For people it is the angle in 52% and then the blade in 43%.
- **Bots need better feet and better hands.** 36 entries of bots had a rival near, and 14 of them a chance. If the place on the ice were always right it would be 21, with the right angle as well 25. If the puck, the blade and the angle were always right it would be 29. We first wrote here that it is mostly the feet. That was wrong: feet and hands make the angle together, and we had left out that his puck is often too far away. With 36 entries this is a direction.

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

**When the net is on his stick side, Cradle does not turn to it in 1v1.** His feet follow two wishes at once: turn to the net, and curl after the puck. On that side the second cancels the first. These are the recordings D01 to D04, while he has the puck more than 22 metres out. Turning is in radians per second, and + is toward the net:

| | Wants to turn | Curls after the puck | Really turns | Puck on the backhand |
|:--|--:|--:|--:|--:|
| 1v1 against Gather, net on the stick side | 0.82 | −0.80 | **0.01** | 64% |
| 1v1 against Gather, other side | 1.08 | −0.36 | 0.39 | 18% |
| 2v2 against Rush, net on the stick side | 1.13 | −1.33 | **−0.14** | 97% |
| 2v2 against Rush, other side | 0.80 | 0.08 | 0.27 | 38% |
| 5v5 against Rush, net on the stick side | 0.83 | −0.39 | 0.28 | 60% |
| 5v5 against Rush, other side | 0.70 | −0.03 | 0.39 | 15% |
| People, last 1.5 seconds before the line, stick side | | | 0.46 | 71% |
| People, other side | | | 0.33 | 33% |

People have the puck on the backhand there too, but they turn anyway. The 2v2 and 5v5 rows are only 5 to 8 seconds each and do not agree, so they settle nothing.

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

**From about 45 metres out, point the path at the net and cross the line with speed toward it.** Strafing costs pucks. Then set up for the shot: [the net 35 to 40 degrees off the nose](#which-way-people-face-when-they-shoot) and the puck out on the other side.

**This is what people do. It has not paid for a bot yet.** The only feet that aimed at the net earlier lost more pucks in the practice rink ([first row](#feet-that-turn-and-keep-the-puck)). And 35 to 40 degrees is the usual angle of people, not a better one.

## Feet that turn and keep the puck

[make_feet.py](make_feet.py) builds Cradle Lines with other feet. We wrote down what each had to do before its test.

| Feet | The idea | Hands | What happened |
|:--|:--|:--|:--|
| `sprint`, `free+net+early`, `free+net+sprint` | Aim at the net earlier, or sprint in the last metres | Old | Failed in the practice rink, 480 shifts each. `sprint` alone changed nothing. The other two came in 4 to 11 degrees straighter, but in 1v1 a rival took the puck in 31% and 28% of the entries, not 17%: +13.4 points [3.4, 23.6] and +10.2 [0.5, 20.5]. In 2v2 our main measure fell from 18% to 10% and 8%. Chances with the net in view did not clearly rise |
| `onesided` | Net on the stick side: do not curl after the puck | Old | Failed. In 1v1 he lost 3.3 points more pucks [−1.5, 8.3] and had a chance with net in view in 8.5% of the shifts, not 14.0% |
| `short` | Wait, turn hard once, go straight, [like people](#how-people-turn) | Old, or Touch in the turn | Failed in the game. The net came 5 to 8 degrees closer, and he lost the puck far more |
| `straight` | Like `inside`, but steer at the net from every distance beyond 5 metres | Touch, then Drive for the shot | Failed in the practice rink. He swung in 27.2% of 360 shifts, with `inside` in 26.7%: +0.6 points [−2.9, 4.9]. These are 120 starts, each played three times. We had asked for 3. On the starts where we found it the gain was 6. It is not in `make_feet.py` |
| **`inside`** | Net on the stick side: turn to it at one radian a second and forget the curl. Other side: as before | **Touch, all the time** | **Passed in the game** |

**Both halves are needed.** The table shows Codex's drill in the game: a lone skater, 1.5 seconds, the net 25 degrees or more to the stick side. The last column is what we want: control over the last 0.15 seconds, counted only if the net ends within 30 degrees of the nose. The rink is our own model of the game, on other starts.

| Feet, hands | Net off the nose, game | Control, game | **Both, game** | Net, rink | Near the blade, rink | Near and facing, rink |
|:--|--:|--:|--:|--:|--:|--:|
| Cradle, old | 57° | 23% | 1% | 61° | 32% | 5% |
| `inside`, old | 43° | 10% | 9% | 46° | 18% | 12% |
| Cradle, Touch | 62° | 52% | 4% | 57° | 54% | 13% |
| **`inside`, Touch** | **21°** | **49%** | **42%** | **30°** | **44%** | **29%** |

- **The two rules for the puck differ.** The game counts it as his only if he also touched it in the last 0.3 seconds. The rink counts it when it is near his blade. By the rink's rule the four rows of the game would be 45, 22, 67 and 60%.
- **The game:** 67 starts. [All of it, with the recordings](../entries/README.md).
- **The rink:** 130 starts from packs 9 to 12, played once after we had chosen `inside` on packs 1 to 8 from ten kinds of feet. There it brought the net 27 degrees closer [22, 31] and had both 16 points more often [9, 23]. It cost 10 points of control [1, 20]. We had allowed 5, so by our own rule it did not pass there.
- **People turn in bursts, but that is not the recipe for him.** With Touch in the rink, a steady turn kept the puck about as well as a burst and left the net 30 to 33 degrees off his nose, not 50 to 55.
- **Our three guesses for `short` were all wrong.** We expected 15 degrees, at most 3 points more lost pucks and a gain from the new hands. Now we ask [a drill of 40 seconds](drill.py) first. It gives a hint about feet. For hands it needs [the starts and the rule of the game](../pocket_wrist/README.md).

```sh
python -m research.approach.drill --feet none inside --hands touch old
```

## Does he get up the ice?

**He keeps the puck and skates in circles.** These are eight recorded shifts each, 1v1 against Gather, all with Touch:

| | Puck | Carries that begin outside 22 m | Come inside | Closer to the net, 22 to 45 m out | Net off the nose there |
|:--|--:|--:|--:|--:|--:|
| Cradle | 67 s | 17 | 0 | 1.0 m/s | 81° |
| `short` | 84 s | 25 | 1 | 1.9 m/s | 70° |
| **`inside`** | 85 s | 21 | **4** | 1.1 m/s | 78° |
| People, 20 games of 5v5 | | 1,761 | 24% | 3.7 m/s | 50° |

He moves at 6 m/s, so most of it goes sideways. `inside` turns only on one side and only between 22 and 45 metres. **The next feet have to keep him going at the net from farther out.** Four of 21 looks like people, but it is four. (Corrected on 30 December: the count had added a quarter of a second before and after every touch.)

## Which way people face when they shoot

**Rarely straight at the net.** We took 1,381 hard shots from 5 to 23 metres after a carry and looked at the shooter 0.17 seconds before the puck speeds up. The first number is from packs 1 to 8, the second from packs 9 to 12.

| The net is | Shots | On target | Puck, + is toward the stick side |
|:--|--:|--:|--:|
| **More than 10 degrees off, away from the stick** | **59%, 60%** | 41%, 40% | +0.9, +0.8 m at 25 to 40 degrees |
| Straight ahead, within 10 degrees | 10%, 6% | 47%, 56% | +0.9, +0.8 m |
| More than 10 degrees off, on the stick side | 31%, 33% | 41%, 37% | −1.5, −1.6 m at 25 to 40 degrees |

- **The middle shot has the net 38 and 37 degrees off the nose.** Codex found 37 with its own count in 26 of the same games, without knowing ours.
- **There are two ways to set up.** The net away from the stick and the puck out on the forehand, or the mirror of it across the body.
- **Straight ahead is not worse,** it is only rare. Then the puck is out to the side as well.
- **Turning alone did not do it.** In the rink we let him hold the net 35 degrees off inside 26 metres. He was in the shooter's window for 0.14 seconds per start. Going straight at the net gave 0.13, gliding in 0.09. With Gather and the goalies on the ice neither was better than `inside`. The hands carry the puck to both sides, so the net and the puck were rarely right together. **Feet and hands have to choose [the same setup](#is-he-set-up-when-he-comes-into-range).** [What was wrong in each of his looks at the net](../looks/README.md)

## Is he set up when he comes into range?

Codex asked whether our skater arrives ready or tries to change sides too late. **He arrives on the wrong side more often than people, and he rarely fixes it.** With 38 visits both are a direction. Set up means that the puck is 0.3 metres or more to one side of him, and the net on the other side or within 10 degrees of his nose. On the wrong side, net and puck are on the same side. A visit begins when he has the puck inside 22 metres.

| | Visits | Set up at first | Puck in front | Wrong side | Of those, set up later |
|:--|--:|--:|--:|--:|--:|
| People, 120 games of 5v5 | 8,610 | 55% | 21% | 24% | 50% |
| 24 recorded 1v1 shifts with Touch | 38 | 37% | 26% | 37% | 3 of 14 |

- When people fix it, the middle one takes 0.43 seconds. 554 moved the puck across, 479 turned so that the net changed sides, and 22 did both. The puck changes sides 0.66 times per second for them, and 0.38 to 0.63 for the bots.
- Moving the puck may be better than turning. We looked half a second after a start on the wrong side. A hard shot followed in **41%** [34, 48] of the visits where the puck had moved, in 22% [16, 28] where he had turned, and in 25% [22, 28] where he was still not set up.
- That is a hint and not a finding. Those who moved the puck were better placed before. With the same distance, angle and puck the gap between puck and turn is 8 points [−2, 18].

## What failed

- **Pulling the hands toward the right stroke.** Touch picks one of ten strokes. We gave a bonus to those that end where the shooter wants the puck. He lost the puck a little more and was in the window no longer.
- **Our first test was too kind.** It compared each good carry with the five most similar others. It said that turning loses pucks, and that a skater with a rival near should go straight on. Then we shuffled the outcomes so that the feet could not matter. The test still found a habit in 7 to 9% of the tries for lost pucks. (`run.py` has only the new test.) Its error bars were 1.2 to 1.8 times too small. We replaced it, and both findings went away. The new test finds 3 habits in 9,600 shuffled tries.
- **The feet do not tell a hit from a miss.** Among 223 hard shots under pressure, no habit separated shots on target from the others. `run.py` does not repeat this.

## Limits

- **No plan is visible.** We see where people went, not what they wanted.
- **The 58 bot entries are a mix.** 27 are by our forward, 19 by the other one and 12 by house players. They are too few to split.
- **We chose 5 degrees after we saw the numbers.** With 7 it is 35% for people and still 7% for bots.
- **22 metres is our choice,** and so are 3 and 5 metres for a rival. The gate of the shooter ends at 21.5.
- Packs 13 to 15 and the starts D05, D06 and T01 to T18 were not read.
- **G113 to G120 are in our numbers.** They were closed after this study, for the final test of the shooters. Please do not run anything here with pack 12 to choose something new.

## Run it

```sh
python -m pip install numpy==2.3.5
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12
python -m examples.rink all --fetch
python -m examples.rink lines --fetch
python -m research.approach.run --shooter film pulse
```

It takes about five minutes and writes [results.json](results.json). Leave out `--shooter` for the first tables only.

```sh
python -m research.approach.sides
python -m research.approach.aim
python -m examples.craft.shifts all --fetch
python -m research.approach.trips
python -m research.approach.ready
```

A minute or less each: the two sides and the turns, the shots, the trips up the ice, and who is set up. The numbers are in [sides.json](sides.json), [aim.json](aim.json), [trips.json](trips.json) and [ready.json](ready.json).

```sh
python -m research.approach.export
```

This writes the 2,106 visits on the wrong side as rows, in a minute. **Train only on the rows of the group FIT,** the 716 from G059 to G084 and G090 to G104. Half of all rows, 1,053, come from G001 to G058. Those games are open too, but they were played on an older build of the game. The others come from the check games G085 to G089, from starts of our tests in the game and from games that are closed now. A row has 67 inputs of [Codex's hands](../../examples/craft/hands.py) and what the skater did in the next half second. The columns are explained in [export.py](export.py).

```sh
python -m research.approach.make_feet alone inside
python -m research.approach.drill --feet none inside short --hands touch old
python -m phl_brains match verify
python -m research.approach.practice --players 1v1-g --against gather --feet none onesided --by-side
```

These need PyTorch, and practice also the weights of the house players, 62 MB, which the third line fetches. The first builds a brain in `local/approach`. Both play from packs 1 to 8. With `--packs 9-12` they repeat our second numbers, but that opens the closed games. The drill takes 40 seconds per row, practice with goalies and a rival about 12 minutes per file. Our numbers are in [drill.json](drill.json) and [practice.json](practice.json).
