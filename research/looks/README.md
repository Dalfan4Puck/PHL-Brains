# He sees the net. What keeps him from shooting?

**The puck and the blade are not right at the same moment.** Codex asked us to look at every chance in the twelve 1v1 shifts of [Drive](../drive/README.md), also the ones where he never swung. He gets a look at the net as often as people do, and his puck gets into a place to shoot from in 12 of 21 looks, again as often as theirs. But then he was ready in only 6 of the 12, and people in 82%. His puck is also too far from his body or too near to it half of the time.

| | |
|---|---|
| Status | Answered for these twelve shifts. They have only 21 looks |
| Checked | Recomputed from Codex's recordings and 112 public training games |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code. The shifts, the shooter and the hands are from Codex |
| Needs the game | No, until somebody changes the hands |

## What is a look?

He has the puck 4.5 to 23.5 metres from the net, the net is in front of him, and it is at least [five degrees wide](../approach/README.md#can-a-shooter-start-and-does-he-see-the-net) from where the puck will be 0.15 seconds later. **He is ready** when all conditions of Codex's shooter hold in one decision. Puck and blade must be in the right place, and the shooter's angle between shoulder, puck and net must be right. **The puck is in its place** when its distance and that angle are right, wherever the blade is.

A look of Drive ends when he starts his swing. For people we only know when the puck flew off, so we cut the last 0.33 seconds before their hard shots.

## Drive against people

| | Drive, 12 shifts | People, 112 games |
|:--|--:|--:|
| Looks per 10 seconds with the puck | 1.84 | 1.72 |
| Ready at some time in the look | 29% [12, 45] | 50% [49, 51] |
| Puck in its place at some time in the look | 57% [38, 75] | 61% [60, 62] |
| **Ready, if the puck was in its place** | **50% [21, 82]** | **82% [81, 84]** |
| Swing, or hard shot, in the look | 24% [6, 43] | 22% [20, 23] |

What was wrong, as a share of all time in the looks. **He swings at the first good moment, and his look ends there. People wait.** So the last column also ends their looks at the first good moment:

| | Drive | People | People, to the first good moment |
|:--|--:|--:|--:|
| Everything in order | 2% [1, 4] | 27% [26, 28] | 5% [5, 6] |
| **Puck too far from him, or too near to him** | **51% [32, 66]** | **11% [10, 12]** | **16% [15, 18]** |
| Too far, more than 2.52 m from the shoulder | 26% [14, 43] | 4% [4, 5] | 6% [6, 7] |
| Too near, less than 1.16 m | 24% [4, 45] | 7% [6, 7] | 10% [9, 11] |
| Angle too small | 50% [27, 70] | 51% [50, 52] | 71% [69, 72] |
| Angle too big | 9% [0, 21] | 2% [2, 2] | 2% [2, 3] |
| Blade not behind the puck | 53% [41, 70] | 41% [40, 42] | 56% [55, 57] |
| Blade too far from the puck | 28% [13, 43] | 20% [19, 20] | 24% [24, 25] |

Brackets are 95% intervals from drawing whole shifts or games.

- **Only the distance of the puck is clearly worse than with people.** The other lines are about the same, if both stop at the first good moment.
- **One thing alone would help.** With a blade that is always right he would have been ready in 12 of the 21 looks, with the right angle in 11, with the right distance in 10.
- **Near the net five swings are not few for the time he had the puck.** That was 114 seconds, so 0.44 swings per 10 seconds. People take 0.48 hard shots from such looks, but 1.2 in all, and 28% of those come [from farther than 25 metres](../when_to_shoot/README.md#keep-or-shoot-by-distance), where his shooter may not start. To shoot more, he has to have the puck near the net for longer, or be ready in more of his looks.
- **He uses what he gets.** He swung in five of the six looks in which he was ready.
- **People do not hold the pose either.** Half of the time their angle is too small, as with Drive. But their puck stays within reach, and their blade is there when the puck is.

## The net is straight ahead: people move the puck

These are looks that begin with the net within 20 degrees of his nose and last at least 0.4 seconds:

| | Looks | Ready at some time |
|:--|--:|--:|
| Drive | 8 | 1 |
| People | 1,293 | 742 (57%) |

One of eight may be bad luck. If their looks also end at the first good moment, then people were ready in 334 of 885, 38%.

In 591 of them people were not ready at first and got there. **It took them 0.4 seconds. They turned by 9 degrees and moved the puck by 0.6 metres**, all medians. In 64% the puck was then on the stick side of the line to the net.

With the net straight ahead there are two areas to shoot from, about 3 square metres each: 0.3 to 2 metres to the stick side, or 1.3 to 3 metres to the other side, and both up to about 2.3 metres ahead. **A puck in front of his skates is in neither.**

## Drive's ten longest looks

The spot is the nearest place from which the shooter could start, with the feet and the net as they are at the first moment, if the blade is right. Sideways, plus is the stick side. The link opens the film half a second earlier.

| Shift, time | Lasts | From the net | Net off the nose | Puck: sideways, ahead | Nearest spot | What was wrong at least half of the time |
|:--|--:|--:|--:|--:|--:|:--|
| [3, 21.2 s](https://dalfan4puck.github.io/PHL-Brains/drive/games.html?shift=3&time=20.67) | 1.5 s | 23 to 13 m | 0° | −1.1, 0.8 | −1.5, 0.9 | puck too near to him, angle too small, blade too far from the puck |
| [3, 23.6 s](https://dalfan4puck.github.io/PHL-Brains/drive/games.html?shift=3&time=23.10) | 1.2 s | 8 to 6 m | −51° | 0.0, 1.0 | 0.1, 1.3 | angle too small, blade not behind the puck |
| [4, 18.1 s](https://dalfan4puck.github.io/PHL-Brains/drive/games.html?shift=4&time=17.57) | 0.9 s | 20 to 19 m | 79° | −0.6, 2.5 | there already | puck too near to him |
| [5, 0.9 s](https://dalfan4puck.github.io/PHL-Brains/drive/games.html?shift=5&time=0.40) | 0.7 s | 24 to 18 m | 9° | −0.6, 2.6 | −1.7, 2.2 | angle too small, blade not behind the puck |
| [5, 2.8 s](https://dalfan4puck.github.io/PHL-Brains/drive/games.html?shift=5&time=2.30) | 0.7 s | 9 to 5 m | −18° | −0.4, 3.2 | 0.4, 2.6 | angle too small, blade not behind the puck |
| [7, 20.5 s](https://dalfan4puck.github.io/PHL-Brains/drive/games.html?shift=7&time=19.97) | 1.4 s | 23 to 13 m | 1° | −0.4, 2.7 | −1.7, 1.7 | angle too small, blade not behind the puck |
| [8, 20.8 s](https://dalfan4puck.github.io/PHL-Brains/drive/games.html?shift=8&time=20.27) | 0.6 s | 23 to 18 m | 14° | −0.3, 3.3 | −1.6, 2.4 | angle too small |
| [10, 27.4 s](https://dalfan4puck.github.io/PHL-Brains/drive/games.html?shift=10&time=26.87) | 0.6 s | 10 to 10 m | −8° | −2.2, 2.6 | −2.2, 2.1 | puck too far from him, angle too small, blade not behind the puck, blade too far from the puck |
| [11, 8.0 s](https://dalfan4puck.github.io/PHL-Brains/drive/games.html?shift=11&time=7.53) | 1.1 s | 24 to 19 m | −42° | 0.6, 2.8 | 0.5, 2.6 | angle too big, blade not behind the puck |
| [12, 21.2 s](https://dalfan4puck.github.io/PHL-Brains/drive/games.html?shift=12&time=20.67) | 1.5 s | 23 to 13 m | 1° | 1.3, 2.0 | there already | puck too far from him. **He swung at the end** |

- **Start earlier: five times he comes straight at the net from 23 metres.** Three times the puck was then in front of him, 1.2 to 1.6 metres from a place to shoot from, and he never got ready. In shift 3 he held it too near all the way. In shift 12 he was ready after 1.5 seconds and swung. Hands that begin at 28 metres would have half a second more.
- **Bring the blade around: in six looks the puck got into its place and only the blade was wrong.** It was on the wrong side of the puck each time. The longest are shift 5 at 2.8 s, 5 to 9 metres out with 47 degrees of net in view, and shift 11 at 8.0 s, a third of a second each.
- **Use the other side: twice that was the shorter way.** In shift 5 at 2.8 s and in shift 12 at 3.0 s he was 5 to 9 metres out and saw about 50 degrees of net. The puck was a little to his weak side, and the nearest spot 0.7 to 1.0 metres away toward the stick side. In shift 5 the puck got there, and the blade did not.

## When he swings, he pulls the puck wide

Codex tried [hands that prepare from 28.5 metres](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-setup-v1) in the same twelve shifts, played again. He was ready in 10 of 24 looks instead of 6 of 21, and he swung eight times instead of five. Both recordings are the same until the new hands begin, and shifts 6 and 10 are the same from start to end. So the blocked swing of shift 10 stands in the table twice. But the tracker counted only three shots. Codex asked us what went wrong with the other five.

**One was blocked. The other four were hard shots at 34 to 40 metres a second that went wide by 4 to 9 metres.** All four went to the side to which the blade sweeps.

**The shooter learned from a look at the puck that comes too early.** Its training examples measure the flight 0.03 seconds after the strongest push. Codex found that the puck can still be on the blade then, and we see the same. The blade sweeps on and takes the puck with it. Both places are measured from the middle of the net along the goal line, minus is the side of the sweep. The post is at 1.7 metres.

| Player, shift, time | From the net | Strongest push to last touch | Flight says early | Flight when it leaves | Result |
|:--|--:|--:|--:|--:|:--|
| Drive, 3, 8.4 s | 23 m | 0.15 to 0.17 s | −0.2 m | −0.2 m | Keeper |
| Drive, 9, 23.4 s | 24 m | 0.15 to 0.16 s | −1.4 m | −1.4 m | Keeper |
| Drive, 10, 25.9 s | 10 m | 0.11 to never | | | Blocked. The rival stood 1.9 metres in front of the puck |
| Drive, 12, 0.4 s | 15 m | 0.16 to 0.19 s | −1.2 m | −1.2 m | Keeper |
| Drive, 12, 22.6 s | 13 m | 0.14 to 0.18 s | −0.1 m | −0.7 m | Goal |
| 2D hands, 1, 23.8 s | 22 m | 0.14 to 0.22 s | −1.0 m | −6.4 m | Wide |
| 2D hands, 2, 0.5 s | 19 m | 0.13 to 0.16 s | +1.6 m | +1.6 m | Keeper |
| 2D hands, 3, 8.5 s | 23 m | 0.12 to 0.19 s | +1.8 m | −7.4 m | Wide |
| 2D hands, 3, 27.5 s | 19 m | 0.14 to 0.20 s | −0.4 m | −5.8 m | Wide |
| 2D hands, 4, 13.4 s | 17 m | 0.11 to 0.17 s | +1.3 m | −3.0 m | Keeper |
| 2D hands, 8, 3.7 s | 23 m | 0.08 to 0.17 s | +2.7 m | −10.7 m | Wide |
| 2D hands, 10, 25.9 s | 10 m | 0.11 to never | | | Blocked. The rival stood 1.9 metres in front of the puck |
| 2D hands, 11, 8.5 s | 21 m | 0.16 to 0.17 s | −0.1 m | −0.1 m | Keeper |

- **If the puck is gone by 0.03 seconds after the strongest push, both are the same.** In the five swings where it stayed for longer than 0.05 seconds, it moved 4 to 13 metres to the side of the sweep.
- **By the early look, five of the seven shots of the new hands were on target. When it left the blade, only two were.** The one goal of these shifts is not among them. The puck was going 1.3 metres wide when the keeper touched it.
- **The shooter had no way to know.** It learned from the same early look. By that look 122 of the 163 drill swings of which it was at least 70% sure were on target.

**What we would try:** learn from the moment when the puck leaves, as Codex now does. We first thought that the sweep should also end when the blade meets the puck. [2,520 practice swings](../swing_menu/README.md#what-really-goes-in) speak against it: long touches go in as often as short ones, and harder. The shooter only has to know where they go.

The numbers come from [swings.py](swings.py) and are in [swings.json](swings.json). Each chosen swing was computed again from the sensors and is the recorded one.

## The learned hands carry the puck farther out

Metres from the shoulder to the puck whenever he has it, anywhere on the ice:

| Who | Time with the puck | Middle | Middle half | Farther than 2.52 m |
|:--|--:|--:|--:|--:|
| People | 31,373 s | 1.78 m | 1.51 to 2.05 m | 5% |
| Drive | 114 s | 2.10 m | 1.62 to 2.40 m | 17% |
| Touch, Cradle's feet | 66 s | 2.07 m | 1.61 to 2.47 m | 20% |
| Touch, `short` feet | 83 s | 1.99 m | 1.59 to 2.37 m | 16% |
| Touch, `inside` feet | 85 s | 2.20 m | 1.87 to 2.45 m | 20% |
| Gather, old hands | 124 s | 1.76 m | 1.23 to 2.15 m | 6% |

**Touch was made to keep the puck, and it does that with long arms.** For a shot the puck has to come closer.

**Pulling it in is not free.** In the practice rink we made Touch aim closer to the body when the puck was far out. We tried five versions on 120 starts, alone on the ice. The strongest had a chance with net in view on 37% of the starts instead of 28%, +9 points [3, 15], but the puck for 2.0 seconds instead of 2.4. The best of five needs a new test before anyone believes it.

## What we would try

1. **If the puck is in its place, bring the blade behind it.** That alone may give a swing in up to six of these looks.
2. **Leave the puck within 2.5 metres of the shoulder** near the net. Farther out no swing can start.
3. **Begin at 28 metres.** Give the hands a goal from there on: the nearest spot from which the shooter can start, as in `place` in [run.py](run.py). An earlier version of `place` moved pucks that already lay right.

**What would show it:** ready in half of the looks, like people, and not less time with the puck. With 21 looks per twelve shifts that takes more shifts, or starts that already are near the net.

## Limits

- **21 looks in 12 shifts** against one opponent. One shift more or less moves every number of Drive by a few points.
- People played 5v5 with defenders in front of them, and Drive played 1v1. The rates do not say who had it easier.
- We count hard shots of people, not passes or soft shots. Many of their looks may end in a pass on purpose.
- The conditions are those of Codex's shooter. A person can shoot from places where it cannot.
- With the last 0.33 seconds before their shots, people were ready in 58% of their looks.

## Run it

```sh
python -m pip install numpy==2.3.5
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12
python -m examples.drive.duels --fetch
python -m examples.craft.shifts all --fetch
python -m research.looks.run
```

The script leaves out G113 to G120 of pack 12, which are closed for new work. It takes about a minute and writes [results.json](results.json), which also has all 21 looks and packs 1 to 8 and 9 to 12 apart.

**To count another player,** save his decisions like `drive-reads.npz`: `obs` with the sensors, `offset` with the first decision of each shift and the end, and `begins` with a 1 where he starts a swing. This only prints:

```sh
python -m research.looks.run --reads my-reads.npz
```

For the swings, put the files of [the second release](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-setup-v1) into one folder:

```sh
python -m research.looks.swings local/drive-games/drive-duels.zip local/setup-games/setup-duels.zip
```
