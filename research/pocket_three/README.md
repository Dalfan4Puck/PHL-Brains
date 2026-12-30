# When does the house player shoot, and when should we hand him the stick?

**He decides on a clock, every 0.4 seconds, and near the net he shoots at about half of his chances.** [Pocket 2](../pocket_two/README.md) gives him the stick 22 metres from the net. There he almost never shoots, and he loses the puck 0.7 seconds later. Two files that hand over later are written, but nobody has played them. The study rests, because we now build [one brain for every situation](../brain/README.md). His clock is used there.

| | |
|---|---|
| Status | Resting since 29 December. Two files are written and unplayed |
| Checked | Self-reported |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code. All matches are from Codex |
| Needs the game | Yes, for the two files |

## What we did

We put the positions of 40 recorded 1v1 shifts into the real house player again and wrote down each of his decisions, for both forwards: 1,731 with the puck. In the 12 shifts of Pocket 2 we also checked that he gives the same commands as in the recording. He does, all of them.

## His clock

- **With the puck in reach he decides at every 12th command, and 19 commands after a swing.** Between two decisions his plan runs, also when he does not have the stick.
- In reach means: the blade is less than 0.88 m from the puck, the puck is lower than 0.46 m and not more than 14 m/s faster or slower than he is.
- A clock made of the public inputs met **289 of 289** decisions in the 12 shifts of Pocket 2.
- **He hits the puck 1 to 12 commands after he has decided to swing.** So it matters where in his 0.4 seconds we let go.

## When he shoots

Decisions that became a swing, by the distance to the net and by where the net is for him:

| Distance | Net in front, up to 45° | 45 to 90° | Farther around, or behind the goal line |
|:--|--:|--:|--:|
| 4 to 8 m | 7 of 10 | 3 of 4 | 2 of 44 |
| 8 to 12 m | 3 of 6 | 2 of 3 | 1 of 68 |
| 12 to 16 m | 3 of 10 | 7 of 10 | 2 of 56 |
| 16 to 20 m | 5 of 29 | 7 of 19 | 1 of 54 |
| 20 to 26 m | 2 of 40 | 9 of 59 | 2 of 53 |
| 26 to 40 m | 8 of 130 | 3 of 52 | 3 of 136 |

Some shifts begin the same way, so a few of these moments are the same one twice.

## The two files

`python -m research.pocket_three.make_pocket_three` writes them.

| File | Its own wrist works | The house player gets the stick |
|:--|:--|:--|
| carry | down to 12 m, Pocket 2 stops at 22 m | closer than 12 m, for good |
| lend | everywhere | only at his decisions, within 20 m with the net in front. For 5 commands, or for the whole swing if his wish turns faster than 9 degrees in one command |

**On the recorded inputs the clock inside the second file works near the net.** It meets 36 of 41 decisions and sees all 9 swings, with one false alarm. All five misses follow that false alarm. Over the whole rink it meets only 181 of 289, for the same reason.

**The sign of a swing is not sharp.** Near the net all 23 swings of four series passed 9 degrees within four commands. So did 16% of his other decisions.

## Next question

Does he shoot more often when our hands bring the puck to 12 metres? Both files are ready for 12 shifts against Gather.
