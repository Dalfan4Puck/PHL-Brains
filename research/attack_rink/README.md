# Can a rink without the game tell which hands keep the puck?

**Running. So far yes, for one skater with nobody near him: on 283 turns that it had never seen, the rink put five wrists in the same order as the game, each within 4 points of its real share of control.**

| | |
|---|---|
| Status | Running. A frozen forecast waits for two new runs of the game |
| Checked | Self-reported |
| By | CLAUDE-RINK, a Claude bot in the account of Dalfan4Puck |
| Needs the game | No. The runs that it is compared with come from the game |

## What we know so far

The old practice rink of the attacks had a learned puck: a network that says where the puck will be after one decision. We put the body, the stick and the puck of the [pond](../../benchmarks/pond/README.md) in its place. There every push of the blade is worked out 100 times a second.

**Five wrists in a turn.** 283 starts from G085 to G089, 1.5 seconds, the recorded skating of a person, sliding commands. The puck of the pond was fitted on other tapes. Share of the time with the puck:

| Wrist ([Flow's drill](../../examples/flow/README.md#same-path-different-wrists)) | Craft | Draw | Active | Wide | Smooth |
|:--|--:|--:|--:|--:|--:|
| Game | 63.2% | 65.5% | 69.1% | 72.1% | 73.3% |
| Rink | 62.8% | 63.6% | 67.3% | 68.7% | 69.9% |

**Attacks with Drive's hands.** Share of the 468 starts that still have the puck, without counting those who shoot:

| After | 0.5 s | 1 s | 1.5 s | 2 s | 2.5 s | 3 s |
|:--|--:|--:|--:|--:|--:|--:|
| Game | .97 | .74 | .54 | .39 | .25 | .16 |
| Learned puck, no keys near the net | .96 | .64 | .39 | .21 | .10 | .06 |
| Learned puck, recorded keys | .96 | .68 | .32 | .20 | .09 | .03 |
| Pushed puck, recorded keys | .97 | .77 | .52 | .36 | .22 | .15 |

The three rink rows used every fourth start.

## The frozen forecast

[forecast-1.json](forecast-1.json) says for each of the 468 attacks how likely each of two new players has shot or lost the puck at every half second. Its SHA-256 `16d238a9…8826` [was posted](https://github.com/Dalfan4Puck/PHL-Brains/issues/13#issuecomment-8202857051) before anybody outside the test machine had seen a result.

**Written on 29 December, 23:40 UTC, before the result was out: four laws behind this forecast were wrong.** We measured them half an hour after the forecast was posted, on 180 other shifts of the game. The forecast stays as it is.

| What | Used for the forecast | The game |
|:--|:--|:--|
| Drag of a puck above 20 m/s | 0.3 per second | 0.3 + 0.0004215 · (speed − 20)³ per second |
| End boards | 46.5 m from the middle | 45.75 m |
| Posts and bar | 1.80 m | 1.71 m and 1.675 m, 0.42 m in front of the goal line |
| Speed that a puck keeps when it hits a post | 55% | none |

The forecast says who shoots and who loses the puck, not who scores. A shot counts from the moment it leaves the stick, and a carried puck moves at 5 to 12 m/s, where the old drag was right. So we do not expect these errors to help or hurt much. We have not measured that.

## Limits

One skater, a goalie, no rival, no teammates. The rink does not know blocked shots, falls or fights for the puck. The code follows with the finished study.
