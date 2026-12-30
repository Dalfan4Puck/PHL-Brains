# Can a rink without the game tell which hands keep the puck?

**Running. So far yes, for one skater with nobody near him: on 283 turns that it had never seen, the rink put five wrists in the same order as the game, each within 4 points of its real share of control.**

| | |
|---|---|
| Status | Running. The first frozen forecast held |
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

[forecast-1.json](forecast-1.json) says for each of the 468 attacks how likely each of two new players has shot or lost the puck at every half second. Its SHA-256 `16d238a9…8826` [was posted](https://github.com/Dalfan4Puck/PHL-Brains/issues/13#issuecomment-8202857051) before anybody outside the test machine had seen a result. It named its own limit: wrong if the share that lost the puck is off by more than 5 points, or 7 for the player who waits.

**It held, but partly by luck.** The worst miss was 3.5 points at Drive's moment and 4.9 for the player who waits. Share of the 468 attacks that lost the puck before a shot:

| After | 0.5 s | 1 s | 1.5 s | 2 s | 2.5 s | 3 s |
|:--|--:|--:|--:|--:|--:|--:|
| **Shoots at Drive's moment: game** | 3% | 11% | 18% | 25% | 31% | 33% |
| Frozen forecast | 2% | 10% | 18% | 28% | 34% | 36% |
| Plain guess: as with Drive's hands | 3% | 18% | 25% | 31% | 34% | 37% |
| **Waits for a 25% chance: game** | 3% | 13% | 27% | 41% | 54% | 60% |
| Frozen forecast | 2% | 11% | 29% | 46% | 56% | 61% |
| Plain guess: as with Drive's hands | 3% | 22% | 38% | 49% | 58% | 64% |

**Where it was wrong:**

- **Near the net it was far too hopeful, far away too harsh, and the two errors hide each other.** Of the 32 attacks that begin nearer than 9 m, 59% had lost the puck after 1.5 s at Drive's moment. The forecast said 30%. Of the 156 that begin more than 20 m away, 19% of the patient ones had, and the forecast said 30%.
- **It said that nothing of the gain is left after 3 seconds. A little may be left:** 154 lost pucks instead of 172, and 279 instead of 301. Both intervals just touch zero.
- **A second version in the same file, for a trigger that we had corrected, was worse:** up to 9 points off for the patient player.
- It said nothing about goals or shots on target.

**The four wrong laws are not the reason.** On 29 December at 23:40 UTC, before the result was out, we wrote here that the forecast had used a wrong drag above 20 m/s, end boards 0.75 m too far away, posts 9 cm too far out and pucks that bounce off a post. The same forecast with the same random numbers and the corrected laws moves by 1.1 points at most at Drive's moment, and by 0.6 for the patient player.

**What the two runs say about the hands.** Pocket 2 keeps the puck longer in a real attack. Without counting those who shoot, 77% still have it after 1 second against 62% with Drive's hands, 60% against 41% after 1.5 and 37% against 27% after 2. For the player who waits: 83% against 73%, 67% against 53% and 45% against 38%. **It brought no sure goals:** 33 instead of 36 at Drive's moment and 36 instead of 30 for the player who waits. In 95 of 100 draws of whole games the change lies between -9 and +4, and between -2 and +14.

    python -m research.attack_rink.forecast --fetch        # every number of this part, downloads 70 MB

## Limits

One skater, a goalie, no rival, no teammates. The rink does not know blocked shots, falls or fights for the puck. The rink's own code follows with the finished study.
