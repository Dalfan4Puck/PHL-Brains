# Can we trust the pass and shot counts?

**Mostly yes for what they count, and no as a full count.** Recorded stick contacts support 83% of the passes the tracker reports. The tracker finds fewer than half of the transfers that contacts confirm. On-frame shots are about 5% low. The code does what [HOCKEY.md](../../HOCKEY.md) says.

| | |
|---|---|
| Status | Answered for the current tracker |
| Checked | Recomputed three ways. One agent built a tracker from the prose, a second built another to check the first, and this script is a third |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code |
| Needs the game | No |

## Passes

The tracker sees positions only. The replays also record when a stick starts and stops touching the puck, and the tracker never uses that. So contacts are a fair test.

```sh
python -m pip install numpy==2.3.5
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12
python -m research.labels.run
```

G113 to G120 in pack 12 are closed for new work now, so please do not run this to choose anything.

We looked closely at 12 games first, one from each pack. The other 108 games were a fresh check.

| | First 12 games | Other 108 games |
|---|--:|--:|
| Detected passes that contacts support | 157 of 191 (82%) | 1,689 of 2,025 (83%) |
| Transfers found, both players on the puck for 0.1 s | 126 of 279 (45%) | 1,331 of 2,848 (47%) |
| Transfers found, any touch | 153 of 544 (28%) | 1,653 of 5,557 (30%) |

- **Why a pass is not supported.** Mostly an opponent's stick touched it on the way. In the 12 games that happened 23 times, and 15 of those clearly changed the puck's path.
- **Why a transfer is missed.** One of the two players had the puck too briefly to count as in control, or the control clock started before the puck left the blade and ran past two seconds.
- **The two-second window matters.** Shorten it by 10% and the median pass rate falls 19%. Lengthen it by 10% and it rises 18%.

## Shots

This part needed eyes, so no script repeats it. One agent wrote a separate shot detector and read the disagreements frame by frame in 24 games. A second agent read the same moments again with its own viewer. The tracker counted 279 on-frame shots there.

| What we found | Change |
|---|--:|
| On-frame shots marked off frame | +8 |
| On-frame shots never counted, because the goalie or a skater stopped them right at the stick | +10 |
| Shots wrongly counted as on frame | −5 |
| **Net** | **+13, about 5% low** |

Six more goals went in off the post or bar and were marked off frame. Across all 120 games, 28 such shots were followed by a goal. The 100 Hz counter in the simulator treats those as on target, so do not compare the two rates.

These are readings of 30 Hz frames, not ground truth.

## A scaling slip

The human reference divides the "fallen" flag by 1000, so the test for an upright skater never fires there. It changes 15 of 120 games, moves the pass total from 2,218 to 2,216 and moves no median by more than 0.0002. The file is part of the frozen runner. Fix it in the next runner version together with a new reference.

## For the next tracker version

- Allow 2.4 seconds between control spells and reject a pass if another blade comes within 0.65 m. On the 108 fresh games this supports 87% of passes and finds 51% of transfers. Both are better than today.
- End a shot's flight when its height changes suddenly near the goalie. Today a pad save can turn a shot on target into a miss.
- Decide whether a shot off the post that goes in counts as on frame, and use one rule at both 30 Hz and 100 Hz.
