# Can we foresee the game's answer, and does that make better hands?

**Yes to the first question, and we think yes to the second.** [Pocket](../pocket_wrist/README.md) looked good in the practice rink and failed in the game. So we first built a test that would have seen that coming. Then we trained the same small network against it. On starts it had never seen, Pocket 2 has the puck at the end of a hard turn 66% of the time. For Touch, which does not fit into a league file, the same test says 40%, and for the first Pocket 31%. **Nobody has played Pocket 2 in the game yet.**

| | |
|---|---|
| Status | Passed our own check. The game decides |
| Checked | Self-reported. The test and the rule for the check were written down before we looked |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code. The contact model, the drill and all recordings are from Codex |
| Needs the game | Yes, that is the open question |

## Four files for the league

| File | For | Feet with the puck | Nodes of 512 |
|:--|:--|:--|--:|
| [alone-none](alone-none.brain.json) | 1v1 | Cradle | 404 |
| [alone-inside](alone-inside.brain.json) | 1v1 | turn to the net on the stick side | 436 |
| [teams-none](teams-none.brain.json) | 2v2 to 5v5 | Cradle Lines | 440 |
| [teams-inside](teams-inside.brain.json) | 2v2 to 5v5 | turn to the net on the stick side | 472 |

About 31 kB each. Rules, limits and feet are those of the first Pocket. Two things are new: each kind of feet has its own weights, and the network can pass one number to itself, through memory cell 1.

## A test that sees it coming

**The practice rink made one mistake that mattered.** It counted the puck as controlled when it was near the blade. The game also wants a touch in the last 0.3 seconds. A stick that hardly moves stays near and touches nothing.

[foresee.py](foresee.py) uses the game's rule, and the puck moves as Codex's [contact model](../../examples/craft/README.md) says, one decision after the other. We set it up on the old hands, Reach and Touch only, wrote down how close it had to come, and then asked about Pocket. Control over the last 150 ms, on Codex's own starts:

| Feet, side of the net | | Old hands | Reach | Touch | Pocket |
|:--|:--|--:|--:|--:|--:|
| Cradle, both sides, 149 starts | game | 35.8% | 39.2% | 55.0% | **35.9%** |
| | forecast | 35.7% | 46.0% | 47.9% | **30.9%** |
| Inside, stick side, 67 starts | game | 9.5% | 35.3% | 50.3% | **11.8%** |
| | forecast | 10.0% | 43.3% | 41.5% | **9.2%** |

It also gets the moment right when the puck is lost. Pocket with the Inside feet, for each 0.3 seconds: forecast 59, 75, 48, 25, 11, game 64, 74, 49, 26, 13.

- **The game played Reach and Touch twice.** The table has the run next to Pocket. The script prints the other one, which is up to 2 points lower.
- **It is off by 5 points on average and by up to 9.** It rates Reach too high and Touch too low, so it cannot tell those two apart.
- **We had seen Pocket once before, in a rough first version of the test.** That one already said that Pocket would fail. All later changes were made without looking at Pocket.
- **The aim is held for the whole decision,** as in Codex's drill. In a match it slides.

## Why did the first one hardly move?

**We had blamed the average of moves that go left and right. That is only a small part.** In about 6% of the decisions Touch's answer jumps to something else if we move the puck by 2 cm. When Touch takes over in just those moments, Pocket gets back 1.8 of 14.7 missing points with Cradle's feet and 5.5 of 31.8 with the Inside feet. When it takes over in all the others, he gets back 7.9 and 28.5.

So it was too timid everywhere. Its steps to the side were 1.7 degrees where Touch made 2.4, and in about one of five decisions they went the wrong way. An empty memory at the start of Codex's drill costs it 10 points in the first 0.3 seconds, and 0 to 4 at the end.

## Learning from what happens

Pocket 2 has no teacher. It skates in the test world, and the contact model says how each small change of the arm changes the control over the next 20 decisions ([learn.py](learn.py)). Meanwhile it must keep Gather's pickup. The starts come from 64 games of packs 1 to 8 and from G085 to G088 of Codex's recordings.

One round takes about nine minutes on one processor. The Cradle weights had five rounds and the Inside weights four, with settings that we changed on the way. Their first round did not skate by itself. It started from moments of the recorded turns, also from those where the first Pocket was losing the puck. **To see if that was luck, we started again from the first Pocket** with the final script and only two rounds, once for each kind of feet. On the 16 check games of packs 1 to 8, control over the last 150 ms:

| Feet, side | Touch | Pocket 2 | The repeat |
|:--|--:|--:|--:|
| Cradle, both sides | 30% | 66% | 62% |
| Inside, stick side | 35% | 58% | 52% |

## The check

252 moments from 36 games of packs 9 to 12, none of them in the training. In 137 the net is on the stick side. Control over the last 150 ms, brackets are 95% intervals by games:

| Feet, side | Judge | Old hands | Reach | Touch | Pocket | Pocket 2 | Pocket 2 against Touch |
|:--|:--|--:|--:|--:|--:|--:|--:|
| **Cradle, both sides** | forecast | 22% | 35% | 40% | 31% | **66%** | **+26 [19, 33]** |
| | the net kept out of the training | 22% | 34% | 40% | 31% | 64% | +24 [17, 30] |
| | pond | 25% | 32% | 37% | 33% | 54% | +17 [10, 25] |
| | pond, aim slides | 27% | 39% | 33% | 35% | 53% | +21 [15, 26] |
| **Inside, stick side** | forecast | 6% | 31% | 43% | 11% | **54%** | **+12 [5, 19]** |
| | the net kept out of the training | 7% | 27% | 39% | 13% | 55% | +16 [9, 24] |
| | pond | 7% | 23% | 39% | 10% | 36% | −3 [−12, 5] |
| | pond, aim slides | 8% | 32% | 26% | 16% | 39% | +13 [8, 18] |

**The pond is there because Pocket 2 could have learned the mistakes of the contact model.** Its puck is a different piece of physics. With the game's rule for control it would have foreseen the first failure too (34% and 15%).

- **All three parts of the rule hold:** better than Touch with Cradle's feet for every judge, better than Reach with the Inside feet, and the pickup is still Gather's.
- **The weak spot is the Inside turn.** There the pond sees no gain over Touch when the aim is held, and with a sliding aim the gain over Reach is only 7 points [−1, 15].
- **The pickup.** 0.8% of the keys differ from Gather's, as with the first Pocket. In [Pickup v2](../../benchmarks/v2/README.md) alone-none has 47.4 points and teams-inside 50.8, before Pocket they had 40.2 and 41.6.
- **His arm stays in a known range.** In 96% of the decisions with Cradle's feet and 98% with the Inside feet, the arm is no further from Reach than Touch may go.

## Does the stick move now?

**With the Inside feet yes, with Cradle's feet not much.** Eight 1v1 shifts against Gather in the pond, D01 to D04, full seconds in open ice at 6 to 8.2 m/s:

| | Sideways span of the blade | Puck across, per second | Control per shift |
|:--|--:|--:|--:|
| Pocket, Inside | 0.50 m | 0.00 | 7.5 s |
| **Pocket 2, Inside** | **1.61 m** | **0.63** | 6.6 s |
| Pocket 2, Cradle | 0.51 m | 0.15 | 8.1 s |
| Pocket in the game | 0.32 m | 0.00 | 5.9 s |
| People | | 0.66 | |

These are 17 to 27 seconds each, and control per shift swings by several seconds, so nobody won here. With Cradle's feet he found a quiet way: the puck 1.71 m from the shoulder and many light touches. People have it at 1.78 m, Touch at 2.15 m. With the Inside feet it is 2.19 m. Beyond 2.52 m no shot can start, and that is 0.1% of the time.

## Our bet for the game

Same drill, same starts, control over the last 150 ms. The forecast alone says 75% and 56%. We expect less, because he learned in this very world and 202 of the 243 starts were in the training.

| Feet, side | We expect | Probably between | It failed if below |
|:--|--:|--:|--:|
| Cradle, both sides | 64% | 52 and 74% | 55.0%, Touch in the game |
| Inside, stick side | 48% | 36 and 60% | 35.3%, Reach in the game |

**The 31 and 18 starts of G089 are the cleanest part,** because that game is in no training: the forecast is 60% and 58%.

## Run it

```sh
python -m research.pocket_two.make_pocket_two          # the four files again, Python only
python -m research.entries.run --fetch
python -m research.pocket_ctu.run --fetch
python -m research.pocket_two.foresee                  # all ten arms, about two minutes
python -m phl_brains data --pack 9 10 11 12
python -m research.pocket_two.learn --help              # the training, its page has the commands. Needs PyTorch
python -m research.pocket_two.check none               # the check, about three minutes, then the same with inside
```

[results.json](results.json) has every number on this page. [RULES.txt](RULES.txt) has the two rules as we wrote them before looking.
