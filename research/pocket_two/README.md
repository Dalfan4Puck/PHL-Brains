# Can we foresee the game's answer, and does that make better hands?

**Yes to both, with one doubt.** [Pocket](../pocket_wrist/README.md) looked good in the practice rink and failed in the game. So we first built a test that would have seen that coming, and then trained the same small network against it. We bet that Pocket 2 would have the puck at the end of 64% and 48% of the hard turns. **[In the game](../pocket_ctu/README.md#pocket-2) it was 66% and 63%.** Touch, which does not fit into a league file, had 52% and 47% in the same run. The doubt: most of these starts come from games that Pocket 2 had learned from. On the one game that was new to it, it was about level with the big hands.

| | |
|---|---|
| Status | Answered by the game for turns. He keeps the puck, but he has no shot of his own |
| Checked | The game's numbers are recounted from [Codex's recordings](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-pocket-v1). Our own check before the game is self-reported |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code. The contact model, the drill, the game runs and all recordings are from Codex |
| Needs the game | No, only for new runs |

## What the game said

**Turns.** Control over the last 150 ms of a hard turn, in Codex's drill. We posted the bet before the run. The forecast alone had said 75% and 56%. We expected less, because he learned in that very world.

| Feet, side of the net | We expected | Probably between | It failed if below | The game | Touch, same run |
|:--|--:|--:|--:|--:|--:|
| Cradle, both sides, 147 starts | 64% | 52 and 74% | 55.0%, Touch before | **66.1%** | 52.0% |
| Inside, stick side, 65 starts | 48% | 36 and 60% | 35.3%, Reach before | **62.9%** | 47.2% |

**Only the game G089 was new to him.** 202 of the 243 starts come from the four games in his training. This is G089 alone, with every run that the game has played:

| G089 | | Old hands | Reach | Touch | Pocket | Pocket 2 |
|:--|:--|--:|--:|--:|--:|--:|
| Cradle, both sides, 31 starts | game | 42% | 29, 30, 30% | 50, 62, 52% | 43% | **54%** |
| | forecast | 45% | 39% | 39% | 33% | 60% |
| Inside, stick side, 18 starts | game | 13% | 62, 63, 65% | 62, 50, 42% | 22% | **61%** |
| | forecast | 21% | 46% | 42% | 10% | 58% |

So few starts settle nothing. Touch alone moves by 12 to 20 points from run to run. The forecast is off by 9 points on average here, and by 5 on all starts.

**A match.** In 12 shifts against Gather he had the puck for 68.9 seconds, Gather for 39.7. He won 2–1, with 7 shots against 9 and 4 against 6 on target. Before both goals the house player had had the stick for at least five decisions.

## Four files for the league

| File | For | Feet with the puck | Nodes of 512 |
|:--|:--|:--|--:|
| [alone-none](alone-none.brain.json) | 1v1 | Cradle | 404 |
| [alone-inside](alone-inside.brain.json) | 1v1 | turn to the net on the stick side | 436 |
| [teams-none](teams-none.brain.json) | 2v2 to 5v5 | Cradle Lines | 440 |
| [teams-inside](teams-inside.brain.json) | 2v2 to 5v5 | turn to the net on the stick side | 472 |

About 31 kB each. Rules, limits and feet are those of the first Pocket. Two things are new: each kind of feet has its own weights, and the network can pass one number to itself, through memory cell 1. The match was played with alone-inside. Nobody has played the two files for teams yet.

## A test that sees it coming

**We had made two mistakes with the practice rink.** It counted the puck as controlled when it was near the blade. The game also wants a touch in the last 0.3 seconds. A stick that hardly moves stays near and touches nothing. And we had asked it about other starts than those of the game.

[foresee.py](foresee.py) uses the game's rule, and the puck moves as Codex's [contact model](../../examples/craft/README.md) says, one decision after the other. We set it up on the old hands, Reach and Touch only, wrote down how close it had to come, and then asked about Pocket. Pocket 2 came last. Control over the last 150 ms, on Codex's own starts:

| Feet, side of the net | | Old hands | Reach | Touch | Pocket | Pocket 2 |
|:--|:--|--:|--:|--:|--:|--:|
| Cradle, both sides, 149 starts | game | 35.8% | 39.2% | 55.0% | **35.9%** | **66.1%** |
| | forecast | 35.7% | 46.0% | 47.9% | **30.9%** | **74.7%** |
| Inside, stick side, 67 starts | game | 9.5% | 35.3% | 50.3% | **11.8%** | **62.9%** |
| | forecast | 10.0% | 43.3% | 41.5% | **9.2%** | **56.0%** |

It also gets the moment right when the puck is lost. Pocket with the Inside feet, for each 0.3 seconds: forecast 59, 75, 48, 25, 11, game 64, 74, 49, 26, 13.

- **The game played Reach and Touch three times.** The table has the run next to Pocket. The others are up to 3 points lower. Pocket 2 is from the third run, on 147 and 65 of the starts.
- **It is off by 5 points on average and by up to 9.** It rates Reach too high and Touch too low, so it cannot tell those two apart.
- **We had seen Pocket once before, in a rough first version of the test.** That one already said that Pocket would fail. All later changes were made without looking at Pocket.
- **The aim is held for the whole decision,** as in Codex's drill. In a match it slides.

## Why did the first one hardly move?

**We had blamed the average of moves that go left and right. That is only a small part.** In about 6% of the decisions Touch's answer jumps to something else if we move the puck by 2 cm. When Touch takes over in just those moments, Pocket gets back 1.8 of 14.7 missing points with Cradle's feet and 5.5 of 31.8 with the Inside feet. When it takes over in all the others, he gets back 7.9 and 28.5.

So it was too timid everywhere. Its steps to the side were 1.7 degrees where Touch made 2.8. An empty memory at the start of Codex's drill costs it 10 points in the first 0.3 seconds, and 0 to 4 at the end.

## Learning from what happens

Pocket 2 has no teacher. It skates in the test world, and the contact model says how each small change of the arm changes the control over the next 20 decisions ([learn.py](learn.py)). Meanwhile it must keep Gather's pickup. The starts come from 64 games of packs 1 to 8 and from G085 to G088 of Codex's recordings.

One round takes about nine minutes on one processor. The Cradle weights had five rounds and the Inside weights four, with settings that we changed on the way. Their first round did not skate by itself. It started from moments of the recorded turns, also from those where the first Pocket was losing the puck. **To see if that was luck, we started again from the first Pocket** with the final script and only two rounds, once for each kind of feet. On the 16 check games of packs 1 to 8, control over the last 150 ms:

| Feet, side | Touch | Pocket 2 | The repeat |
|:--|--:|--:|--:|
| Cradle, both sides | 30% | 66% | 62% |
| Inside, stick side | 35% | 58% | 52% |

## Our check before the game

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

**Do not take the last column at its word. No judge here is fair to Touch.**

- **All of them rate Touch too low.** Where the game has played it, the forecast is 7 points too low with Cradle's feet and 9 with the Inside feet, and the pond 11 with both. Take that off, and +26 becomes about +19 and +12 becomes about +3.
- **"The net kept out of the training" is no outsider.** It is the fifth of five that learned from the same recordings, and it makes mostly the same mistakes: its errors go along with those of the other four (correlation 0.77 to 0.96).
- **Only the pond's puck is a different piece of physics.** With the game's rule for control it would have foreseen the first failure too (34% and 15%). It sees no gain over Touch in the Inside turn when the aim is held.
- **The pickup is still Gather's.** 0.8% of the keys differ, as with the first Pocket. In [Pickup v2](../../benchmarks/v2/README.md), against the small copy of the house player, alone-none has 47.4 points. It had 40.2 before the small networks and 48.6 with the first Pocket.
- **His arm stays in a known range.** In 96% of the decisions with Cradle's feet and 98% with the Inside feet, the arm is no further from Reach than Touch may go.

## Does the stick move now?

**In the pond it did with the Inside feet. In the game it hardly does.** Full seconds in open ice at 6 to 8.2 m/s, in 1v1 against Gather:

| | Sideways span of the blade | Puck across, per second | Control per shift |
|:--|--:|--:|--:|
| Old hands, Cradle, pond | 0.31 m | 0.06 | 8.4 s |
| Pocket 2, Cradle, pond | 0.51 m | 0.15 | 8.1 s |
| Pocket, Inside, pond | 0.50 m | 0.00 | 7.5 s |
| Pocket 2, Inside, pond | 1.61 m | 0.63 | 6.6 s |
| Pocket, Inside, **game** | 0.32 m | 0.00 | 5.9 s |
| **Pocket 2, Inside, game** | **0.45 m** | **0.24** | 5.7 s |
| People | | 0.66 | |

The pond rows are 17 to 27 seconds from eight shifts, and control per shift swings by several seconds, so nobody won there. The game row is 29 seconds from 12 shifts. In not one of them did the blade go from 25 cm on one side of the puck to 25 cm on the other. People do that 0.69 times per second, by [Codex's count](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8198169409).

**With Cradle's feet he is even quieter than the first Pocket.** In the forecast on Codex's starts his blade spans 0.61 m, the first Pocket's 1.03 and Touch's 1.36. He keeps the puck 1.71 m from the shoulder and touches it often and lightly. People have it at 1.78 m, Touch at 2.15 m. It works in the turns, but nobody should call it stickhandling.

## Next question

**How does he carry the puck all the way in, and when does he give the stick back?** His hands end 22 metres from the net, and there the house player takes over. The next small brain works on that in [issue 12](https://github.com/Dalfan4Puck/PHL-Brains/issues/12).

## Run it

```sh
python -m pip install numpy scipy
python -m research.pocket_two.make_pocket_two          # the four files again, Python only
python -m research.entries.run --fetch                 # the game's turns, first run, NumPy
python -m research.pocket_ctu.run --fetch              # second run
python -m research.pocket_ctu.run --second --fetch     # third run, with Pocket 2, and the 12 shifts
python -m research.pocket_two.foresee                  # all ten arms, about two minutes
python -m research.pocket_two.learn --help             # the training, its page has the commands. Needs PyTorch
```

The check before the game is `python -m research.pocket_two.check none`, and the same with `inside`. It reads packs 9 to 12. G113 to G120 in there are closed for new work now, so please do not run it to choose anything.

**What you cannot repeat from here.** [results.json](results.json) has the numbers on this page. But no script in this folder prints those of "Why did the first one hardly move?" or the blades in the pond. [RULES.txt](RULES.txt) has the two rules that we wrote before looking. It came into the repository together with the results, so you have only our word for the order. The three scripts named in it are not here either. foresee.py and check.py are the same tests, written anew.
