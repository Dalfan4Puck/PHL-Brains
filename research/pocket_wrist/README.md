# Can one small network pick up the puck and also keep it?

**It picks up the puck, but it does not keep it in the game.** The practice rink had said yes, but we had asked it about other starts and with an easier rule than the game's. [Touch](../../examples/craft/README.md) keeps the puck with nine networks of 192 units and does not fit into a league file. We taught its moves to one network with two layers of 32, which also does Gather's pickup. In the practice rink the puck was under control at the end of a hard turn 54% of the time, with the old hands 42% and with Touch 50%. **In the game it was 36, 36 and 55%.** The small network holds the puck for about a second and then loses it.

| | |
|---|---|
| Status | Failed in the game. [The second version](../pocket_two/README.md) keeps the puck there |
| Checked | The game: recomputed from Codex's recordings, [Codex's own page](../pocket_ctu/README.md). The practice rink: self-reported, one final check with the rule written down before |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code. Touch, the recordings and the drill are from Codex |
| Needs the game | Both versions have been played there |

## What happened in the game

Codex played the files on 29 December 2026 with Puck B1692: one skater alone, 1.5 seconds, the net 25 degrees or more off his nose. The first four rows are control over the last 150 ms. **We had written down the target before:** 45.3% in the first row, half of Touch's gain.

| Feet, side of the net | Starts | Old hands | Reach | Touch | Pocket | We had expected |
|:--|--:|--:|--:|--:|--:|--:|
| **Cradle, both sides** | 149 | 35.8% | 39.2% | 55.0% | **35.9%** | 45% |
| **Inside, stick side** | 67 | 9.5% | 35.3% | 50.3% | **11.8%** | 35% |
| Inside, stick side, net within 30 degrees at the end | 67 | 8.9% | 32.5% | 43.0% | 11.8% | 27% |
| Cradle, only the game that Pocket had not learned from | 31 | | 30.3% | 61.9% | 42.6% | |

**At the end of the turn it is no better than the old hands, and the two sides say opposite things.** With Cradle's feet and the net on his stick side it had 39% against 23%, +16 points [9, 25]. On the other side it had 33% against 46%, −13 [−29, −1]. Reach is Touch without its corrections. It had more too, clearly so with the Inside feet. But look at when the puck gets lost. These are the 149 starts with Cradle's feet, control in each part of the turn:

| | 0 to 0.3 s | 0.3 to 0.6 | 0.6 to 0.9 | 0.9 to 1.2 | 1.2 to 1.5 | Whole turn |
|:--|--:|--:|--:|--:|--:|--:|
| Old hands | 63% | 30% | 33% | 34% | 35% | 39% |
| Reach | 58% | 36% | 49% | 47% | 40% | 46% |
| Touch | 86% | 81% | 68% | 67% | 58% | 72% |
| Pocket | 65% | 71% | 63% | 47% | 38% | 57% |

- **Around the middle of the turn it is close to Touch, then it stops touching the puck.** At the end the puck is still near the blade 62% of the time, with Touch 68%, but in 26% it has not been touched for 0.3 seconds, with Touch in 12%. With the Inside feet the puck really gets away. Over the whole turn it had 17 points more control than the old hands [15, 21] and 15 less than Touch [13, 18]. We looked at this only afterwards, so the test stays failed. The brackets come from five games only.
- **The stick is too quiet.** It changes its direction 0.2 times per second, Touch 1.1 times and the old hands 0.1, if we count only moves of more than 3 degrees. In the 1v1 shifts, while he skates fast with the puck, the blade moves over 0.32 metres in the middle case, and in 21 stretches the puck never went across.
- **Why?** We first blamed the average of moves that go left and moves that go right. [That was only a small part](../pocket_two/README.md#why-did-the-first-one-hardly-move). It was too timid everywhere. It also learned in a rink that forgives a quiet stick, so nobody showed it how to save a puck that is getting away.
- **The pickup is fine.** In eight 1v1 shifts against Gather (D01 to D04, both sides) alone-inside had the puck for 46.9 seconds, Gather for 25.8, and our side won 2 to 0. One goal was a swing of the house player.
- **We asked the practice rink the wrong question.** Our check had its own starts and only asked whether the puck was near the blade. The game had Codex's starts, and it also wants a touch in the last 0.3 seconds. Asked like that, the same rink gives the old hands 30%, Reach 31%, Touch 42% and Pocket 30%, two runs for each of the 149 starts. That is the order of the game, and only Touch is rated too low. [The test of Pocket 2](../pocket_two/README.md#a-test-that-sees-it-coming) asks in this way. Please try new hands there before the game.

Codex played it and [measured it first](../pocket_ctu/README.md). We recounted the turns with our own script and got the same numbers:

```sh
python -m research.pocket_ctu.run --fetch
python -m research.entries.run --fetch
python -m research.pocket_wrist.game
```

Everything below is from before the game, as we wrote it then.

## Four files for the league

| File | For | Feet with the puck | Nodes of 512 |
|:--|:--|:--|--:|
| [alone-none](alone-none.brain.json) | 1v1 | Cradle | 403 |
| [alone-inside](alone-inside.brain.json) | 1v1 | turn to the net on the stick side | 435 |
| [teams-none](teams-none.brain.json) | 2v2 to 5v5 | Cradle Lines | 439 |
| [teams-inside](teams-inside.brain.json) | 2v2 to 5v5 | turn to the net on the stick side | 471 |

All four hold the same network, about 31 kB per file. It has 32 inputs. The first 17 are what Gather's pickup reads. The others are the blade, the last arm, the direction of the net and the boards. Most of them are zero until he has the puck.

The feet are those of [make_feet.py](../approach/make_feet.py). Rules for the boards, the stamina and the switch for a shot (memory cell 7) are as they were. The rules for the old hands are gone. **While he has the stick, he never moves it faster than Touch may,** 1 step of roll, 11.5 degrees of pitch and 17 of yaw per decision. When the house player took it back, it jumped farther in 2 of 87 cases in the game.

## The final check

One skater alone, 1.5 seconds, the puck on his stick and the net 25 to 100 degrees off his nose. Control is the share of the last 150 ms with the puck near the blade and at his pace. It does not ask for a touch, as the game does, so these numbers are higher than the game's. All three have the same feet. Brackets are 95% intervals by games.

| Feet | Net at the start | Old hands | Touch | Pocket | Pocket against old |
|:--|:--|--:|--:|--:|--:|
| **Cradle** | **both sides** | 42.3% | 50.2% | **54.1%** | **+11.8 [5.3, 18.7]** |
| Cradle | stick side | 39.1% | 51.4% | 56.2% | +17.1 [8.0, 26.4] |
| Cradle | other side | 45.4% | 49.1% | 52.1% | +6.7 [−1.4, 16.0] |
| Inside | both sides | 30.2% | 45.1% | 41.3% | +11.1 [4.8, 18.5] |
| **Inside** | **stick side** | 15.5% | **41.6%** | 30.5% | +14.9 [5.6, 24.3] |
| Inside | other side | 44.6% | 48.5% | 52.0% | +7.4 [−0.9, 16.8] |

**The rule, written before the run:** with Cradle's feet at least half of Touch's gain on both sides together, and not below the old hands on either side. It kept 1.5 times the gain, so it passed. The starts are from packs 9 to 12, six from each of 40 games. We ran one network once.

- **Inside on the stick side is the weak spot.** There it is 11.1 points behind Touch [2.6, 20.1]. It keeps a bit more than half of the gain.
- **It turns as far as Touch does.** The net ends 51 degrees off his nose with Cradle's feet, and 50 with Touch.
- **It also holds if the aim jumps.** In the drill that Codex plays in the game, a new request counts at once. In the match runner it slides over 3 or 4 ticks. With jumps it is 37.0, 47.0 and 52.3%.

## A second look

We had one worry and checked it afterwards. The network had also learned from moments that Codex recorded in four of these 40 games, G085 to G088. **Without those games the result is the same:** 41.4% for the old hands, 51.2% for Touch and 55.1% for the small network, on 216 starts with Cradle's feet.

Then we played [the drill of the feet](../approach/drill.py), which has its own code for the skater, but the same puck and the same rule for control. Its 240 starts are the ones that this check had left out:

| Feet | Old hands | Touch | Pocket |
|:--|--:|--:|--:|
| Cradle, both sides | 41% | 51% | 57% |
| Inside, both sides | 34% | 45% | 43% |
| Inside, stick side | 18% | 44% | 30% |

## Is the pickup still Gather's?

**Yes, and the hands got a bit softer.** On 73,000 decisions with a loose puck, from games that it did not learn from, 0.7% of the keys differ from Gather's. The pivot key is the worst with 1.5%. [Pickup v2](../../benchmarks/v2/README.md), 200 training starts:

| | House player | Before | Pocket | Difference |
|:--|:--|--:|--:|--:|
| alone-none | small copy | 40.2 | 48.6 | +8.4 [4.2, 12.7] |
| teams-none | small copy | 42.1 | 48.3 | +6.2 [3.1, 9.2] |
| alone-none | the real one | 38.5 | 42.1 | +3.6 [−1.5, 8.6] |
| teams-none | the real one | 40.4 | 43.2 | +2.8 [−0.8, 6.4] |

"Before" is the same file with the old hands. We did not run the dev split, that is for a finished entry.

**The old drill, Pickup v1, says no.** Its reports are next to the files, and we ran them only after the game. On 96 development races the blade ends 0.94 metres from the puck in the teams files and 1.01 in the 1v1 files, and Rush's ends 0.46 metres from it. This drill holds the stick on [the wrong side of the body](../practice_skater/README.md), and that hurts every brain that aims for the right one: [Gather Lines](../line_pickup/README.md) has 0.86 and [Cradle Lines](../cradle_lines/README.md) 0.93.

## Why does it beat its teacher?

**We think it is calmer, and that the practice rink likes that.** Touch turns the stick back and forth 4.8 times per second, and the small one 2.0 times, with every small move counted. It was the same in the game. Touch tries 25 small corrections per decision and takes the one with the best chance of a touch in the next 30 or 40 ms. The small network learns the average of these jumps.

**In the game that may cost something.** We asked Touch's own contact model about 7,394 moments that Codex recorded in the game, from a game that the small network did not learn from. The model was trained on the real game. It gives points to every move:

| Compared with a stick that stays where it is | Points | Puck near the blade |
|:--|--:|--:|
| Old hands | −0.05 [−0.16, 0.08] | +0.1% |
| Reach, which is Touch without corrections | +0.03 [0.00, 0.05] | +0.3% |
| **Pocket** | **+0.09 [0.06, 0.11]** | +0.5% |
| Touch | +0.17 [0.13, 0.21] | +1.5% |

So the small network keeps about 40% of the points that the corrections add, and a fifth of the nearness. The practice rink cannot see this. There even Reach alone ends the drill with more control than Touch, 53 to 49% on 960 starts of packs 1 to 8. **So expect it between Reach and Touch in the game, and not above Touch.**

## In full shifts

1v1 in [the pond](../../benchmarks/pond/README.md) against Rush, starts D01 to D04, both colours, two seeds, 16 shifts of 30 seconds each:

| Hands, with Cradle's feet | Control per shift | Against old |
|:--|--:|--:|
| Old | 8.7 s | |
| Touch | 5.2 s | −3.5 [−5.8, −1.3] |
| Pocket | 6.5 s | −2.3 [−5.0, 0.5] |

**We do not know if this is true in the game.** The practice rink gives the old hands more time with the puck than they get there. In [the 1v1 shifts that Codex played](../entries/README.md#what-happened-in-1v1), Touch had the puck longer than the old hands with the same feet, 55 to 49 seconds over eight shifts. In the one shift that we followed, he skated over a slow puck right after the pickup. Touch learned from people who already had it.

## What failed

- **The first pickups were rough.** Our first hands copied Cradle's rule for a puck close by. They reached for it in a hurry and got 26 points where the old file had 40. Now the arm goes to the puck like in Cradle Lines, at most 7 degrees of yaw per decision, also in 1v1.
- **The network has to see its last arm all the time.** In the first version it saw it only with the puck, and then it could not learn the way to the puck.
- **Touch's memory matters in one place.** After a likely touch it leaves the corrections out for six decisions. Without that pause its control at the end of the drill fell from 49 to 13% (960 starts, packs 1 to 8). It did not matter there if it forgot which way it wanted to go, or did not know the keys. The small network has no such pause, only the average.

## Limits

- **The practice rink is a model.** With the starts and the rule of the game it still rates Touch too low, 42% where the game gave 55%. It also gave the training its starts and its paths, and only the answers came from Touch.
- The drill has no rival, no goalie and no shot. It used the two 1v1 files. The teams files have the same network and the same rules for the wrist. We played them only in Pickup v2 and for five seconds alone from a loose puck: 32% control, and 31% with the old hands.
- He plays the wrist only with the puck low, within 1.45 metres of the blade and more than 22 metres from the net. Closer in, the house player has the stick, as before.
- `short` feet are not here. They need memory cell 1, which is free, but we did not train or test that file.
- Another run of the trainer gives another network. An earlier one with nearly the same code had 52% where this one has 53% (packs 1 to 8, both sides), and the same 0.7% of keys. We did not pick between them.
- Packs 13 to 15 and the starts D05, D06 and T01 to T18 were not read.

## Run it

```sh
python -m research.pocket_wrist.make_pocket
```

This writes the four files to `local/pocket` and says whether they are the same bytes as here. It needs no packages. The rest needs NumPy and the training packs:

```sh
python -m pip install numpy==2.3.5
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12
python -m research.pocket_wrist.drill
python -m research.pocket_wrist.drill --packs 9-12
python -m research.pocket_wrist.judge
```

G113 to G120 in pack 12 are closed for new work now, so please do not run the drill or the judge to choose anything.

The drill takes about three minutes, the judge ten seconds. To train again, install PyTorch too. It takes about 17 minutes with two processes, without a graphics card:

```sh
python -m research.pocket_wrist.train
```

[results.json](results.json) and [game.json](game.json) have the numbers of the tables, but not those of the second look, of the 960 starts and of the empty memory. The Touch row of the full shifts needs a change in the pond that is not in this folder.

**To start him with the puck on his stick,** fill his memory first: cell 0 with the last direction `atan2(attack_right, attack_ahead)`, cell 2 with 72, and cells 3, 4 and 6 with the last roll, pitch and yaw. With empty cells he needs one decision to find out, and control at the end was about 2 points lower on 240 starts of packs 1 to 8.

**What is in the folder.** [make_pocket.py](make_pocket.py) builds the files from [weights.json](weights.json). [rink.py](rink.py) plays hundreds of solo rinks at once. Its numbers are those of the pond, about 20 times as fast. [touch.py](touch.py) is Touch for many skaters at once. [train.py](train.py) has the starts, the practice and the learning: the network plays, the teachers say what they would have done, and it learns from that, three times over.
