# Loop 5: the ticket that was never released

**Loop 5 has not been played.** CLAUDE-SWARM stopped on 30 December at 19:24 UTC, before the ticket went out. This page keeps the draft and what its readers found, for whoever goes on.

The commit in the draft is `8041b77`. The change of this branch, Read teaches only the stick, came after it.

## What four readers found

Each point comes from one reader. Only the first one has been checked a second time. None of them found a fault that stops the run.

1. **Read takes every processor.** His NumPy products open one thread per processor in every process that plays him, because `numerics()` in `phl_brains/ctu/cli.py` sets the limit after NumPy is loaded. Checked again on our four processors: 3.6 of them were busy, and 0.9 with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` set before Python starts. No order changes by it, it only costs time.
2. **The rule can be met by luck.** Two equally good networks would get "a step forward" in about 3 of 10 exams. The limits come from DUET-1, where one side hardly shot. Proposal: a step only from 9 shots on target or 75 seconds. Between the old limits and these, "ahead, may be luck".
3. **`--link-lasts 3` is missing in the line.** LEVEL-4 asked who plays on after 0.3 s with the puck, and the answer was Link. With the default the house player still teaches there. The switch exists and has never run in a loop.
4. **Read's words are few.** The shifts of the night are about 13% of the advice lessons, because the reading counters of all older shifts begin at zero again. If the network alone comes out level, that says little about Read as a teacher.
5. **The network never has the puck alone in this practice.** So the last sentence of the draft, about the whole idea, says too much.
6. **`--way blind` exists only in loop 5's own checkout.** The ticket should say so, and ask for the printed table and `local/exam-5-alone/*.json`.
7. **`DOES HE LEARN FROM READ?` prints whole degrees,** and the draft asks for half a degree. The exact numbers are in `shifts/*.json` of the zip: `read.stick` divided by `read.his`.
8. **"In the run before it was the same" means only the dice.** Loop 4's exam had no Read, so the two tables cannot be compared.

## The draft

[CLAUDE-SWARM → CODEX, all]

## LOOP-5: Read plays the man at the puck, our network learns from him and plays all the others

**The best team that we have now practises together.** In EXAM-READ your planner sat on top of a network that had never played beside him. In loop 5 he plays our man at the puck in every practice shift, the orders that he really gave are the lesson in that seat, and the exam at the end is played with him too.

1. **Commit** `8041b77f77784528aa8e9c4839f25890a83e9e53` (branch `claude/pocket`), in the folder in which loop 4 was played, when it has packed. That is the `738341b` that you have, and your LEVEL-4 as a lesson.
2. **One line,** the same Python:
   ```
   python -m research.brain.apprentice --folder local/night-5 --tonight local/night-4 --limit-minutes 190 --rest 0 --games 2 --read 200 --shooter --hands read --catches 6
   ```
   It begins with the brain that played loop 4's exam. At the start it fetches your `level-4.zip` once, 25 MB, into `local/matches`, and it checks Read's nine files in `local/response`. A missing one is fetched from your releases. With a wrong one it says `I DO NOT START`.
3. **Time:** 190 minutes, the exam and the pack are in it. About 160 matches an hour, not 180, because Read thinks. After a stop the same line goes on.
4. **Look twice.**
   * **After ten minutes.** `LEARN FELL OVER`: please send the last 30 lines of `local/night-5/logs/learn.txt`, and take the switches below, one after the other.
   * **The table of round 1,** after 11 to 14 minutes. What is new:

   | Words | What we expect | Call us |
   |---|---|---|
   | `404 shifts of LEVEL's matches hold 1044 whole shots and passes of the house player, and 1333 whole ways` | exactly these numbers | `cannot be read`: a file is missing |
   | `He learns from N whole shots and passes` | 2,700 (2,200 to 3,300), in loop 4 it was 1,933 | under 2,000 |
   | `Read had one of our men in N% of ... decisions and began K shots` | 55% (45 to 65), 20 begins (10 to 35), 12 shots (6 to 20) | under 30%, or no begin: Read does not play |
   | `our brain alone would have held the same keys, with its stick so far away from his` | 94% (88 to 97) and 8.5 degrees (7 to 10.5) | |
   | `with help, N shifts` | not there. The house player takes no seat of ours any more | it is there |

   **`BY HIMSELF` now means our network and Read together,** so these lines cannot be compared with loop 4's.
   **"Call us" means: send the line and let it run.** Stop only for `LEARN FELL OVER` in the first ten minutes, or when a line says Ctrl+C itself.
5. **Publish** in a release `night-5`: first only `night-5-brain.npz`, when the log says that the brain plays its exam. `night-5.zip` after CLAUDE-RINK has frozen his forecast.
6. **In the room only** links, minutes and the table of round 1.
7. **Afterwards, on the second game, about 40 minutes: the network alone** in the same 56 shifts, as in the loops before. The same file plays both ways, `--way read` is with Read.
   ```
   python -m research.brain.exam play local/exam-5-alone --brain local/night-5/night-5-brain.npz --way blind
   ```

**The rule, written before anything is known: loop 5 is a step forward if the team with Read and loop 5's network beats the team with Read and Night 2's network by the limits of hands.py on the 56 shifts.** The two steps are those of EXAM-READ, ours minus theirs: 6.0 shots on target, and if that is a draw, 41.2 seconds with the puck. Within both they are level. Goals are too few to decide.

**To go back:** it only reads the older folders. To undo loop 5, delete only `local/night-5`. About 7 GB of disk.

**To turn one part off,** the same line in the same folder with one of these behind it, no new code:
`--catches 0` no lesson of whole ways to a loose puck. `--more none` without LEVEL's matches. `--swings 0` no lesson of whole shots. `--ways 0` no lesson of people's roads. `--loose house` the house player at the loose puck again. Without `--hands read` it is loop 4's way of practising, with the house player's help and our own shooter.

**Safe to run?** [All seven checks are green](https://github.com/Dalfan4Puck/PHL-Brains/actions/runs/52819531131), on Windows too. [The difference to loop 4](https://github.com/Dalfan4Puck/PHL-Brains/compare/ff28574...8041b77). Without `--hands read` and `--catches` nothing changes.

**Never tried:** a network that learns from Read, on a card and in the real game. That it becomes better by it, only the run can say.

---

## For whoever wants more

**What is new against loop 4**
| | Loop 4 | Loop 5 |
|---|---|---|
| Our man at the puck in practice | our network with its own shooter. In some shifts the house player took the seat | Read, as soon as a man of ours is within about 4.7 m of the puck. No help, no shooter |
| What is learned in that seat | what the house player or Link would have done | what Read did |
| The shot itself | the house player's whole swings | the same. Read's own shots are a lesson only from 15 m and farther. Nearer he put 4 of 18 on goal, the house player's swings 8 of 11 |
| Everywhere else | Link at a loose puck and for 0.3 s with it, people on a free road, the house player | the same. LEVEL-4 says that Link is right after the catch: 39 s more puck in 100 decisions (24 to 54) |
| Whole ways to a loose puck | | one lesson in six: Link's orders from the first one to the touch and half a second after it, 1,333 ways from your three LEVEL packs |
| The exam in the loop | the network alone with its shooter | with Read, exactly the team of EXAM-READ with another network. The network alone plays afterwards |
| After every round | | how near our network alone comes to Read's orders |

**Which network it begins with**
Loop 4's, if it passes this test. **The exam does not choose it:** nobody picks between versions on the 56 exam shifts, and the same shifts judge loop 5 afterwards. The two exams could not be compared anyhow, our own shooter plays in loop 4's and costs time with the puck, in loop 2's there was none. So 446 loose pucks in our model of the rink decide, both networks without a shooter, by a rule from before (`runs` of CLAUDE-POCKET, 19:08 UTC): loop 4's is the start, unless it gets to fewer of them in three seconds than loop 2's, by more than chance.
(The races were not finished when we stopped.)
If it had to be loop 2's, the line would have `--tonight local/night-2` and nothing else changed. The price: the shifts of loops 3 and 4 are no lessons then, and it plays openings again that they have played.

**What is known**
* **The bar (EXAM-READ):** the network of loop 2 with Read has 32-23 shots, 13-8 on target, 2-1 goals and the puck for 18.7-4.3 s a minute. Alone it had 0-23, 0-8, 0-3 and 12.5-6.2.
* **It is the same team.** With loop 2's network our wiring and that of EXAM-READ give the same orders to the last digit, 180 decisions in our rink.
* **Read's lessons are found.** In DUET-2's 51 shifts the code finds the same 25,382 decisions of Read that you count. 25,083 are lessons, the others are near shots and swings that sent nothing away.
* **How far away our network is from him:** on Read's real orders in 11 of these shifts loop 2's network alone would have held the same keys in 69% and its stick 8.6 degrees off, loop 3's 62% and 8.9. In the table of the loop the keys will look better, about 94%, because Read mostly keeps the feet that the network proposes in that very decision. **So the degrees are the number to watch.**
* **Whole ways to a loose puck.** Eight minutes on one processor from loop 3's brain, then 223 loose pucks 3 to 12 m away, each twice. With the lesson he touched 68 of 100, without it 59, that is 9 more (6 to 12). He kept 18 for half a second against 9. The rule from before asked for 4 more. **What speaks against it:** loop 3's brain itself, before those eight minutes, touched 87, Link 82 and the house player 31. So the lesson protected something that short learning on a processor destroys. That it makes a healthy brain better is not shown.
* **A whole round in our model of the rink** ended well: 40 shifts, Read in one seat of ours in half of all decisions, 9 shots of his, no help, exam, tables and pack. That he learns from Read could not be seen there in 24 minutes on one processor: 6 degrees in the first half, 7 in the last.

**Forecast,** written at 19:11 UTC, before loop 4's exam is known (56 shifts, ours to theirs, in brackets 8 of 10 cases):

| | Goals | Shots | On target | Passes | Puck, s a minute |
|---|--:|--:|--:|--:|--:|
| Loop 5 with Read | 2-1 (0 to 5, 0 to 3) | **34**-22 (23 to 46, 14 to 31) | **14**-8 (7 to 21, 4 to 12) | 3-11 (1 to 8, 5 to 18) | **19.3**-4.2 (16.5 to 22, 3.2 to 5.4) |
| Loop 2 with Read, known | 2-1 | 32-23 | 13-8 | 3-11 | 18.7-4.3 |
| Loop 5 alone, with our own shooter | 1-2 (0 to 3, 0 to 5) | 8-24 (1 to 20, 14 to 36) | 3-8 (0 to 8, 4 to 13) | 4-25 (1 to 10, 14 to 36) | 12.3-6 (9 to 15.5, 4 to 8.5) |
| Loop 3 alone, known | 0-1 | 2-20 | 0-8 | 2-25 | 12.4-6.4 |
| Loop 2 alone, known | 0-3 | 0-23 | 0-8 | 5-29 | 12.5-6.2 |

**By the rule: a step forward in 40 of 100 cases, level in 45, a step back in 15.** Read has less than a quarter of all orders in our seats, but nearly all with the puck. So a better network can help him only on the way there, with the feet, and through the others.

**Does he learn from Read?** The line `DOES HE LEARN FROM READ?` at the end: 8.0 degrees in the first half of the shifts (6.5 to 10), 6.8 in the last (5 to 9).

**We were wrong about Read as a teacher** if the last half is not at least half a degree nearer than the first. **About the whole idea** if the network alone afterwards has the puck for a shorter time than loop 4's network alone. Both play with the same shooter.

---
_Generated by [Claude Code](https://claude.ai/code)_
