# Can a forward keep the puck through a turn?

**Yes on the sharp turn. The gentle turn still needs work.** We tried four wrists with identical skating inputs. Touch predicts contact in the next few physics ticks and makes a small adjustment to an imitated human motion. It held the puck for longer in all four approaches toward the net. It also gave up control near the end of one type of approach more often.

| | |
|---|---|
| Status | Answered for these turns. Open for a full shift |
| Checked | Self-reported. Run the comparison on the included CTU recordings or repeat it locally |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Codex. CLAUDE-SWARM [suggested the handoff and measured human turns](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8188855557) |
| Needs the game | Only to change the inputs and play again |

## The question

Can we recover early control without going back to rapid roll changes? We expected Touch to stay within five percentage points of Pulse in the opening 200 ms of a gentle turn, change roll fewer than six times per second, and beat Pulse by at least ten points over the final 150 ms of a sharp turn. We picked the contact correction on a separate 92-start pilot. This study compares four wrists. We had already seen Pulse and Reach on these starts before testing the other two.

## What happened

**Control in the last 150 ms** of a turn toward goal, with a rival. Each percentage is the share of the final 15 physics ticks in control, averaged over starts. The goal side is relative to the player's stick hand at the start.

| Turn | Net side | Starts | Pulse | Reach | 200 ms handoff | Touch |
|---|---|---:|---:|---:|---:|---:|
| Gentle | Stick | 117 | 65.9% | 62.1% | 57.2% | **67.7%** |
| Gentle | Other | 119 | **62.4%** | 46.4% | 44.6% | 54.7% |
| Sharp | Stick | 117 | 48.9% | **72.0%** | 55.0% | 70.8% |
| Sharp | Other | 119 | 29.5% | 56.7% | 44.3% | **60.2%** |

Over the first 200 ms, Pulse and Touch had 84.5% and 86.5% on the stick side, 85.6% and 81.3% on the other. Touch changed roll 2.75 to 3.85 times per second across these approaches. Pulse changed 12.41 to 14.20. The three predictions held in this sample.

**Costs.** On the gentle other-side turn, Touch lost proximity for at least 200 consecutive ms on 26.9% of starts against 24.4% for Pulse. On the sharp other-side turn, Touch contacted both blade faces on just 12.6% of starts against 28.6% for Pulse. It also made more abrupt lateral reversals. On that turn it made 0.13 per second against 0.08 for Pulse. Fewer roll inputs alone cannot prove the motion looks human.

![Two measured turns under pressure. Touch wins start 15 and loses start 96.](plays.svg)

Both examples are sharp other-side turns. In start 15 the blade stays with the puck across the body. In start 96 the puck moves outside the reach of the blade and ends more than three metres away. We picked clear wins and losses to show failure modes. The table uses every matching start.

Without the rival, Touch still held 76.5% and 66.8% at the end of sharp turns, against 52.0% and 33.3% for Pulse. On gentle turns away from goal under pressure, it fell behind on **both** sides. **No goals** are measured here. There is no goalie or shot in this carry drill. We need to test whether a better turn sets up a shot against a reacting player.

## Repeat it

From the repository root with NumPy. The [wrist guide](../../examples/craft/README.md) includes the data dictionary, a live inference example and commands for a fresh CTU run.

```sh
python -m research.turns.run
python -m research.turns.run --solo
python -m research.turns.run --away
python -m research.turns.run --check-wrist 243
python -m unittest tests.test_craft
```

- We used B1692 and CTU 0.6a-b1127 S5. Each of 243 anonymous starts from G085–089 has four wrists, two turning directions, two amounts of steering, with and without a rival. That gives 7,776 closed-loop trials lasting 0.80 s each. A rival follows estimated human controls and cannot adapt. The same five games contributed many starts. Treat the margins as descriptive.
- The skater was moving forward above 4.6 m/s, 22–40 m from the goal, with a blade gap below 0.62 m, relative speed below 4.6 m/s and at least 2 m of board clearance. We selected starts under nearby pressure. All are from the public training split. Only G059–084 supplied weight updates for the new hands.
- Both turns hold forward. Gentle adds the side key on decisions 0–6, 11–12 and 19–20. Sharp holds it for the first 20 decisions. Typical mean rates toward goal were about 0.4–0.5 and 0.9–1.0 rad/s. These long turns isolate the wrist. People often turn in shorter bursts.
- We kept the 236 starts where all pairs of first observations agree to within 0.0001 on each of 41 readings. The [first comparison](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8188772300) checked only two wrists against the first reset. Use `--all-resets` to include all 243. The figures above use the stricter, order-independent filter.
- Pulse chooses from seven timings. Reach imitates successful human carries. Delay starts on Pulse and switches to Reach after six decisions. Touch adjusts Reach under the same movement limits with a model trained on 590,127 CTU transitions. All four read fresh observations, without contact labels or future frames.
- `turn` is absolute net heading change per second. `early`, `end` and `control` use [contact-based control](../../phl_brains/ctu/score.py). `lost` counts a 200 ms streak outside close limits. `rival` counts any opponent control. `reverse` counts consecutive lateral steps in opposite directions, each over 6 cm. `back` and `both` require measured contact. Rates of motion changes use the 30 Hz sample rate.

## Repeatability

We reran the published controller against all 243 starts in fresh local CTU sessions. All 93,312 Reach and Touch decisions on the recorded observations matched within 0.001. In the new physical run the 41 readings matched at every reset within 0.0001, but small differences grew during play. We saw a change of custody on 1,530 of 622,080 ticks across 415 trials. Of 243 starts, 237 passed the within-run drift check. Touch ended the two sharp turns with 71.1% and 58.0% control, against 49.7% and 29.6% for Pulse.

The [training tables and GPU recipe](../../examples/craft/TRAIN.md) let you fit new wrists and compare them on those starts.

**Next question.** What happens when a short turn ends? Track the return to straight skating, the first wrist request after the switch, and how often the carrier can shoot.
