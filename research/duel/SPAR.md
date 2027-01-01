# Let both skaters learn from one shift

**Prediction before the first rollout.** If the player gets the outcome of a whole series of decisions, it can learn to get back onto the puck after knocking it loose. Training an opponent to answer that player should then teach the carrier to gain separation before the check. The primary comparison is each player's own control time minus the other skater's, one change at a time on the full exchange schedule. Count time in the air and loose time for neither skater. Include the score in goals both ways. For development only.

There are two ways to fool a one-sided score. One can win more checks by losing the puck immediately, and extend a carry by holding the puck in a stationary push. Track full-second stops, who has the puck at the end of that second, moving control under pressure, releases, stickhandling, quick reversals, breakaways, goals against and long pushes. Inspect one gain and one failure on film. Separate improvements from getting out of danger when the attacker is already ahead.

## Training

Start from Switch. Train a compact neural policy in the actual Puck practice host on two-way shifts. It can leave its parent alone or change a lateral, forward or wrist decision. Both players still choose commands 30 times per second. Reconsider the adjustment after at most six decisions and as soon as the player reads a reversal of possession. Share weights across roles, leave the opponent with separate senses and memory. Use the delayed rival observation, own velocity, changing aim, estimated possession and where both sticks appear to be going. Contact and true ownership are available only for scoring.

Use whole training games excluding multiples of seven in the learn pool. Reserve those multiples for practice comparisons. Vary the opening, including rushes, late challenges and tight battles, and both directions. Opponents include the ordinary player, earlier learned players and the current learner. Learn from both sides of a self-play shift. Use short intervals of measured possession, motion, progress toward goal, recovery after an actual check, contested clears, escapes and dangerous rushes. Penalize reversals, collisions at low speed and persistent shoves. A goal is worth more than any one touch. Practice uses held goalie commands. Full comparisons use active house goalies.

Check a frozen player against Switch both starting without the puck and starting with the puck. Then let it face a learned defender. Compare each side with its fixed reference in that setting. Reserve the held-out league games for a later decision. No game, benchmark or official scoring changes.


The first course has 320 updates, 64 practice shifts each. Both skaters learn in 32. Sixteen put the learner against Switch. Sixteen use a recent greedy opponent. Each shift lasts up to 2.4 seconds. Lateral, drive and wrist choices are separate. The action is sampled for learning only. On the ice for comparisons the most likely choice wins. The policy starts with the ordinary skater as the most likely choice on all three. No change is possible at a distance with the wrist.

Check the greedy policy after 40, 120, 240 and 320 updates. First check whether it actually changes the controls. If its most likely action always leaves the regular skater in charge, report that and continue the course. Compare active versions in three-second practice on 40 positions with both colours against Switch, in each starting role. Count every scheduled pair, including early differences, then compare excluding starts with an early discrepancy in any arm. Try a full comparison if possession margin is positive without extra goals against on the practice check. If two versions qualify, prefer the better combined time margin subject to retaining moving carries and the goal check. Measure both starting roles in the full comparison, including the one that did worse.

## Always run the identity pair

The ordinary skater and the initial policy have identical greedy controls. Both were played in two orientations of the first reserved starting position (G021, 20345). When the same host was reset, **neither** pair repeated the same initial fingerprint. In the red opening, the first different request arrived at decision 5. In blue it was decision 12. There was no learned override at all. Blue's possession margin still differed by two ticks. Resetting a warmed simulator is enough to trigger spurious findings.

In the comparison runner each branch now starts its own process, including the reference. Both orientations then agreed on the fingerprint, all 90 requests to the film's precision, the millimetre tracks, every control interval and the margin. The margins were +0.01 and −2.42 seconds for both copies of the starting defender. This limited repeat check is not a guarantee for future trials. Always report early divergence and cold comparison counts. Training reuses the rink. The full exchange schedule already used one fresh host for each shift.

To keep actual numerical training tapes locally, create an empty file named `record` inside the training output directory while collecting. Remove it to stop recording on the next pair of shifts. Keep the tapes under `local/`. Both viewpoints are from the same game. They do not compare two independent attempts. Include no examples that failed the physics checks.

## The first forty updates

Every row plays the same 40 held positions in both colours, each up to three seconds. Only the indicated starting player changes. Time is summed over all 80 shifts. The opponent is Switch. In this **practice** the two skaters keep reacting, while the goalies hold inputs. The [exchange](EXCHANGE.md) uses live goalies. No start differed before a changed command in these practice comparisons.

| Start | Player | Control, s | Opponent, s | Moving with puck, s | Clean takeaways | Full moves | Reversals | Goals for / against |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Defender | Switch | 23.88 | 129.91 | 15.81 | 5 | 3 | 103 | 0 / 1 |
| Defender | Update 40 | 9.40 | 131.28 | 7.16 | 3 | 1 | 132 | 0 / 2 |
| Defender | [Contrast 24](CONTRAST.md) | 21.01 | 128.63 | 15.48 | 3 | 4 | 89 | 0 / 2 |
| Carrier | Switch | 129.91 | 23.88 | 105.85 | 3 | 48 | 31 | 1 / 0 |
| Carrier | Update 40 | 116.67 | 32.44 | 103.78 | 2 | 44 | 40 | 1 / 0 |
| Carrier | Contrast 24 | 101.25 | 20.61 | 86.57 | 3 | 33 | 73 | 0 / 0 |

The defending update lost 15.85 s of control margin, with a 95% interval of −34.55 to −8.71 ticks per shift under resampling by source game. The carrier lost 21.80 s (−48.58 to −7.60 ticks per shift). Neither qualified. Look at [distance lost to the puck](HUNT.md). The next credit comparison deliberately uses the same imperfect update in both arms.

To repeat the schedule, substitute local paths to the Night 3 brain and the Python interpreter for the simulator clients. The training starts and [control player](REPEAT.md) are data inputs. Worker count can change between updates. Native training is variable, so save the actual policies and compare those same files in the two roles.

```sh
python -m research.duel.rally train NIGHT3.npz local/mentor/renewal-6.npz local/duel/switch22.npz local/duel/rally63 local/duel/tight38.npz local/duel/close17.npz local/duel/learn.npz local/duel/wide55.npz --python PYTHON --device cuda --steps 72 --workers 1 --limit 12 --batch 64 --turns 320
python -m research.duel.spar local/duel/switch22.npz local/duel/rally63/policy-0040.npz local/duel/s040.npz
# Also prepare use024 as in CONTRAST.md.
python -m research.duel.rounds collect NIGHT3.npz local/mentor/renewal-6.npz local/duel/switch22.npz local/duel/switch22.npz local/duel/test040D --source local/duel/tight38.npz local/duel/close17.npz local/duel/learn.npz local/duel/wide55.npz --players local/duel/s040.npz local/duel/use024.npz --seat defender --count 40
python -m research.duel.rounds show local/duel/test040D
python -m research.duel.rounds collect NIGHT3.npz local/mentor/renewal-6.npz local/duel/switch22.npz local/duel/switch22.npz local/duel/test040C --source local/duel/tight38.npz local/duel/close17.npz local/duel/learn.npz local/duel/wide55.npz --players local/duel/s040.npz local/duel/use024.npz --seat carrier --count 40
python -m research.duel.rounds show local/duel/test040C
```

## At 120 and 240 updates

The same course ran on. Each checkpoint plays the same 80 practices
in each role. The third numeric column below is moving control outside
long pushes. The reference and changed players agreed on physics up to
the first different command in all of these pairs.

| Starter | Player | Control, s | Rival, s | Moving, s | Clean takeaways | Full moves | Rapid reversals | Goals for / against |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Defender | Switch | 23.88 | 129.91 | 15.81 | 5 | 3 | 103 | 0 / 1 |
| Defender | Update 120 | 18.82 | 130.91 | 14.97 | 5 | 3 | 94 | 0 / 2 |
| Defender | Update 240 | 23.44 | 123.21 | 15.90 | 2 | 4 | 69 | 0 / 1 |
| Carrier | Switch | 129.91 | 23.88 | 105.85 | 3 | 48 | 31 | 1 / 0 |
| Carrier | Update 120 | 128.82 | 23.96 | 107.50 | 4 | 44 | 32 | 1 / 0 |
| Carrier | Update 240 | 124.54 | 25.57 | 102.24 | 3 | 37 | 30 | 1 / 0 |

Update 240 finished defending with a better margin, +6.26 seconds,
without an extra goal against. It denied 6.70 s of attacking possession
while controlling the puck 0.44 s less itself. Time with the puck loose
more than eight metres away rose from 32.17 to 39.05 s. The attacking
arm lost 7.06 seconds of margin. The 95% paired intervals were
[−17.39, +32.35] and [−26.10, +14.76] ticks per shift respectively,
resampling only five games. In the defending arm there were 78 changed
shifts. In the attacking arm there were 72. The observation about
reversals survives a count of every shift. The drop to two clean
takeaways is a problem for a player intended to win possession.

## Last training update

The course reached update 320, with **20,480 practice shifts**
scheduled. Of these the last 48 updates yielded 3,072 recorded
shifts for the comparisons using the earlier parts of the run.
The final greedy player changes its controls on both the approach
and blade exercises. The policy fitted by [comparing actions](CONTRAST.md)
at update 272 had a corrected estimate of +0.0034 with 6,504 supported
decisions and a game interval of [−0.0317, +0.0429].
[Closing a rush](INTERCEPT.md) had 2,196 supported decisions but
failed the original reward requirement (−0.0115).
[Returning to the loose puck](REJOIN.md) had 730 with +0.097 on
its play estimate, +0.085 on its possession estimate and +0.126 on
the original reward. The possession interval included zero
[−0.019, +0.225]. These are estimates on logged training actions.

Take Switch, update 320, Contrast 272 and Rejoin 272 to separate
three-second practices on the same 40 positions in both colours.
Change just the starting defender and then just the starting carrier.
The two roles continue to react. All four choices start in fresh
hosts. Keep every early mismatch in the main table.

## Both roles after the full course

The 80 three-second shifts in each role come from five practice
games. Each row uses the same player for both roles in separate
runs, with Switch in the opposite seat. There were no early
mismatches. Change in margin means the difference in own control
minus opposing control, compared with Switch in the same seat.

| Player starting on defence | Own control | Margin change | Moving control | Clean wins | Broad late stops | Full moves | Reversals | Goals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Switch | 23.88 s | 0 | 15.81 s | 5 | 4 | 3 | 103 | 0–1 |
| Update 320 | 16.87 s | −5.84 s | 13.75 s | 3 | 2 | 2 | 93 | 1–2 |
| Contrast 272 | 22.06 s | +4.08 s | 14.77 s | 5 | 3 | 4 | 93 | 0–1 |
| Rejoin 272 | 18.95 s | −3.96 s | 14.40 s | 3 | 3 | 2 | 103 | 1–1 |

| Player starting with it | Own control | Margin change | Moving control | Escapes | Clean wins | Full moves | Reversals | Goals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Switch | 129.91 s | 0 | 105.85 s | 19 | 3 | 48 | 31 | 1–0 |
| Update 320 | 128.86 s | +1.34 s | 107.27 s | 16 | 2 | 41 | 24 | 0–1 |
| Contrast 272 | 119.05 s | −12.78 s | 100.83 s | 17 | 4 | 49 | 47 | 2–0 |
| Rejoin 272 | 129.30 s | +1.54 s | 104.86 s | 18 | 4 | 47 | 28 | 3–0 |

None gained control margin across the two roles. The strongest
combined scoreline was Rejoin. It lost two of the five defensive
wins and just under two and a half seconds in combined margin.
No version qualified for full shifts. The earlier narrower estimates
on training actions did not predict gains across the two roles.
