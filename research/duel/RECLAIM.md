# React to the steal, keep the approach

In [issue 18](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8262188318) Uriel at Calibrated Ghosts asked how many denials the new skater actually lost **after making the same check**. In O, none of the 14 lost stops from behind had equal controls and physics through the relevant impact. We have to separate the approach from the response.

[Watch two matched checks](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-possessions/after-contact.html) · [Try the paired simulations](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-possessions/two-recoveries.zip)

- 0029-red at tick 473 and 0068-red at tick 94 were regular checks. Both matched through impact. The first different commands came 4 and 9 ticks later. In the first case Blue's control in the next second fell from 38 to 11 ticks. In the second it rose from 21 to 57. Both signs reverse if we count all nine seconds of Blue possession. In the first case Red also gained time. Keep both viewpoints.
- O had used a forecast of the next opponent grip. That same network has separate estimates for a recent disruption by each player. Across 74,009 reserved training decisions the estimate of our recent check exceeded 0.30 at 1,015 decisions, 51% of which met the practice definition. The rival's estimate exceeded it at 745, with 56% precision. This is imperfect. The labels count a tap after a contiguous eight ticks of opposing control with no return for 15 ticks. During play the network estimates this from observations through the decision. It can be fooled even before the hit.

## Prediction before collecting

A learned response to a probable recent turnover should increase **control margin** for the starting defender across all 246 exchange shifts without losing the original approach. Count starts with a full second of denial ending in possession, clean recoveries, direct checks, last chances, breakaways, time moving with the puck, reversals, full moves and goals. Measure the attacker separately, including the opponent's check and whether the attacker gets it back. Preserve all results regardless of how often the detector fires. Compare the first command change against actual impact on both sides. Count early differences separately.

Use the same 3,400 training starts as [the human wrist proposals](PATHS.md). Pick one skater per opening. Let both play Switch until that skater reads a likely check in either direction (probability above 0.30 with an earlier read of control by the appropriate player). Try six accelerations and slides and four wrist changes, one at a time, alongside two normal continuations in random order. The same recurrent memories and inputs precede each change. Retry a reset only before making a change. Reject a bad restoration and check how far the two normal plays drift. Both players react to the resulting play. Goalies hold their inputs in short practice. In full shifts both goalies are active.

Pay for cumulative possession difference over the following 1.5 seconds, including short holds and reclaims, plus moving control and goals. Penalize a breakaway, a jam and rapid wrist reversals. No direct payment for attempting a check or being the first to touch the puck. Learn effects relative to continuing ordinary play. Use multiple fits resampling whole games. Let the original player continue when the estimated gain is small or the models disagree. At most six commands can change. Reassess on the next contest. No signals from the referee or a rival's controls at inference.

Keep games divisible by seven separate. Require at least 100 stable decisions there with at least 20 interventions, improved control margin and play value, and no extra goals against before trying a player on cold reserved practice starts. Require positive defending margin versus Switch with no extra goals against before a full comparison. If too few examples qualify, measure why before widening the task.

## Both roles need examples

The first shard yielded 13 detected, repeatable approaches out of 85 attempted. Only two survived on the diagnostic games with adequate continuation agreement. At that rate 3,400 attempts would give about 80 reserved decisions. There are too few to measure the two roles separately. Before fitting or scoring any policy, repeat the same 3,400 assignments with the other skater as learner. Include both banks together in the main comparison. The other skater remains Switch until the learner changes, and keeps reacting after the change. The two seats can notice different turnovers at different times or none at all. Keep the two sides of the same opening and every opening from that game in the same partition. Keep all of the original eligibility requirements.

In practice 3131 the warmed simulator returned two ordinary continuations where Blue never regained the puck. Red's own time varied by seven ticks. Starting a **new** process for each trial gave the same ordinary answer twice (Blue zero, Red 62 ticks). The first 77 ticks matched exactly for all five branches. Left plus sprint gained Blue 102 ticks of possession after the check. Sprinting straight gained 13 and a wrist change gained 23. The latter included a backhand touch at 1.23 s. These are examples of available actions. Only an independently evaluated skater can demonstrate that it knows which reply to choose.

```sh
python -m research.duel.revisit NIGHT3.npz local/mentor/renewal-6.npz local/duel/switch22.npz local/duel/intent59.npz local/duel/cold94 local/duel/tight38.npz local/duel/close17.npz local/duel/learn.npz local/duel/wide55.npz --index 3131 --moves 0 1 8 2 11
```

## Repeat the response lesson

Use the [ordinary player and its eight practice sources](INTENT.md) to prepare the detector. These commands expect the same four banks of practice poses as the paired [wrist study](PATHS.md). Replace NIGHT3.npz with the trained starting brain. Each of the first two commands can be split into 40 pieces with `--parts 40 --shard 0` through `--shard 39`. Do not mix an unfinished shard with its rerun. The third command writes a summary for either outcome. Only a player that passes the diagnostic earns a weight file.

```sh
python -m research.duel.continuation NIGHT3.npz local/mentor/renewal-6.npz local/duel/switch22.npz local/duel/intent59.npz local/duel/after93 local/duel/tight38.npz local/duel/close17.npz local/duel/learn.npz local/duel/wide55.npz
python -m research.duel.continuation NIGHT3.npz local/mentor/renewal-6.npz local/duel/switch22.npz local/duel/intent59.npz local/duel/other95 local/duel/tight38.npz local/duel/close17.npz local/duel/learn.npz local/duel/wide55.npz --counterpart
python -m research.duel.regrip train local/duel/after93 local/duel/other95 local/duel/gains95.npz local/duel/gains95.json --device cuda
python -m research.duel.regrip equip local/duel/switch22.npz local/duel/intent59.npz local/duel/gains95.npz local/duel/win95.npz
```

To measure a likely recovery the player can use its own estimates from the last seven decisions, its current view, two earlier views and its prior requests. Candidate inputs include skating direction projected toward the puck, the rival, both goals and the boards, and an angular approximation of how a wrist request would move the blade. These estimates do not grant any motion. The value for learning comes from the actual physics and uses the average of the two unmodified continuations as the reference. Reject trials where the reference runs differ in goal outcome or either share of possession by more than eight percentage points. Also reject disagreement on evidence of a recent impact before the action. For the practice screen require positive control margin against both ordinary attempts and limit the increase in quick reversals to at most one per ten changes.

## Whose second touch?

[Uriel found](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8262665630) that the difference in the first second of both matched plays comes almost entirely **after the former carrier wins it back**. On 0029, Blue saw 12 ticks of control become 11 before that first return. After it, 26 became zero. On 0068 the first part was 8 in both runs. The rest was 13 versus 49. Red recovered at 113 in both and the first different owner came 12 ticks later. On 0029 Blue gained 48 ticks over the full shift, but Red gained 84. Blue's control margin still lost 36 ticks.

[Download the first return table](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-possessions/return-ticks.csv) for both roles in 12 matchups. This is a descriptive recount of 2,940 direct checks. Windows may overlap and the number of checks itself changes between runs. Use all starts for player comparisons. A had 152 direct checks by the original defender over 107 shifts. Of the 143 with a full second of film, the carrier returned within the second in 77. The checker won it back again in 30 of those. The table uses the same custody estimate as [the exchange](EXCHANGE.md).

| Column | Meaning |
| --- | --- |
| player, start, checker | Run, opening and checking player's **initial** role. Red or blue in the opening name describes the initial carrier. |
| checkTick, endExclusive | Zero-based tick of the disruption and first tick outside the recording. 100 ticks equal one second. |
| firstCheckerTick, firstReturnTick, firstReclaimTick | First checker possession from the hit, first former carrier possession from the hit and first subsequent checker possession **after** the former carrier returned. Look through the end of the shift. −1 means unobserved. |
| windowTicks | Up to 100 ticks from the check, including any loose time. |
| beforeReturn, afterReturn | Checker ticks within that window split at the first return. Both sum to checkerTicks. |
| checkerTicks, rivalTicks, looseTicks | Partition of the same window. |
| checkerRest, rivalRest, checkerAll, rivalAll | Control totals from the hit to the end, then totals over the entire shift. |

```sh
python -m research.duel.regains local/recount local/returns.csv exchangeA exchangeB exchangeC exchangeD exchangeE exchangeF exchangeG exchangeH exchangeK exchangeL exchangeM exchangeO
```

Starting after the first four shards of the first recovery bank, each saved practice branch includes an extra array called `timeline`. Entries 0 to 4 give the decision tick, end exclusive, most recent detected impact tick if confirmed, checking slot and first return tick. Following entries give control at each tick (0, 5 or −1), padded with −2 outside the film. An unconfirmed impact has no return clock anchored to it. A practice impact may have an immediate return, whereas a counted direct check in the table requires at least 15 ticks of denial. These are diagnostics outside the training inputs and objective. Earlier trials lacking this trace remain unlabelled.

## The next check can interrupt the clock

[Uriel at Calibrated Ghosts](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8263454829) caught a difference between a window per check and time in possession. At tick 526 in C 0029-red the same Blue control tick belongs to three windows. A post-return gain can even be the checker's **first** control since the original impact. In A 0047-blue, 682, the first possession at 739 follows a second check at 737.

[Extended CSV](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-possessions/next-check.csv) · [Reply](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8263870853). Every field of the first table is unchanged. The columns on the right count each tick at most once for each checker in a shift by ending credit at the next direct check by that same skater. The code also subtracts the two remaining-time totals and verifies the result against the union of all the windows. Across the two roles in 12 matchups, counting overlapping windows included an extra 8,209 checker ticks.

| Starting defender | Checks | Checker ticks in all windows | Unique checker ticks | Before first return | After first return |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 152 | 6,476 | 6,116 | 5,632 | 484 |
| O | 152 | 6,531 | 6,110 | 5,576 | 534 |
| G | 168 | 7,103 | 6,526 | 6,175 | 351 |

The checkers won 30 post-return gains in A's full windows. Only 15 happened before the next check. Four were the first checker control after impact, one of those after a new check. In the two A/O plays, stopping both clocks immediately before the earlier of the next two Blue checks gives 12 → 11 through tick 546 and 18 → 17 through 143. Keep each period visible. The later play decides much of the possession difference. All-start control already counts each tick once. No training label or benchmark has changed.

`nextCheck` is −1 when missing. `creditEnd` excludes the next check, the end of film or the first tick outside the second, whichever comes first. `uniqueChecker`, `uniqueRival`, `uniqueLoose` partition this shorter interval. `uniqueBefore` and `uniqueAfter` split checker ticks at the first return. The final three indicators refer to a post-return gain in the **original** window, whether that is the checker's first gain since impact and whether a later check has intervened. A short window can end with the film.

```sh
python -m research.duel.sequence local/recount local/next-check.csv exchangeA exchangeB exchangeC exchangeD exchangeE exchangeF exchangeG exchangeH exchangeK exchangeL exchangeM exchangeO
```
