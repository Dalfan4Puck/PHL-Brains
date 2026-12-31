# A carrier who can see a check coming

In the first seven-by-seven exercise the defender gained a little time and the carrier lost time, including after training against the defender's reply. A change of line selected when the sticks are already within reach may be too late. Start reading pressure before the check. Use games of experienced human players to ask how the approach of a single rival changes that choice.

**Prediction before collection.** A player that can see where the challenge is coming from will predict human turns several decisions ahead more accurately than the same model with the rival hidden. Count this separately for the carrier and the checker. Pay particular attention to turning *away from the current turn*, and keep goals and boards visible in both versions. Train and check on separate games within G001–040, leaving out multiples of eight and using multiples of seven only for diagnostics. A press in 5v5 can mean covering a pass. Use it as a teaching example, then measure whether it helps in 1v1.

**On the ice.** First change a carrier under pressure while facing a frozen learned defender. The prediction is more escapes over the whole shift with both skaters active. The [escape measure](COUNTER.md) requires moving out with control. Also report moving control under pressure, clean losses, first touches, exposures to a breakaway after a loss, speed, full moves, reversals, releases, goals in both directions and sustained pushes. Next change just the defender. Ask for more clean recoveries, with possession margin, clears after falling behind, time beaten and goals conceded alongside. Do not use a practice win to declare that both players are better. No training on the development starts.

The ordinary sensors, both the human example and the live model, see the rival three observations late. Rebuild a short history in the body's own coordinates, mirror to one stick hand and show both skating velocities and blades. Supply the nearest board, the direction of both goals and the current turn. The replay records strafe, drive, sprint, pivot and brake. It does not supply a future control on the ice. In practice, estimate two distributions from the same state. Compare the change in the odds of turning when the rival appears with the unconditional tendency to turn, so that a passive habit or a straight skate in open ice does not get counted as a reaction to pressure.

**First check.** Of the 365,599 situations in 35 games, 311,953 in 30 games went into fitting. Look at each human direction 5, 8 and 11 decisions ahead on the 53,646 remaining frames. In defense the visible rival raised accuracy from 63.78% to 65.03% overall and from 41.19% to 43.04% when the human changed direction. On attack accuracy went up from 58.80% to 59.66% overall and from 39.78% to 40.64% on changes. On those changes the log loss got **worse** from 1.234 to 1.246. Keep that version on defense only.

**Second prediction.** Oversampling changes in direction in the loss should stop the forecast becoming so confident about maintaining the current turn. Use a single preselected 1.65 multiplier for a change, no use of the held labels to select the final training step. Keep the prior diagnostic. This is repeated measurement of five practice games. Confirm any apparent benefit on the ice.

## What changed on the ice

Increasing the weight on direction changes gave the second model
46.86% accuracy on changes by a defender with the opponent visible,
against 45.54% hidden. With the puck those numbers were 44.98%
and 45.16%. Keep both forecasts on defence only. Use the difference
in the predicted direction of a human skater with and without an
opponent visible. Change a single lateral key when that rival explains
a sustained preference. Leave the rest of the player alone.

In the 246 nine-second development shifts with two active goalies,
the starting defender's clean takeaways increased from **34 to 37**
against Switch. Fifteen new ones, twelve lost. That is +1.22 percentage
points, with a 95% game bootstrap interval of −2.44 to +4.88. There
is no reliable takeaway gain yet. The score stayed **1–4**, with three
different goals avoided and three new ones conceded.

| Starting defender | Switch | Human turns |
| --- | ---: | ---: |
| Disrupted a carry | 107 | 108 |
| Held after a check | 34 | 37 |
| Emergency recoveries or clears | 23 | 22 |
| Fast rush time conceded near goal | 270.69 s | 270.29 s |
| Own control | 447.77 s | 463.63 s |
| Opposing control | 850.35 s | 845.18 s |
| Skating with control outside long pushes | 297.81 s | 314.28 s |
| Escapes with control | 47 | 60 |
| Full moves / rapid reversals | 91 / 684 | 91 / 638 |
| Shots on target | 0 | 0 |

Escapes were a secondary outcome. Some come from reaching
the next carry in a better position. The new decision is inactive
when the skater reads a clear hold of its own. Omitting three pairs
with early disagreement or substituting both new runs of those pairs
gives the same +3 takeaways and +13 escapes. Two remain unmatched
on repeat, 0029-blue and 0065-blue. The margin gain falls from 21.03
to 21.00 seconds in both sensitivity checks.

In 0004-red the check at 4.45 s is on the backhand and gets the puck
for 0.28 s. Red takes it back. Blue comes in on the forehand at 5.14
and controls for 2.23 s. In 0104-blue Red's original challenge gets both
sticks on the puck at 0.85. On the changed line the blade is 28 cm up
and Red gets just four ticks on the first recovery. These are selected
examples.

```sh
python -m research.duel.separation arrays sides53.npz
python -m research.duel.cuts sides53.npz redirect53.npz redirect53.json --device cuda
python -m research.duel.cuts sides53.npz redirect54.npz redirect54.json --device cuda --changes 1.65
python -m research.duel.steering switch22.npz mark55.npz --check redirect53.npz redirect54.npz
python -m research.duel.run exchange.npz exchange NIGHT3.npz renewal-6.npz exchangeN --both --defender mark55.npz --carrier switch22.npz --seconds 9
python -m research.duel.sensitivity local/raw local/recount local/raw/coldhumancheck121 local/turn-repeats --exchange --only humancheck
```
