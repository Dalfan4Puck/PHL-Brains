# Which approach can still reach the puck?

Two trained defenders have different strengths against Evade.
[Pursuit](EARLY.md) made 40 clean recoveries to the original 28
but lost over 53 seconds of control margin. The [turn forecast](INSIDE.md)
gained 44 seconds of margin while conceding four more goals.
On the clearest of its successes, the defender got the puck on
the backhand and crossed it three times. A fixed choice of player
before the shift misses the point. Can one player make that choice
as the carrier changes direction?

## Prediction before practice

Learn the gain of an approach on the **same** oncoming carrier
with the same player making the skating choice, wrist, perception
and starting history. Let the unchanged strategy continue if
there is little evidence for changing. Learn one choice on a
carrier that has learned to evade and one using the earlier Switch
carrier. Neither may identify the opponent from a filename, trial
number, future positions, actual possession or controller data.
Use just the player's own view and what its own neural policies
propose now. The labels use the subsequent play.

Predict that learning against Evade gains more control margin
against Evade than learning against the original skater. Test both
directions. The primary opponent for the new choice is Evade.
Require a positive margin change over the unmodified defender,
as much moving control outside pushes, at least as many direct
clean recoveries, emergency recoveries plus genuine clears,
no extra sharp wrist reversals and no more goals conceded.
Compare against **both** ordinary repeats. Require ten or more
interventions. Keep every comparison, including unchanged decisions.
If the practice check passes, test the whole nine-second draw
against both opponents with active goalies. A separate first change
and [play when beaten](INSIDE.md) matter more than a high count of pokes.

## The lesson

Take 72 starts per training game across the [pursuit](RACE.md),
[early carry](EARLY.md) and [timing](TIMING.md) sources. Draw
without the outcomes, at least 72 source ticks apart, from games
1–40 omitting multiples of eight. Keep all games divisible by
seven outside fitting including feature scaling. Use no new player
on development starts before the practice check.

Play until the first time either learned approach would actually
change the defensive inputs. Restore both histories to the exact
decision. On each fresh continuation allow the ordinary player,
the human turn forecast or Pursuit to skate for the next half second
or until a change of possession is expected. Let each reconsider
the opposing play every frame. The wrist remains active. Play
out 2.2 seconds after that decision or to a goal. Keep a second
unchanged attempt, randomize order, check every prefix and track
disagreement. Goalies hold their inputs during these short
interventions only.

The frozen holding rule within a comparison is the ordinary player's
choice unless the learned estimate after subtracting 0.55 times
the standard deviation of the neural predictions exceeds 0.018 s
of weighted benefit. Use eight fits, each resampling games, and
500 updates. Targets use the change from the mean of ordinary
repeats. Count own time minus rival time, prefer a moving carry,
charge for dangerous time and sharp reversals, and award extra
credit for a recovery or for sending the puck away safely after
the carrier is ahead. A goal against costs more than an entire
continuation. A mere delay from behind earns no clearance bonus.
Keep a row only when ordinary runs agree on the score and control
fractions for each skater agree within 0.08.

```sh
python -m research.duel.anglepractice starts race83.npz wide55.npz rush101.npz angles188.npz
python -m research.duel.anglepractice collect NIGHT3.npz renewal-6.npz switch22.npz mark55.npz route41.npz evade56.npz angles188.npz choice188 --parts 40 --shard 0
```

Repeat over all 40 shards, then in a separate directory with
`--ordinary` for the original opponent. The same openings and seeds
are used. If the two carriers disagree before the interventions
their histories need not match. The same defender choices must
always be compared on matching histories within each opponent.

## Try each defence against both attackers

For the evasive carrier, 1,175 of 2,520 starts had a decision
and a complete set of continuations. Of 815 that passed the
repeat check, 704 belonged to the fitting games and 111 to
the five reserved games. For Switch the counts were 1,186, 853,
728 and 125. Each comparison uses the same opportunities against
the indicated attacker. A choice sometimes issues the same input.

| Attacker | Defender's training opponent | Changes | Control margin s | Moving outside pushes s | Clean | Late wins plus clears | Reversals | GF / GA |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Evade | Original | — | −91.46 | 16.14 | 11 | 1 | 108 | 1 / 3 |
| Evade | Evade | 50 | −98.20 | 16.10 | 6 | 2 | 124 | 0 / 3 |
| Evade | Switch | 48 | −96.56 | 17.63 | 8 | 1 | 115 | 0 / 3 |
| Evade | Original repeat | — | −91.22 | 15.43 | 10 | 0 | 106 | 1 / 3 |
| Switch | Original | — | −109.06 | 17.11 | 10 | 1 | 111 | 1 / 3 |
| Switch | Evade | 60 | −97.59 | 23.30 | 7 | 1 | 123 | 1 / 4 |
| Switch | Switch | 54 | −106.93 | 18.87 | 6 | 1 | 111 | 1 / 3 |
| Switch | Original repeat | — | −109.98 | 16.51 | 7 | 2 | 111 | 1 / 3 |

The estimate from practising against Evade lost 1.64 s of margin
compared with the estimate from Switch when facing Evade. It
helped more against Switch, but conceded an extra goal there.
Both models made fewer clean recoveries against both attackers.
All the late stops in the table were recoveries. No separate
clears. Neither defence advances. Keep [Inside](INSIDE.md) and
its original pursuit available.

```sh
python -m research.duel.anglefit train choice188 straight188 choice188.json choice188.npz --device cuda
```
