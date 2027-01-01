# Keep the next touch in stride

The [loose-play audit](LOOSE.md) found extended races even after
a quarter-second of control and several metres from pressure. A stick
move which works in a tie can spoil an open carry. After a takeaway,
a skater needs both skills in the same shift.

**Prediction before collection.** The puck can be too fast, too
slow or going across the body as we turn. A wrist trained on changes
to puck travel and who can reach it at skating speed should retain
more moving control than the same wrist without this decision.
Require better moving control and control margin, no more time with
the puck out of reach, no extra abrupt wrist reversals and no worse
goal differential on the practice comparison, against both repeats.
Also report pushes and the actual change in repeated contacts. A
repeated shove buys little if the other player gets the puck.

Use the two paired practice libraries from [the contested-contact
lesson](DEFLECT.md), with the same separation by game. Select up to
six moments per seat and start, at least 0.10 s apart, with the
ordinary player's estimate of a carry at skating speed, low puck,
an estimated two metres free of the opposing stick and room from
either net. Take decisions on the ordinary 3, 4, 3 physics clock.
Use no possession labels to select them. Include bad reads. Draw
from games 1 through 40 excluding multiples of eight, with multiples
of seven reserved for practice checks. Use the original wrist twice
and the same 15 alternatives in random order. Preserve both players'
skating and the other wrist for 0.4 s. Track separation, relative
velocity and blade contact. Score the last 0.10 s of control after
any contact from before reset would have expired. All alternatives
start with the same unknown spin. Measure repeat noise first.

Predict changes from ordinary play on both axes. Only permit
motions compatible with the incoming wrist speed. Include the
return to the recorded request when checking reversals. Leave the
original action available at every opportunity. The ordinary player
continues to control close pressure, uncovered pucks, shot attempts
near the net and emergencies without the puck. No exchange outcomes
or replay identifiers enter the player.

If the practice rule passes, use a reacting opponent with both
goalies on the full exchange schedule, separately changing each
starting seat. Include every shift. Compare possession margin,
moving time in control, clean recoveries, loose time, total races,
escapes, full stickhandling moves, forwards progress, shots,
goals for and against and wrist reversals. In particular, check
the first second after winning the puck back. Short wrist resets
alone do not show whether the skater can do that.

## First wrist choices

**Open carries.** The unchanged repeats agreed closely on 3,670
of 3,672 starts. The held comparison contains 511 of those starts,
of which one had the wrong possession read. The five-network model
reduced mean error on the puck's change of position at 100 ms
from 10.00 to 3.84 cm and at 200 ms from 26.08 to 11.76 cm against
the first ordinary repeat. It changed 51 decisions. Fifteen gained
control margin at the end of the test, four lost margin and the
other 32 had the same margin.

| Across the 511 starts | Ordinary | Changed wrist | Ordinary again |
| --- | ---: | ---: | ---: |
| Moving with control, final tenth | 35.23 s | 35.84 s | 35.23 s |
| Control margin, final tenth | 34.53 s | 35.29 s | 34.53 s |
| Far from the blade, final tenth | 9.07 s | 8.98 s | 9.07 s |
| At least 3 m away without control, final tenth | 7.56 s | 7.40 s | 7.56 s |
| Relative speed at least 8 m/s without control, final tenth | 0.96 s | 1.06 s | 0.96 s |
| Another touch after a gap | 205 | 215 | 205 |
| Sharp pitch or yaw reversal | 9 | 31 | 9 |
| Goals for and against | 0–0 | 0–0 | 0–0 |

The immediate return fails on reversals. See [how we slow the return](FOLLOW.md).
Run that comparison on the same 390 changed practice positions,
including all 51 from the five separate games.

```sh
python -m research.duel.glidefit free159.npz glide159 history159.npz response29.npz stride164.json stride164.npz brake164.npz --device cuda
python -m research.duel.returnstroke play brake164.npz settling164
python -m research.duel.returnstroke report brake164.npz settling164 settling164.json
```

## Slower return on the ice

Replaying the selected changes on the physics host kept all 51
reserved decisions and all 339 other decisions. At the end of
the 51 held examples the ordinary wrist had 3.07 s of moving
control and 2.92 s of margin across 5.10 s of play. Easing back
from the same choices gave 3.60 and 3.54 s. The number of
separate touches rose from 12 to 21. Here a separate touch
means the skater controlled the puck on two contacts separated
by more than three ticks. No goals in any version.

The first forced return added 22 sharp reversals. Easing the
movement took that count back to zero. Early control time can
still be affected by the [reset](CONTINUITY.md). The sum of the longest
unbroken blade contacts with control rose from 4.30 to 4.91 s,
and samples at high relative speed without control in the final
tenth rose from 10 to 20. The total change in wrist velocity
also rose. Verify this on complete, reacting shifts before
judging the wrist or using it in a game.

```sh
python -m research.duel.returnstroke equip stride164.npz brake164.npz settling164.json open164.npz --base switch22.npz --motion response29.npz
python -m research.duel.run exchange.npz exchange NIGHT3.npz renewal-6.npz exchangeAD --both --defender switch22.npz --carrier open164.npz --seconds 9
python -m research.duel.run exchange.npz exchange NIGHT3.npz renewal-6.npz exchangeAE --both --defender open164.npz --carrier switch22.npz --seconds 9
```

## What happened after the first change in attack

With the new carrier in AD, 127 paired shifts first changed
a wrist command with an existing hold. Another 115 did not change
a command and four diverged early. Use only the 127 for the timing
check. Over the first 0.40 s after changing the request, the carrier
lost 4.35 s of control, 3.24 s between 0.10 and 0.30 s. The
entire loss went to loose pucks. The opponent gained no time in
control during this window. At 1 to 2 s the new skater spent an
additional 10.29 s racing from at least 3 m away without the puck.

On **all 246** shifts, the new player had 220 full moves instead
of 204 and 269 sharp reversals instead of 272. The control margin
improved 17.90 s, 17.21 s without early differences. The interval
across games was −0.288 to +0.426 seconds per shift. Own control
fell 6.78 s, moving control fell 4.97 s, and moving control outside
long pushes increased 9.10 s. Loose time rose 29.98 s. The carrier
went from two shots on target in four attempts to one in six.
Both scored 4–1. The margin changed mostly because the **opponent**
lost 24.68 s of possession. This is a poor reason to teach the
next carrier to make that same change.

```sh
python -m research.duel.afterstroke local/raw local/recount afterAD.json AD
```

## Do quieter recoveries work against a different carrier?

Use all four combinations of Switch, the new stride on attack and
the [Window](CALM.md) change in defence. Each column covers 246
shifts. The table follows the initial defender after turnovers too.

| Metric | A | AC | AD | AG |
| --- | ---: | ---: | ---: | ---: |
| Initial carrier | Switch | Switch | Stride | Stride |
| Initial defender | Switch | Window | Switch | Window |
| Own control | 447.77 s | 455.88 s | 423.09 s | 438.15 s |
| Opponent control | 850.35 s | 866.52 s | 843.57 s | 842.20 s |
| Moving control | 383.08 s | 383.91 s | 357.93 s | 366.54 s |
| Moving outside long pushes | 297.81 s | 307.44 s | 278.44 s | 290.47 s |
| Clean takeaways | 34 | 31 | 32 | 29 |
| Late win / clear / delay | 14 / 2 / 7 | 12 / 1 / 4 | 12 / 4 / 8 | 12 / 3 / 5 |
| Danger allowed | 270.69 s | 273.44 s | 278.64 s | 269.64 s |
| Sharp reversals | 684 | 136 | 760 | 144 |
| Goals for and against | 1–4 | 0–5 | 1–4 | 0–4 |

The defensive change gained 16.43 s of control margin against
Stride and lost 8.06 s against Switch. The difference between
those effects is +0.100 s per shift with a paired interval from
−0.169 to +0.354 s. Remove all five early differences and both
effects become positive, +28.99 and +5.19 s. Removing instead
the games used to pick the first clips leaves 168 starts with
+21.54 and +11.56 s. The calmer defender lost **three clean
takeaways against each opponent**. Keep studying this tradeoff.
In the full draw 78 starts changed inputs on every comparison
without an earlier discrepancy.

```sh
python -m research.duel.crossover local/recount recovery217.json --mode recovery
python -m research.duel.crossfilm local/recount local feet-and-blade.html --mode recovery
```

## If the new carrier starts by defending

In AE, switch only the starting defender to Stride. All 53 first
changes with aligned approaches came after the player already had
control. Three starts differed early and 190 had no command change.
The following measurements are across all 246 shifts.

| Starting defender | Switch | Stride |
| --- | ---: | ---: |
| Clean takeaways | 34 | 33 |
| Wins or clears from behind | 16 | 16 |
| One-second direct holds | 14 | 11 |
| Breakouts | 9 | 6 |
| Full stickhandling moves | 91 | 97 |
| Abrupt reversals | 684 | 689 |
| Own control | 447.77 s | 441.99 s |
| Opponent control | 850.35 s | 842.37 s |
| Loose time | 891.69 s | 908.32 s |
| Moving control | 383.08 s | 374.90 s |
| Moving outside pushes | 297.81 s | 301.59 s |
| Shots on target by defender | 0 | 0 |
| Goals for and against | 1–4 | 0–4 |

The +2.20 s in margin (+2.85 s on aligned starts) is again due to
the **opponent** losing more time. The 95% game interval for the
mean is −0.111 to +0.118 s per shift. In the first 0.40 s after
the change, Stride already lost 2.21 seconds of moving control.
From 1 to 2 s it gained 1.09 s of skating outside pushes but spent
2.78 s longer chasing at a distance. Do not adopt this wrist.

```sh
python -m research.duel.afterstroke local/raw local/recount afterAE.json AE
```
