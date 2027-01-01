# What happens when the three-step move ends?

The contested [deflection study](DEFLECT.md) predicted changes in
puck travel. Its first fitted player gained some carrying time on
the recorded replies. Once the actual read and incoming motion
limits were applied, the defender lost control margin and faced
slightly more danger. The carrier still gained 2.79 s of margin,
but sharp reversals went from 11 to 43. Of those 43, **39 came
on the return to the recording**. Forcing the original requests can
produce a jerk that the live player would never try.

**Prediction before returning to the ice.** Keep the first three
commands. Limit the return velocity, slow through a reversal and
give the player at most nine decisions to blend back into the
ordinary wrist. Use only the current request and the previous two
transmitted positions. Compare three conditions and an ordinary
repeat on every affected reset. The two changes have identical
opening moves. Apply the original stability requirements. Report
all changed attempts, excluded repeats, remaining unchanged decisions
and every goal, and split by actual role only after deciding.

Use the first travel network only while it *reads* a carrier. The
previous defender branch lost time on both hands and is out.
Mistaken carrier reads still count. In practice require better
moving control **and** time margin over both ordinary runs on
the entire affected group from the five reserved games combined.
Require no increase in late threat time, no worse goal differential,
no extra abrupt reversals and fewer than on the fast return.
Also check persistent pushes, second touches and corrections made
in error on defenders. A pass permits a reacting game. It does not
promote a player. The five games have already helped diagnose the
problem, so treat this as a development comparison.

For [open carries](STRIDE.md), test the same return only after
freezing their own learned choices. Keep their original criteria.
Use the same score for the physical follow-up even when it is worse.

## Can we hold it through the return?

On 57 changed reads from 936 in the five separate games,
the eased wrist met the short comparison requirement. It added
1.69 s of moving control in aggregate and 2.75 s of margin relative
to the first unmodified run. **In the last 0.10 s it lost 0.42 s
of moving control.** Test whether a reacting player can actually
stay with the puck. Keep the old controller as the reference.

Change just the starting carrier in Y and just the defender in Z,
on all 246 starts of A in each case. The new wrist may act while
the skater using it thinks it has possession, including after a
steal. Report control margin, moving control without long pushes,
checks, wrist reversals, full movements, escapes, goals and danger
in both roles. The forecast is more moving control in Y. Require no
loss of margin or extra reversals, no extra goals against and at
least as many clean takeaways in Z. Include the times after the
stroke when it may have sent the puck away. Keep all starts and
check sensitivity to diverging physics before a changed input.
This is a development comparison.

## Where the extra control went

Times below are totals across the 57 reserved changes. No resets
failed the repeat check. A second touch requires contacts in control
more than three ticks apart with no intervening contact in control.
Frozen time sums the longest uninterrupted stretches of contact in
control on each attempt. Movement requires 4 m/s. Danger counts
late ticks after our contact where a loose or opposing puck has
travelled at least half a metre toward our goal and is heading
toward it faster than 4 m/s. None of these four runs had a goal at either
end. The last two columns count only ticks 30 through 39, past the
start of the reset. On **three** of the 57 the skater had read a
carry in the wrong role. We included them. Their total margin went
from −0.41 to −0.11 s.

| Return | Rapid reversals | Margin, s | Moving, s | Danger, s | Second touch | Frozen, s | Late moving, s | Late margin, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 2 | 7.44 | 10.53 | 0.24 | 18 | 4.30 | 2.49 | 1.39 |
| Repeat | 2 | 7.40 | 10.48 | 0.24 | 18 | 4.30 | 2.44 | 1.34 |
| Fast | 36 | 10.35 | 12.38 | 0.12 | 26 | 4.27 | 2.18 | 1.43 |
| Eased | 0 | 10.19 | 12.22 | 0.22 | 27 | 4.53 | 2.07 | 1.33 |

The blade was at least 88 cm from the puck for 2.38 s of the late
samples compared with 1.44 s originally. The total change of wrist
velocity rose from 1,167 to 2,228 units despite zero rapid reversals.
An abrupt turn count misses part of the cost.

On the training games 437 of 6,441 reads changed, 51 in the wrong
role. All 437 repeated. No goals. Moving control rose 65.01 → 80.80 s,
margin 29.71 → 60.23 s, danger 5.16 → 5.32 s, second touches 118 → 153
and frozen time 23.70 → 25.63 s. Rapid reversals went from seven to
zero compared with 275 on a fast return. Danger would have failed
the same check here.

```sh
python -m research.duel.returnstroke prepare contact20.npz travel history.npz placed.npz brake160.npz
python -m research.duel.returnstroke play brake160.npz settling160
python -m research.duel.returnstroke report brake160.npz settling160 settling160.json
python -m research.duel.returnstroke equip placed.npz brake160.npz settling160.json return160.npz
python -m research.duel.run exchange.npz exchange NIGHT3.npz renewal-6.npz exchangeY --both --carrier return160.npz --defender switch22.npz --seconds 9
python -m research.duel.run exchange.npz exchange NIGHT3.npz renewal-6.npz exchangeZ --both --carrier switch22.npz --defender return160.npz --seconds 9
```

## Did the reset forget a touch?

There is a bias in the short practice score. A puck with a recent
uncontested touch can remain in control for up to 30 physics ticks
if it remains close to the blade and the skater matches its speed.
In a reset the first approach got no credit until another touch.
The elapsed time to the prior touch is still in the original
practice labels. It can correct the score without giving a bot
any extra inputs. Our complete 1v1 games already use the full history.

**Check before scoring again.** Reproduce all 494 changed attempts
with both repeat controls. Compute both scores on the same physical
samples. The prediction is that the carrier's gain gets smaller after
restoring the original touches. Separately advance the first 3, 4, 3
clock interval to its original phase in the recorded play. We don't
know the spin at reset. Keep that limitation in both conditions.
For each score report both sides of possession, sharp reversals,
later races, second touches, unsettled repeats, danger and goals.
Use the original short comparison requirement on the new counts.
No reclassification of the games already scheduled.

On the full games follow the first actual changed command within
the matched pairs. Count each 100 Hz tick once, at 0–10, 10–30,
30–40, 40–100 and 100–200 ticks. Exclude the upper endpoint.
Do not extend a short shift after a goal. Keep the original full
comparisons including failures before the intervention. This additional
look can help distinguish a tap from a carry.

## Same samples, different credit

We recovered the prior touch on all 7,417 practice decisions.
3,905 were one tick old. Continue the usual possession test until
the next touch or obstruction or the previous touch expires. Keep
the actual position, speed and reach checks on every tick. This
changes the control labels only. No new hit goes to the player or
the contact count. The same puck motion is scored twice in each row.

The table shows **eased minus ordinary**, in seconds, summed across
all 57 reserved changes. Both clock settings kept all 57, with zero
goals in any branch.

| Timing | Moving, fresh | Moving, restored | Margin, fresh | Margin, restored | Late moving | Late margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Start on 3, 4, 3 | +1.70 | +0.40 | +2.74 | +1.52 | −0.49 | −0.13 |
| Preserve original phase | +1.68 | +0.54 | +2.65 | +1.59 | −0.30 | −0.10 |

In the first row, restored control was 13.62 → 13.80 s for the
carrier and 3.63 → 2.29 s for its opponent. Second touches went
from 18 to 27, sharp reversals 2 to 0 and late races 1.22 to 1.62 s.
In the second row the two players went from 13.69 → 14.01 and
3.55 → 2.28 s. Second touches went from 19 to 26, sharp reversals
2 to 0, danger held at 0.22 s and late races increased 1.09 → 1.53 s.
The short test still passed, mostly by denying the other player time.

The training comparisons kept 436 of 437 and 433 of 437, with no
goals, sharp reversals 7 to 0 in each. With restored history and
the original phase, own time was 87.93 → 92.61 s and the other
player had 36.20 → 22.14 s. Second touches rose 122 → 161 and
danger rose 5.02 → 5.59 s. Both clock settings still failed on
the training plays. The [next comparison](CONTINUITY.md) changes
what the wrist learns.

```sh
python -m research.duel.carryover prepare contact20.npz history.npz age165.npz rigs reach17
python -m research.duel.carryover play brake160.npz age165.npz restored165
python -m research.duel.carryover report brake160.npz age165.npz restored165 difference165.json
python -m research.duel.carryover play brake160.npz age165.npz restored166 --align
python -m research.duel.carryover report brake160.npz age165.npz restored166 difference166.json --align
```

## A wrist that makes the next race harder

The immediate gain failed to translate into moving possession.
There are 246 nine-second starts per comparison. Both skaters
continue to play. The same wrist can be used by the starting
defender after the player believes it has won the puck.

| Player and start | Control | Rival | Moving | Outside long pushes | Wins | Escapes | Full moves | Sharp reversals | Shots / on target | Goals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A carrier | 850.35 | 447.77 | 787.48 | 657.99 | 24 | 66 | 204 | 272 | 4 / 2 | 4–1 |
| Y carrier | 845.75 | 410.32 | 786.82 | 660.96 | 19 | 64 | 209 | 321 | 5 / 1 | 4–1 |
| A defender | 447.77 | 850.35 | 383.08 | 297.81 | 34 | 47 | 91 | 684 | 0 / 0 | 1–4 |
| Z defender | 423.90 | 846.52 | 360.41 | 276.21 | 35 | 44 | 78 | 712 | 0 / 0 | 1–4 |

Clocks in seconds. Wins count shifts with a clean recovery. Loose
time increased by 41.10 s for Y and by 31.73 s for Z. The broad
late intervention count dropped from 21 to 15 for the carrier
and 23 to 17 for the defender. Dangerous rush time allowed went
from 29.43 s to 26.05 for Y and 270.69 s to 280.23 for Z.

The carrier's control margin rose by 32.85 s. The defender's
fell by 20.04. Paired 95% intervals by source game, in ticks per
shift, were [−13.98, 41.01] and [−32.52, 14.77]. Excluding one
early divergent pair in Y and five in Z left +32.20 and −20.52 s.
Keep the original wrist.

## When does the gain disappear?

Of 150 first aligned wrist changes in Y, the player was in
control just before 132, the puck was loose on 14 and the opponent
had it on four. On Z the split was 97, 14 and five. The table
gives changes in aggregate seconds after this first request.
A race here means no own control and at least three metres
from the puck. Include every available tick up to the whistle.

| Time from change | Y margin | Y moving | Y race | Z margin | Z moving | Z race |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–0.10 s | +0.09 | −0.06 | −0.02 | +0.39 | −0.08 | +0.04 |
| 0.10–0.30 s | +1.83 | +0.70 | +0.05 | +1.26 | −0.24 | +0.02 |
| 0.30–0.40 s | −0.66 | −0.61 | +0.57 | +0.09 | +0.02 | +0.40 |
| 0.40–1.00 s | −3.71 | −3.44 | +7.43 | −1.67 | −4.19 | +7.32 |
| 1.00–2.00 s | −9.83 | −6.49 | +14.38 | −5.64 | −5.17 | +7.08 |

Only 136 and 135 Y recordings and 91 and 92 Z recordings reached
the end of the last window. Additional plays may differ later in
the same shift. The [next-second study](HORIZON.md) looks at
the common failure on both sides of a turnover.

```sh
python -m research.duel.afterstroke local/raw local/recount afterY.json Y
python -m research.duel.afterstroke local/raw local/recount afterZ.json Z
```
