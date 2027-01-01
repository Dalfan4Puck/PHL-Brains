# The last chance to get back

Against [Evade](SEPARATION.md), the defender using turns learned
from human skaters conceded three of the same goals and four more.
In all four new losses the defender was already behind at its first
changed command. The defending skater never touched the puck in
any of those shifts. None of the goals received credit as a shot.

On matching approaches, project the most recent visible position of
the other skater forward by 0.10 s at the visible velocity. Measure
the defender's deficit along the direction from that player to the
defended goal. Use the ordinary 65 cm definition of being beaten on
this estimate. The last two columns use the actual blade centre and
puck from the first changed request until the end, which can be
earlier when a goal is scored.

| Shift | First change | Estimated deficit | Closest blade before | Closest blade after |
| --- | ---: | ---: | ---: | ---: |
| 0046-blue | 4.33 s | 3.83 m | 0.36 m | 3.40 m |
| 0063-blue | 0.93 s | 1.53 m | 0.18 m | 1.34 m |
| 0100-red | 3.67 s | 5.85 m | 0.61 m | 2.33 m |
| 0117-red | 1.27 s | 5.73 m | 0.19 m | 2.80 m |

The same three openings other than 0100-red also became goals
against Switch. Do not count those as three more independent
examples. In that comparison three other goals disappeared.

| Opponent and first change | Shifts | Change in control margin | Moving control | Dangerous time allowed | Goals against |
| --- | ---: | ---: | ---: | ---: | ---: |
| Evade, behind | 72 | +25.46 s | −2.00 s | +6.35 s | +4 |
| Evade, level or ahead | 84 | +18.68 s | +10.15 s | −19.01 s | 0 |
| Switch, behind | 82 | +7.64 s | −5.16 s | +5.05 s | +2 |
| Switch, level or ahead | 74 | +13.36 s | +21.60 s | −5.45 s | −2 |

Against Evade, 88 shifts were unchanged and two diverged early.
Against Switch the counts were 87 and three. A first difference
groups the entire remaining shift, including changes of possession,
both skaters' reactions and the goaltenders. This is an explanation
to test, not an estimate of what would have happened with a different
choice. Late interventions helped in other plays.

## Prediction before testing Inside

Keep the same two neural forecasts and the same ordinary player.
At every decision allow the turn forecast to change a lateral key
only when the player estimates a deficit of 65 cm or less. When
beaten, leave the trained pursuit and wrist active. Forecasts keep
updating. The player can use the turn again after closing the gap.
This tests one limit on a trained model. No network has been refit.

Compare with the original defender on the full 246 shifts against
Evade (P to AH) and against Switch (A to AI). Expect more control
margin and at least as much moving control, at least as many clean
takeaways and late recoveries or clears, no more reversals or goals
against. Compare AH to U and AI to N separately to measure the
cost of declining the turns. Keep danger, interruptions, full moves,
goals both ways and the repeated neutral shifts. Report the four
known failures separately from results on other source games.
The draw informed this change. It remains a development check.

```sh
python -m research.duel.goalstep local/raw local/recount turns.json humancheck readturn
python -m research.duel.steering switch22.npz inside186.npz --check redirect53.npz redirect54.npz --inside
python -m research.duel.run exchange.npz exchange NIGHT3.npz renewal-6.npz exchangeAH --both --defender inside186.npz --carrier evade56.npz --seconds 9
python -m research.duel.run exchange.npz exchange NIGHT3.npz renewal-6.npz exchangeAI --both --defender inside186.npz --carrier switch22.npz --seconds 9
python -m research.duel.crossover local/recount coverage.json --mode coverage
```

## Which late checks actually worked?

Separate the old broad count (`lastResort`) before judging a
defender. A poke behind the attacker that keeps them off the puck
for 0.30 s can qualify when the puck is moving sideways or has
moved just 35 cm up ice. Score a recovery if we hold uninterrupted
control for at least half a second within the next second, before
the other skater gets it back. For a clear without recovery require
the puck to be at least as far from our net, moving away or stationary
along that line and more than 1.4 m from their blade at 0.30 s.
Everything else in the old count is a delay.

Use the best of those outcomes once per shift. In the final two
columns also require a full recorded second off the opposing
skater's stick after the contact. A clear is still a measurement of
the two skaters and puck. Always check the goals.

| Attacker | Defender | Broad | Recover | Clear | Delay | Recover, no return | Clear, no return |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Switch | Switch (A) | 23 | 14 | 2 | 7 | 11 | 2 |
| Switch | Human turns (N) | 22 | 14 | 0 | 8 | 11 | 0 |
| Switch | Pursuit (G) | 21 | 12 | 3 | 6 | 10 | 3 |
| Evade | Switch (P) | 17 | 9 | 1 | 7 | 7 | 1 |
| Evade | Human turns (U) | 24 | 12 | 0 | 12 | 9 | 0 |
| Evade | Pursuit (Q) | 27 | 14 | 4 | 9 | 11 | 4 |

One shift each in N and U and two in Q include a late play with
less than a full second left to watch. Do not extrapolate these.
The extra seven interventions in U over P translate into a gain of
one shift meeting the stronger requirement. Q has more success after
a late check but gives up considerable control [elsewhere](EARLY.md).

```sh
python -m research.duel.crossover local/recount anticipation.json --mode anticipation
python -m research.duel.crossover local/recount pursuit.json --mode pursuit
```

## Compare all four versions of a rush

The turn forecast played both the earlier carrier and Evade. The
film includes all 246 starts in each of the four matchups, with
seven selected examples to get started. Choosing a different
opponent keeps the same opening and clock. The scoreboard always
follows the **changed player**. The camera can follow either.

On the first play, 0008-blue, try pausing at 1.69 s with the
defender changing against Evade. On the right Red brakes and
pivots with the puck 26 cm from the blade. On the left Blue has
the puck and Red's blade is 1.90 m away. Try the same time against
Switch. Late wins and clears are separate counts over the full
schedule. Select both skills active to keep the 82 starts where
every paired comparison has a changed input and none has early
drift. This filter selects the action on those plays and is not
a new scoring test.

Use the [paired counts](crossover.py) for anticipation and prepare
a film cache named `filmexchangeA` for A, then likewise N, P and U.

```sh
python -m research.duel.film cache local/raw/exchangeA local/filmexchangeA --partial
python -m research.duel.crossfilm local/recount local four-matchups.html --mode anticipation
```

## Recovering at speed against Evade

Inside is the turn forecast with one change to its scope. It can
correct our skating while we can still meet a carrier head on.
If we estimate we have fallen behind, the learned chase keeps
the skates. The normal checking wrist can still act.

| On the same 246 starts | Switch P | Turn U | Inside AH |
| --- | ---: | ---: | ---: |
| Control time | 433.95 s | 452.98 s | 440.88 s |
| Opposing control | 849.15 s | 824.04 s | 816.74 s |
| Moving with the puck | 374.56 s | 383.54 s | 372.84 s |
| Of that, outside long pushes | 303.00 s | 311.15 s | 315.54 s |
| Danger allowed | 267.21 s | 254.55 s | 247.47 s |
| Direct interruptions | 99 | 104 | 106 |
| Clean half-second takeaways | 28 | 28 | 28 |
| Continuous second after a takeaway | 13 | 10 | 10 |
| [Skate two metres up ice](BREAKOUT.md) | 6 | 4 | 5 |
| Recovery from behind / separate clear | 9 / 1 | 12 / 0 | 13 / 1 |
| Of those, no return for one second | 7 / 1 | 9 / 0 | 9 / 1 |
| Full moves / sharp reversals | 88 / 715 | 91 / 680 | 100 / 712 |
| Goals for / against | 0 / 3 | 0 / 7 | 0 / 3 |

**A second effort.** In 0031-red Blue checks at 6.17, loses it and comes back
at 6.88 to take it away on the backhand. The four goals that
disappeared were much less clear-cut. In 0046-blue the carrier
keeps it through the horn. In 0100-red neither defender ever
controls it. In 0063-blue Red intervenes at 7.92 but has no
continuous half second. In 0117-red Blue gets the last 0.62 s.
All four are included in the film, along with the lost recovery
in 0015-blue. All eight selections match up to the first possible
change and have different commands.

Compared with Switch, Inside gained 39.34 s of control margin,
lost 1.72 s of moving possession and added 12.54 s of moving
control outside long pushes. That misses the original moving
control requirement. After removing every opening from the
four games behind this idea, in 222 shifts the margin gain
was 24.88 s. Only 0.32 s of that was extra control for our
player. One clean takeaway was lost. Against the unrestricted
turn, Inside lost 20.74 s of margin on those 222 shifts with
no difference in goals. The four fixed examples do not establish
a general scoring benefit.

Run the [breakout analysis](BREAKOUT.md) on exchangeU and
exchangeAH and make both film caches. The first three examples
show a second effort, a clear and a missed recovery.

```sh
python -m research.duel.breakoutfilm local/recount local U.json AH.json stay-with-the-rush.html --inside
```

## One defender against both carriers

| Against Switch over 246 identical starts | Switch A | Turn N | Inside AI |
| --- | ---: | ---: | ---: |
| Own control | 447.77 s | 463.63 s | 463.39 s |
| Opposing control | 850.35 s | 845.18 s | 852.40 s |
| Moving control | 383.08 s | 392.20 s | 397.82 s |
| Moving outside long pushes | 297.81 s | 314.28 s | 315.89 s |
| Danger allowed | 270.69 s | 270.29 s | 267.09 s |
| Clean takeaways | 34 | 37 | 40 |
| Unbroken for one second | 14 | 18 | 13 |
| Advanced two metres | 9 | 9 | 10 |
| Recovery from behind / separate clear | 14 / 2 | 14 / 0 | 17 / 1 |
| Of those, no return for a second | 11 / 2 | 11 / 0 | 12 / 1 |
| Full moves / abrupt reversals | 91 / 684 | 91 / 638 | 93 / 660 |
| Goals for / against | 1 / 4 | 1 / 4 | 1 / 2 |

Inside gained 13.57 s of margin, 15.62 s of control and six
clean takeaways over Switch while moving more and conceding
two fewer goals. There was one less recovery lasting a full
second and one less separate emergency clear. Over the 222
starts excluding games G069, G084, G096 and G104, the skater
gained 8.55 s of own control, lost 0.48 s of margin and kept
four extra clean takeaways. Both prevented goals are outside
those four games. The net margin gain is uncertain. The
95% game interval is −0.165 to +0.277 s per start against
Switch, −0.099 to +0.406 s against Evade. Neither starting
defender took a credited shot in the four-way comparison.

Against Inside, the change from Switch to Evade as carrier
cost the attacker 35.66 s of own possession, offset partly
by the defender giving up 22.51 s. Changing the attacker against
Switch gained 12.62 s of margin. Those interactions are noisy.
These two players trained separately. To see a specific
response to active defence, see [the paired lessons](ENCOUNTER.md).

The first P/AH film example, 0051-red, has Blue win it at
1.24, lose it briefly at 1.89, and skate away on the next
touch. Blue ends with three full moves and 7.42 s of control
on the right, none and 0.43 s on the left. Try 0061-red for
the opposite result and 0075-red for the extra space an attacker
can find. The four logs have 4, 1, 2 and 6 early
differences. The union covers ten starts. Excluding
those from all four comparisons gives +14.04 and +40.98 s
of defensive margin. All 246 starts remain available.

Prepare the four film caches A, AI, P and AH and run

```sh
python -m research.duel.crossfilm local/recount local one-rush-two-attackers.html --mode coverage
```
