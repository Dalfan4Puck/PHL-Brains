# Defend the rush and skate out with the puck

**Will the same player do both jobs?** When an opponent is carrying,
the [human turn model](SEPARATION.md) can read the oncoming line.
After winning possession the [evasive player](ROOM.md) can turn out
of pressure. Train neither model on the exchange games. Use the
existing pair of neural decisions inside the same skater, called Line.
Both read their own observations and the same estimate of possession.
The skater does not get a message when a steal succeeds or fails.
No combination with Pursuit, Safety or a new wrist in these legs.

The parent was the same in both experiments. Check each of the
256 arrays against the earlier players and verify both configurations
before launching. The integrated player has digest
`1e48438fd7a4fd429712d958341bae7f62f258209a89548c1778141abb308e5c`.

## Prediction before play

Use one fixed opponent and play both starting roles on every
[exchange](EXCHANGE.md) fixture. One house goalie per side. No re-drop
after an interruption, no reassignment of brains, nine seconds or a goal.
A is Switch against Switch. Change only one skater at a time.

| Leg | Starts with the puck | Starts defending | Question |
| --- | --- | --- | --- |
| P | Evade | Switch | Reference for attacking |
| N | Switch | Human turn | Reference for defending |
| V | Line | Switch | Can the carrier get it back after a loss? |
| W | Switch | Line | Can the defender escape after a win? |

The main comparison sums Line's own control minus opposing control
on V and W. Compare to the same seats of A on those same plays.
Keep both roles and both colours together in each resampled game.
Expect a positive difference across both seats. Also show the two
roles separately. Require no extra goals conceded, as many clean
takeaways and as much moving control across both seats, with no more
sharp reversals. Report goal differential, danger, safe checks when
beaten, escapes, moves and shots on target. Count every start,
including unchanged shifts. Compare V with P and W with N to see
whether the gain survives holding the original first skill fixed.
If the additional skills do nothing useful, a win against A alone
does not establish that they work together.

This is a development comparison. To inspect the actual handoff,
identify the first changed request, who the skater believes to be
in control, and whether the return wins control. Inspect both a
gain and a loss. Report every physics mismatch before the first
change and show sensitivity to those starts.

```sh
python -m research.duel.steering switch22.npz line153.npz --carry swerve56.npz --check redirect53.npz redirect54.npz
python -m research.duel.run exchange.npz exchange NIGHT3.npz renewal-6.npz exchangeV --both --defender switch22.npz --carrier line153.npz --seconds 9
python -m research.duel.run exchange.npz exchange NIGHT3.npz renewal-6.npz exchangeW --both --defender line153.npz --carrier switch22.npz --seconds 9
```

## Two handoffs on film

Two examples chosen to show opposite results among the first 28
completed W shifts, before seeing aggregate results. Compare N and W
at the first changed command. Both recordings match through that
point on all the [prefix checks](prefix.py). Both have the correct
control read at the initial change.

* 0015-red. Blue gets the loose puck at 4.94 s. At 5.20 s the
  additional attacking model changes its line. It loses a brief
  contest and recovers on the backhand at 6.03 s. The carrier
  makes a full sweep on W and none on N. Blue's total control
  increases from 1.94 to 3.36 s.
* 0002-red. The new turn starts at 4.93 s. By 5.43 s, Blue is
  separating from the puck at 4.4 m/s on W, still reading a loose
  puck. On N the player already anticipates Red in control. Blue
  recovers twice on N and never again on W. Blue's control falls
  from 4.60 to 3.16 s.

All four shifts finish scoreless. A better outcome on the first
play and a worse one on the second leave the whole-set question open.

## Both roles across the full draw

Line wins more battles and handles the puck more often, but its
opponent keeps it for longer too. Across both seats Line gains
12.13 seconds and the opponent gains 13.05. That costs 0.92 s
over 492 shifts. The mean difference per shift is −0.002 seconds
with a 95% game interval of −0.209 to +0.201 s. Neither primary
comparison has an early divergence.

| Both starting roles against Switch | Switch in both roles | Line in both roles |
| --- | ---: | ---: |
| Own control | 1,298.12 s | 1,310.25 s |
| Moving control | 1,170.56 s | 1,168.02 s |
| Moving outside long pushes | 955.80 s | 978.09 s |
| Clean takeaways | 58 | 64 |
| Broad emergency interventions | 44 | 43 |
| Dangerous rush time allowed | 300.12 s | 309.28 s |
| Escapes with control | 113 | 138 |
| Full stickhandling moves | 295 | 312 |
| Abrupt reversals | 956 | 934 |
| Goals for / against | 5 / 5 | 4 / 4 |

Starting with the puck, Line gained 8.84 seconds of margin over
Switch. Starting without it, Line gained six clean takeaways and
lost 9.76 seconds of margin. Its opponent got 21.94 extra seconds
of control. Do not promote this combination. Increased movement
and more successful checks can coexist with giving up more play.

## What happens after switching jobs?

Compare Line instead with Evade in the attacking seat and the turn
forecast alone in the defensive seat. The gain of the two specialists
over Switch was 33.65 seconds. Switching jobs within one skater
gave up 34.57 s against those specialists. The mean difference
is −0.070 s per shift, with a game interval of −0.164 to +0.021 s.
Seven attacking and four defensive pairs differed too early.
Removing their union from both seats gives a loss of 37.65 seconds
in 470 shifts. No score change.

In defence the first altered move from adding Evade occurred in
58 aligned shifts. In 57 the puck was in this player's control just
before that decision. In 36 the hold was no older than 0.30 s. In
17 more it was 0.31 to 1.00 s old. These two groups lost 15.40
and 15.46 seconds of margin. In the first group the player still
gained 6.03 seconds of skating control outside long pushes. In
0104-blue a turn after two ticks of control led to a gain of 5.79 s
of margin. In 0002-blue a turn after three ticks led to a loss
of 6.85 s. Look at the next battle as well as how fast the carry
starts. A first change groups the entire ensuing shift.

In attack, the additional turn model changed 94 aligned shifts.
The last sample before the first change showed 85 opposing holds,
eight loose pucks and one hold by the player. This role lost
3.78 seconds of margin. The player is seeing many of these
transitions. The choice made next is still weak.

```sh
python -m research.duel.lineplay local/raw local/recount line-result.json
```
