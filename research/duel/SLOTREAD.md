# Can a checker cover both the shot and the drive?

[Inside](INSIDE.md) won more clean checks against Switch on
a long rush. It sometimes recovered the puck on the backhand
with enough space for another move. In front of the net a
checker who misses even once can give up a goal. The attacker
might hurry a [real wrist shot](RELEASE.md) instead of carrying
the puck through the goalie.

## Prediction before play

Use the frozen Inside skater against two attackers in 1v1.
The first can skate around a defender. The second can also
decide to start a shot. Both have their own possession estimates
and can take the puck back. Neither gets a message when roles
change. Keep both responding goalies. Nobody is told which
attack or defence the other player uses.

I expect Inside to prevent more runs to goal by the shooter
than Switch, with fewer goals against and no extra shots on
target. To call the defender better require at least as many
clean takeaways, positive change in possession margin, no
extra reversals and no extra goals against **each** attacker.
Compare it to the specialist Safety as well. If the shot model
scores without a recorded release, count both the goal and
the missing release. Track loose pucks, clearances when beaten,
quick returns to pressure and own-net risks separately.

Use all 152 six-second starts of the [slot series](SAFE.md).
These are the original 76 development positions, both colours,
no forced choices. No changes to weights, starts, seeds, goalies
or physics. Flag any physics or command differences before a
legitimate change and repeat those pairs cold. Keep original and
sensitivity results. Do not train on these shifts.

| Attacker | Ordinary defender | Safety | Inside |
| --- | --- | --- | --- |
| Switch | A | B | E |
| Shooter | C | D | F |

```sh
python -m research.duel.run slot41.npz angle NIGHT3.npz renewal-6.npz slotE --both --defender inside186.npz --carrier switch22.npz --seconds 6
python -m research.duel.run slot41.npz angle NIGHT3.npz renewal-6.npz slotF --both --defender inside186.npz --carrier shot99.npz --seconds 6
```

## One less goal against Shooter, two more than Safety

The initial defender scored zero in every leg. All 152 shifts per
leg include both sides of each of 76 starts.

| Attacker | Defender | Shots faced | On target | Goals against | Clean wins | Skating exits | Separate clears | Moving control (s) | Sharp reversals |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Switch | Switch | 0 | 0 | 3 | 12 | 1 | 0 | 240.26 | 263 |
| Switch | Safety | 0 | 0 | 3 | 13 | 0 | 0 | 240.72 | 242 |
| Switch | Inside | 0 | 0 | 3 | 11 | 1 | 0 | 239.81 | 270 |
| Shooter | Switch | 12 | 4 | 6 | 11 | 1 | 0 | 226.58 | 294 |
| Shooter | Safety | 9 | 2 | 3 | 9 | 0 | 1 | 232.24 | 295 |
| Shooter | Inside | 14 | 4 | 5 | 11 | 1 | 0 | 230.14 | 315 |

Shooter had two saves and one credited scoring release against
both Switch and Inside. Goals that finish outside the release
tracker still count. Against Switch as the attacker, Inside
lost 0.71 s of own control relative to Switch and conceded the
same three goals by count. Neither opponent saw fewer reversals.
Do not select Inside alone for defending the goal.

## Fresh hosts

For each comparison below, the possession change is the second
defender's own control minus the attacker's, relative to the
first defender. The last row instead changes the attacker and
uses the same defender's perspective. Seconds are totals.

| Pair | Early | All | Excluding early | Replaying both sides of early pairs | Still early |
| --- | ---: | ---: | ---: | ---: | ---: |
| C to F | 3 | +5.29 | +5.04 | +4.79 | 1 |
| D to F | 4 | −2.61 | −3.86 | −3.86 | 0 |
| A to E | 6 | +3.48 | +2.76 | +2.61 | 0 |
| B to E | 6 | +2.20 | −1.77 | −0.92 | 1 |
| E to F | 6 | +20.53 | +21.77 | +25.07 | 2 |

All three treatments agree on goals and shots on target.
The B to E margin reverses direction. 0045-blue remains
misaligned for C to F, 0070-blue for B to E, and 0000-blue
and 0017-red for E to F. Never assign those individual changes
to the player alone. Compare [adding the clearance to
Two-way](COVER.md) with the same attacking player.

```sh
python -m research.duel.recount local/raw local/front --sets slotA slotB slotC slotD slotE slotF --records-only
python -m research.duel.sensitivity local/raw local/front local/raw/coldslot271 local/facing-release --slot --only insidefire
```

Use insidelane, insidecarry, insidesafety or insideshoot with
their own output paths for the other four rows.
