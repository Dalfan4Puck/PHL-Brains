# Can a checker start a counterattack?

A takeaway can last just long enough for the other player to get
straight back on the puck. What happens to the **same** puck after a
successful challenge? Follow the checker, even if that skater started
the shift with the puck. Use existing [exchange](EXCHANGE.md) tapes.
One check can end one run and begin the next. This is a breakdown of
play, separate from league scoring.

## Before counting

My expectation is that most checks that give the player a half second
of possession still fail to lead to an uncontested stride up ice.
I also expect differences between the two seats. A player that has
just lost possession can be facing the attacking goal. The original
defender often has to turn.

* Count all direct interruptions. Then look for the same half-second
  hold as [the review](review.py), inside the first second with no
  opposing control between the poke and the hold. Use the first such
  hold. Credit a one-second continuous carry separately.
* Follow **that hold** until it ends, for up to two seconds. Require
  0.25 s continuously outside the other blade's 1.25 m reach and the
  other skater's 3 m pressure radius, at 4 m/s or faster, outside a long
  push. Include open ice from the start. Count a breakout if during
  that stride the player's body gets at least 2 m closer to the
  attacking net than at the beginning of the hold. Losing it, getting
  it back later and shooting up ice belong to different plays.
* A check from behind can work without winning the puck. Separately
  identify the [urgent clears](INSIDE.md) with a full second of denial.
  Record how often the attacker gets it back first. Report shortened
  windows and all goals. A goal or a release can legitimately end a
  carry early.
* Compare the reads immediately after impact and what broke up a
  short hold. Reads are observations made by the players. The true
  contact and the subsequent outcome are visible only in this audit.

Use both event and shift counts. Include every shift in the
denominator for comparisons, without giving a skater extra wins for
having to check over and over again. Opposing possession, unclaimed
puck time, full moves, goals and time with control are still reported
on the ordinary whole shifts. These games have been used repeatedly
to develop the player. Do not choose a league player on this audit.

## Does a missed touch change that answer?

In 0018-blue against Evade, Red lost it for seven ticks. Blue
never got it back. Test sensitivity after seeing that difference.
Keep the definition of a clean win. After that first win, allow
up to 0.15 s **total** of loose puck within the two seconds
from the beginning of the secure hold. Stop at the first tick
of opposing possession. The open stride must still be unbroken,
at speed and under actual control for a quarter second. Keep
the original distance to goal as the reference. Report the
result alongside the original and look at what ended each
uninterrupted run. A short gap never earns any possession time.

## More checks, fewer counterattacks

The same player, Evade, carried against Switch (P) and Pursuit
(Q). The new checker turns more shifts into clean wins but
fewer into breakouts. The gaps matter. Allowing the brief
interruptions reduces the difference from three to one.
Those counts are too small to decide which player to use.
Switch held the puck for 433.95 s against 849.15 for Evade,
Pursuit for 398.46 s against 867.37. That is a 53.71 s drop
in the checker's control margin.

| Defender and carrier | Shifts with check | Half-second win | One second | Clear stride | Up ice | With brief gaps | Late clear | Goals for and against |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Switch against Evade | 99 | 28 | 13 | 9 | 6 | 7 | 1 | 0–3 |
| Pursuit against Evade | 106 | 40 | 14 | 7 | 3 | 6 | 4 | 0–6 |

On 152 interruptions in Q there were 41 qualifying holds, including
one shift with two. Of the 38 that did not become a breakout, the
first hold ended 14 times because the blade got too far away and 12
because the last touch was over 0.30 s old. Seven ended on contact by
both sticks and one with a check from the other blade. The clock
ran out on the remaining four. These are the eventual endings.
A player can lose the puck later than two seconds after the gain.

[Line](LINE.md), against the original carrier, managed 40 clean
shifts, 19 one-second holds and 11 breakouts. Its opponent had
more control time than in the previous game. A player that
gets out on a few more rushes can still concede more possession.

## Try the film

First recount the two complete schedules using [the original
instructions](REPEAT.md). Prepare a film cache for both P and Q.
Choose the first example for the new recovery or the fourth
to see how a short gap affects this test. Press the timings to
pause both shifts on the same tick. All seven examples have
different player commands and match until a change is possible.
Use `--all` on the final command to include the full schedule.

```sh
python -m research.duel.breakout local/raw local/recount P.json exchangeP
python -m research.duel.breakout local/raw local/recount Q.json exchangeQ
python -m research.duel.film cache local/raw/exchangeP local/filmexchangeP --partial
python -m research.duel.film cache local/raw/exchangeQ local/filmexchangeQ --partial
python -m research.duel.breakoutfilm local/recount local P.json Q.json puck-recovery.html
```
