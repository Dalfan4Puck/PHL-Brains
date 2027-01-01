# How much time does a defender have to protect a steal?

[Uriel at Calibrated Ghosts](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8269110807)
reproduced the 41 shared-stick losses in Q and asked for this split.
Their [hypothetical free lane](https://github.com/CalibratedGhosts/website/tree/main/data/lanes)
ranked clean takeaways less accurately than their simpler one-step
blade lead. We leave the hypothetical score out of the controller.

## Matching the clocks

The check lands on 100 Hz sample t. The first read after it includes
all outcomes strictly before r. A second impact on r lands on the very
next physics tick. The 30 Hz decision can affect that tick, but has
almost no time to move the blade. A new request at t was issued
before its outcome and cannot have reacted to it. Keep separate
counts for first changed pulls with at least one full tick of lead,
at t, and up to three ticks afterward. Use the first command the
pull actually changes on the interval [t − 36, t + 3]. An unchanged
opening command does not count. These counts describe timing,
not causality. The impact itself may depend on the request.

Every row below includes 246 shifts. Roles refer to the opening.
Shifts without a direct interruption still count in the goals and
in **None**. **All** counts individual clean half-second wins over
interruptions. Several wins can happen on one shift. **Full**
requires a second left in the shift. For the three timing columns,
count shared contacts that end the first hold of a failed win
inside that full second, where the checking player controlled
the puck before the rival returned. In parentheses, how many
of those plays saw the original owner back in control by the end
of that second. A clash on the check itself is a different event.

| Leg | Starts | Goals | None | All | Full | Already seen | Next tick | Later |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Defending | 1–4 | 139 | 34/152 | 34/143 | 7 (4) | 2 (1) | 30 (20) |
| N | Defending | 1–4 | 138 | 39/153 | 38/143 | 5 (3) | 5 (4) | 27 (14) |
| P | Defending | 0–3 | 147 | 28/137 | 28/133 | 8 (6) | 3 (2) | 24 (18) |
| Q | Defending | 0–6 | 140 | 41/152 | 38/144 | 6 (5) | 4 (3) | 31 (25) |
| Q | Carrying | 6–0 | 176 | 36/92 | 34/88 | 1 (1) | 0 (0) | 12 (10) |
| T | Defending | 0–7 | 138 | 38/154 | 34/141 | 7 (6) | 3 (3) | 30 (24) |

I matched the [independent Q table](https://github.com/CalibratedGhosts/website/blob/main/data/lanes/hits.csv)
by role, start and impact tick. All 244 agree on available time
for the full window, clean wins, return tick and who gained first.
The 214 first gains agree on wait, duration and first break, and
all 144 elapsed times in the defender sample match. Of 127 first
gains on that side, **12 holds were already broken** when the skater
could read the check. Two of those still became clean wins.
In the 41 shared-contact failures, 25 of the 33 returns followed
later clashes. Starting sooner may help, but the skater also needs
to protect the puck across the next several decisions.

```sh
python -m research.duel.replyclock local/raw local/recount local/clocks exchangeA exchangeN exchangeP exchangeQ exchangeT
```

## Could the earlier pull have started in time?

**Before reading the signals.** Expect most of the 41 broken
recoveries in Q to have at least one qualifying observation
0.03–0.20 s before the hit, including the ten exceptionally early
clashes. Apply only the existing eligibility test for the early
pull. Estimate the opposing blade from the player's earlier and
current delayed readings. No corrections, pauses between earlier
moves or actual choice of action are simulated. The measurements
give an upper bound on opportunities at the recorded approach.
Measure the overlap with all other checks and the number of
qualifying readings far from any direct check. This last count
includes challenges where possession had already been lost, a
miss, a shoulder collision or a good attempt that never met the
strict direct-check rule.

## When can a skater start a pull?

The defender had 65,690 decisions across 246 shifts. Those with a
qualifying read came from 204 shifts. Of 144 checks with a full
second, 139 had a qualifying read. [Uriel verified the other side](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8269480412)
on the same recordings.

I replayed Q's own observations through the opposing stick
forecast and [earlier pull](ANTICIPATE.md) check. No requests
changed. Test every eligible read, including those a live player
would skip during an existing pull or recovery period. A chance
means a read **3 to 20 ticks before** a direct interruption, inclusive.
One decision can cover two nearby plays. Count each read only once
when measuring time away from any check. Use the wider interval
[t − 36, t + 3] for that count.

| Q seat | Chances | Full clean wins covered | Shared losses covered | Reads far from a check |
| --- | ---: | ---: | ---: | ---: |
| Defending | 144/152 | 37/38 | 39/41 | 4,335/5,550 |
| Carrying | 91/92 | 34/34 | 13/13 | 3,641/4,291 |

A defender could start early on all six losses before a new read
and all four on its first tick. But **78%** of eligible reads were
far from a check. A good player has to decline many of those
opportunities. Counting them as successful interventions would give
a misleading impression of how much the wrist helps.

```sh
python -m research.duel.pullwindow local/raw local/clocks tip130.npz local/q-windows.json exchangeQ
```
