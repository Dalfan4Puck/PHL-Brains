# Can the same skater defend and carry?

**Before integration.** Pursuit broke up carries earlier but also got
beaten near goal. Safety stopped three more goals against a shooter
and no more against Switch. Evade escaped more checks. These were
separate players. The useful result would be a player that keeps
working after a turnover in either direction.

Use the exact frozen policies. Verify all their shared weights and
base metadata before joining. Do not change the base, teammate logic,
goalie weights, CTU settings or sensors. The player receives no role
label during play. It chooses each action from its normal observation
and earlier requests. Pursuit can change the approach and Evade the
attacking turn. Safety is the last near-net decision. Measure the
whole effect of interference between the three.

| Leg | Initial carrier | Initial defender | Compare |
| --- | --- | --- | --- |
| Q | Evade | Pursuit | Existing reference |
| S | Evade | Pursuit + Safety | S versus Q adds net defence |
| T | Evade | Pursuit + Safety + Evade | T versus S adds the turn after recovery |

**Prediction.** Of the same 246 nine-second shifts, the new net
defence will concede fewer goals than Q. The extra carrier training
will then improve control time minus opposing control time for the
initial defender in T versus S. Count early checks, clean takeaways,
last-resort clears, time with a threatening opponent ahead, moving
control, strips suffered, goals both ways, shots on target, jams and
reversals in both comparisons. Report source-game uncertainty, prefix
checks, a gain and a loss. A change that allows extra goals cannot
qualify on possession alone. These are development starts, no test
games. One branch and one brain per skater for the full shift.

```sh
python -m research.duel.together switch22.npz route41.npz safe41.npz paired109.npz
python -m research.duel.together switch22.npz route41.npz safe41.npz combined109.npz --carry evade56.npz
python -m research.duel.run exchange.npz exchange NIGHT3.npz renewal-6.npz exchangeS --both --defender paired109.npz --carrier evade56.npz --seconds 9
python -m research.duel.run exchange.npz exchange NIGHT3.npz renewal-6.npz exchangeT --both --defender combined109.npz --carrier evade56.npz --seconds 9
```

## Does the skater change jobs after the steal?

Use the existing clean takeaway definition for this diagnostic.
At the first direct interruption that leads to 50 straight control
ticks within a second, start a clock on the first tick of that hold.
Allow no intervening return. Measure uninterrupted control, how often
it lasts for one and two seconds, the former carrier's first return,
and each skater's time over the next two seconds. A shortened film
cannot prove a long hold. Count the films cut short. Use only the
first clean recovery per skater and shift to avoid overlap.

The recording also gives a check on recognition. Over the first
half-second of a real recovery, when did the checker estimate at least
50% own control? When did the skater who lost it estimate at least 50%
rival control? Count turns actually changed by the new carrying skill,
including any *before* the recorded gain. The logs are read after play.

Compare A and R, then S and T. Keep all 246 shifts as the primary
comparison. Separately report the subset with a matching interruption
and recovery start, identical initial physics through that first
control tick, and no earlier difference in command. This subset asks
what happened to the same win of the puck. It is a selected diagnostic
and cannot claim a general advantage. The main test remains control
time minus opposing control time on the entire draw.

## What happened when the skills ran together

[Watch the handoff](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-transitions/play-both-ways.html) · [Repeat the comparison](REPEAT.md#repeat-the-two-way-player)

**Neither change qualified.** All three players faced Evade across the
same 41 development games, with 82 starts in each situation. These are
totals for the skater who began defending. Count each shift at most once
per event row, except for wrist reversals. Time is in seconds. A goal
ends a shift.

| Across 246 shifts each | Q | S | T |
| --- | ---: | ---: | ---: |
| Direct interruption | 106 | 108 | 108 |
| Clean takeaway | 40 | 38 | 38 |
| Safe intervention from behind | 27 | 24 | 25 |
| Half-second hold in first five seconds | 75 | 73 | 72 |
| Clean takeaway by opponent | 32 | 30 | 27 |
| Own control | 398.46 | 395.87 | 398.66 |
| Opponent control | 867.37 | 863.35 | 873.34 |
| Control at 4 m/s or faster | 332.66 | 330.41 | 329.41 |
| Slow within 3 m of rival, below 1 m/s | 54.09 | 59.04 | 54.66 |
| Time facing a fast threat inside 25 m | 284.35 | 284.38 | 287.38 |
| Abrupt wrist reversals | 720 | 716 | 736 |
| Shots on target, for and against | 0–0 | 0–0 | 0–0 |
| Goals, for and against | 0–6 | 0–7 | 0–7 |

A safe intervention includes recoveries. It does not imply a successful
clear into space. The goal totals include plays with no qualifying
release. The slot result against a shooter did not carry over to Evade.

The change in time controlling the puck minus time defending it averaged
**+0.006 s per shift** for S vs Q, then **−0.029 s** for T vs S.
The 95% paired intervals from resampling whole source games were
[−0.086, +0.106] and [−0.115, +0.049]. In 0004-red the extra goal
in S ended a long attack early, improving that time margin by 2.36 s.
In 0069-blue the new route genuinely let Red get control for longer.
The two plays count equally in the full comparison.

T gained three clean takeaways and lost three. On close starts alone,
the time margin fell by 0.212 s per shift. Treat that split as a lead
for practice. No choice of starting situation rescues the full result.

### Checks before the first changed command

In eight Q/S pairs and nine S/T pairs, physics disagreed before the
new policy could have affected it. Repeating both versions in new
processes cleared all eight Q/S flags and five of nine S/T flags.
0005-blue, 0008-red, 0035-blue and 0110-blue still differed.
Keep all original shifts above. None of these early discrepancies
is part of the 32 matched recoveries below.

| Change in total control margin | All | Drop flagged pairs | Substitute both fresh runs |
| --- | ---: | ---: | ---: |
| S minus Q | +1.43 s | +1.00 s | +1.00 s |
| T minus S | −7.20 s | −6.11 s | −5.22 s |

Both sensitivity checks leave S down two clean takeaways and one
goal against Q. They give T one extra clean takeaway against S
instead of a tie, still with less control relative to the rival.

### The same win under two responses

Of 38 shifts with a clean win for each of S and T, 32 had the same
first recovery through the start of control. Both skaters recognized
all 32 role changes within half a second. The median delay to a reading
of at least 50% was 0.03 s for each side. In both versions 10 of 32
had a continuous one-second hold and three reached two seconds.
Three of the 32 windows ended before a full second could be observed.
Nine ended before two seconds of observation. Over the available
first two seconds the checker controlled the puck for a combined 39.91 s
in S and 39.32 in T.

Evade's early turn was available in four of those 32 recoveries and
changed three. In 0072-red the new turn starts at 1.67 s. Both first
holds end at 2.72 and Blue loses the next battle on the right.
In 0097-blue the first hold gets shorter, but Red gets the puck back
late. The [nearby turn](PEEL.md) would have been eligible on all 32.
That only establishes an opportunity. A useful choice still has to
beat carrying on as before.
