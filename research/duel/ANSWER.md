# Can a carrier answer the new backcheck?

In one opening, 0005-red, [Window](CALM.md) checks Red at
3.70 s and recovers on the backhand at 4.14 s. With only Red
changed, [Stride](STRIDE.md) instead has control for 8.20 s
including a forehand to backhand transfer at 7.8 m/s.
These are **two different opponents**. In another opening,
0004-red, the new carrier loses more than four seconds of
possession. The new defender also misses a recovery in 0000-red.

## Prediction before playing them together

Compare the two trained players head to head for every opening in
the [exchange](EXCHANGE.md) set, both colours, nine seconds each
with active goalies. Hold each opponent fixed for the comparison
that asks about the other skater. Keep observations and player
assignments fixed through changes of possession.

| Match | Starts with the puck | Starts defending |
| --- | --- | --- |
| A | Switch | Switch |
| AC | Switch | Window |
| AD | Stride | Switch |
| AG | Stride | Window |

The first 16 starts of AC and AD supplied the film examples
above. Keep them in the summary, and report the other 230 starts
separately too. Predict that the carrier's control margin in AG
beats AC and that the defender's in AG beats AD. Compare those
gains against AD versus A and AC versus A respectively. The
primary measure is the carrier's difference in time with the puck
less the opponent's time. Group the same starting games across
all four matchups to resample uncertainty. Include shifts where
neither skater changes its inputs, and report the pairs with
differences before a change in command.

Require the carrier to keep moving, maintain escapes and avoid
any drop in goal difference. Require the defender to win as
many clean recoveries, help as often from behind and allow no
extra goals. Both players should avoid extra sharp wrist reversals.
Check the starts from behind separately. These players learned
from different lessons, so a win in this comparison cannot show
learning during a match. To test learning against a specific
opponent, train a response against that opponent on different
games, freeze it and repeat the comparison.

```sh
python -m research.duel.run exchange.npz exchange NIGHT3.npz renewal-6.npz exchangeAG --both --defender calm170.npz --carrier open164.npz --seconds 9
python -m research.duel.crossover recount recovery.json --mode recovery
```

## Separate looks at the other starts

The first 16 are the first colour played at each index from
0000 to 0015, with the carrier starting Blue for 0009–0013.
`afterFilm` excludes those 16 draws. `otherGames` excludes
every shift from their source games including the opposite
colours. These are sensitivity checks on already used development
games. They cannot serve as a private competition test.

## A question immediately before the check

In 0005-red, AG, Blue interrupts Red at 3.87 s with contact on
both sticks. Blue wins control on the backhand at 4.04, moves
the puck across at 4.58–5.47 and controls it for 4.93 s in total.
Red controls it for 3.62 s. With just the defender changed back
to the original, Red had 8.20 s and Blue 0.01. In 0004-red,
Red delays losing control from 3.50 to 4.77 against Window by
using Stride, after an earlier gap from 1.53 to 2.86. In 0000-red
Blue fails to regain control after contact at 8.21. Changing
Red there produces identical play. These three openings in four
combinations gave twelve scoreless shifts.

At 3.77 in the first example, immediately before decision 113
(numbered from zero), Red still has control. The original reader
estimates 17% for Red and 79% for loose. The [second observer](OWNERSHIP.md)
estimates 97% for Red. Swapping just that read on the recorded
inputs changes pitch by −3.36 degrees and yaw by −7.56 degrees.
It leaves all five skating inputs and roll unchanged. The open
wrist is **unavailable** that close to the other stick. Other parts
of the skater also use the read.

**Before replaying on the ice.** I expect that on this shift changing
just that estimate will delay the end of the current hold beyond
tick 387. Also report total control both ways, any goals, the next
clean recovery and visible movement. Play both skaters and the
goalies through the rest of the shift. Run the original twice.
The experiment operator picks a decision for a single reading.
No replay labels or times enter either neural network. This
selected example checks a mechanism only. It is ineligible as
an entrant or a performance estimate.

```sh
python -m research.duel.readingtrial exchange.npz NIGHT3.npz renewal-6.npz open164.npz calm170.npz eye27.npz read180 0005-red carrier 113
```

## How common was the misread?

Take four complete matchups with the original reader, A, P, N and Q.
Both seats can gain and lose possession. On each interruption, look
at the last decision at least 0.08 s before contact that observed
the current uninterrupted carry. Count it if the skater was in the
geometry for [a contested touch](strikepath.py). Ignore later reads.
The two players see the pressure differently. Use the last completed
physics tick to judge who had the puck. No information about the
check feeds the neural estimates.

| Reading in the 984 shifts | Eligible | Original sees required role | Second sees required role | Original says loose | Second says loose |
| --- | ---: | ---: | ---: | ---: | ---: |
| Carrier before a loss | 863 | 672 | 769 | 104 | 52 |
| Checker before disrupting | 854 | 718 | 742 | 60 | 43 |
| All contested reads with own control | 51,093 | 46,816 | 48,401 | 2,376 | 1,584 |
| All contested reads with opposing control | 24,978 | 21,411 | 21,962 | 1,959 | 1,562 |

A role requires at least a 48% estimate and greater confidence than
the other skater's control (ties go to checking). Loose means the
most probable class. A reader can fail both. On the same geometry
when the role was wrong, false claims of own control fell from 3,780
to 3,551 and false claims of opponent control from 4,021 to 3,013.
Frames from the same play overlap. This is a diagnostic of the
estimated role. The contested wrist is not equipped on these four
matchups. As the [earlier matchups](TRUST.md) showed, swapping
the reader everywhere can hurt the recovery after a loss.

```sh
python -m research.duel.recognition eye27.npz raw recount risk178.json exchangeA exchangeP exchangeN exchangeQ
```

## That wrist change was too late

Replaying twice without an intervention produced identical
commands and physics for all 900 ticks. The other run first differs
at decision 113 as predicted. Both comparisons agree on all six
recorded arrays through 377 ticks. The pitch and yaw differences
match. The prediction about the current hold **failed**.

| What happened | Original | Second estimate once |
| --- | ---: | ---: |
| Red loses control | 3.87 s | 3.87 s |
| Blue controls on the backhand | 4.04 s | 3.92 s |
| Blue loses that control | 5.91 s | 4.85 s |
| Red next controls | Never | 6.00 s |
| Total control Red / Blue | 3.62 / 4.93 s | 4.73 / 0.93 s |
| Neither skater controls | 0.45 s | 3.34 s |
| Full moves Red / Blue | 0 / 1 | 1 / 0 |
| Goals Red / Blue | 0 / 0 | 0 / 0 |

The extra time for Red came on a later pickup. Blue held for
0.93 s immediately following the loss. Attributing the whole
5.11 s swing in control margin to protecting the original carry
would give the wrong lesson. Try [responding before contact](ENCOUNTER.md).
