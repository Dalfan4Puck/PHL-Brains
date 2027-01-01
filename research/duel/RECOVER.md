# Protect the chance to steal it

On **818 fitting approaches** to the [short challenge](RELIEF.md),
driving through the puck on every play buys a second without
an opposing return 74 times. The ordinary wrist does so 30 times.
But clean takeaways fall from 28 to 13, time skating with control
from 134.49 to 86.25 s, and abrupt reversals rise from 46 to 242.
Against the same attacks a less violent meeting motion gives 57
stops and 24 clean takeaways. Which one should the checker want?
One way to tell is to ask what would happen without any correction.

## Before the new lesson

Predict that a player estimating when its **existing** reach
will win control can recover more pucks than a player ranking
interventions only. Judge the same decisions in the [four-second
practice](SECOND.md). Require a gain in own time with the puck
after 1.4 s over **both** ordinary repeats, no loss of total
moving control, full stops, clean wins, controlled emergency
recoveries plus separate clears, or goal difference. Require
positive control margin change and no extra goals against.
Allow at most one extra sharp reversal per ten real changes.
There must be at least ten changes. Publish a failure too.
Compare the same model choosing without the extra protection
for the existing reach. Report independent recovery and risk
forecasts on the ordinary wrist.

Fit on games 1–40 omitting multiples of eight. Hold out
multiples of seven from every fit, including any normalization.
Keep the earlier illustration 484 out of both. Learn from
the 1.4 s and four-second practices using the **same** strokes.
The two lengths repeat the same openings and share a split.
Check that the actual player, rival, physics model and sources
match. Exclude unstable repeats separately at each length.
Do not assign an outcome of zero to missing late data.

Predict from the normal skater view, the player’s own choice,
and how the blade should respond. Estimate the chance of
establishing control on the unchanged play as well as on each
intervention. Fit getting the puck and denying the rush separately.
Making the opponent lose it only briefly can leave the defender
with a harder second race. Learn the longer cost of that race
using the second recording. Value a controlled win ahead of a
loose puck. Give extra value to getting the puck out of danger
when the original play would concede a rush. Do not use the
actual result of the unchanged play to decide on a stroke.

This comparison uses the existing practice checks and is
exploratory. Any success must still face Evade on the full
exchange draw against the original Pursuit defender. Change
the defender alone first. Include the four-second split,
the rest of the shift, and the score with both goalies reacting.

## Decision fixed before checking the longer holds

Train eight networks on the 159 history and 50 per-option
features used by the [original wrist](SECOND.md). Each fits the
absolute probabilities of the outcomes and their paired differences.
Predict whether the unmodified player can hold for half a second
over the first 1.4 s. A probability of 0.35 is enough to protect
that chance and continue the ordinary reach. Likewise leave the
wrist alone at a predicted probability below 0.25 of a controlled
attacker already past the defender. Compare both restrictions to
using the same estimates without either restriction. Also decline
a move with more than 0.10 predicted extra probability of a sharp
reversal. Keep this last restriction for both versions.

Rank the remaining choices by the expected change in control,
full stops and safe exits, with extra weight on buying time in
danger. Subtract 0.7 times the spread across fits and ask for at
least 0.06 s of predicted benefit. Train for 440 updates per fit.
Use no observation from the held games in setup. The two lengths
give complementary labels for the same outcome. A repeated
approach can appear once per length, never in different splits.
Include an independent check of whether the two estimates on the
ordinary action beat the fitting-set averages in mean squared
probability error. Other studies have already inspected the shorter
practice results. Keep case 484 excluded throughout.

## What worked at two lengths

A smaller number of actual interventions still gained time in
the second race. Both choices met the hockey limits against
both ordinary runs in this comparison. Each row covers all
72 stable check cases. Four were unshifted. Goals were 0–2
throughout.

| Player | Changes | Own | Moving | Own after 1.4 s | Rival | Direct | Clean | Stops | Reversals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | — | 21.16 | 20.00 | 13.86 | 118.68 | 14 | 0 | 1 | 2 |
| No protection | 18 | 23.75 | 21.80 | 14.69 | 115.61 | 17 | 1 | 3 | 2 |
| Protect a probable recovery | 10 | 24.44 | 22.28 | 17.23 | 119.45 | 16 | 1 | 3 | 1 |
| Ordinary repeat | — | 21.12 | 19.37 | 13.79 | 118.78 | 16 | 0 | 1 | 2 |

The extra check improved own possession by 0.69 s over the
same decisions without protection. The opponent gained 3.84 s.
All three full stops were delays. On the protected player,
breakaway time allowed rose to 44.20 s from 42.40 s. The
additional clean win came from a later check. With no protection,
the change in margin against the two ordinary runs was +5.66 and
+6.00 s. With protection it was +2.51 and +2.79 s.

The absolute forecast identified carriers past the defender
with mean squared error 0.1006 against 0.2450 for the prior.
But it missed the recovery check. Half-second holds had error
0.0961 against 0.0908 for the prior on 119 short examples.
The first version saved no playable weights. Use the same
observations with more [recovery practice](WINCHANCE.md).

```sh
python -m research.duel.takeback follow112 rematch120 gather201.json gather201.npz --device cuda
```

## Try the learned choice without either veto

The two attempts at protecting likely holds missed their
forecasting checks. Neither is eligible. **Seize** is the
comparison player that uses neither forecast as a veto. It met
all the separate hockey limits against both controls in 72
four-second practices. Reproducing its choices on the second fit
gave 18 interventions and the same outcomes. This is one set
of examples. Before playing longer shifts, require that a new
fit with the original seed reproduces both full comparisons,
including the unchanged references, in the original report.

In a separate experiment, test the value of using the neural
scores directly in a game with reacting opponents. **Prediction
before playing** against Evade in all 246 exchanges, Seize will
give Pursuit a larger margin of own control over opposing control.
Compare direct disruptions, clean takeaways, late stops separated
into controlled wins, clears and delays, movement, stickhandling
and reversals. Keep both colours together for uncertainty. No
promotion if it loses moving control, concedes more danger,
increases sharp reversals or concedes extra goals. Require at
least one more controlled takeaway or late safe clear. This
comparison is exploratory and cannot validate either veto.

## The verified comparison

The repeated fit gave the same two complete scorecards. On CPU
the exported player made the same 72 choices as the fit, including
54 ordinary requests. An identical choice on replayed input
does not guarantee identical play against a reacting opponent.

```sh
python -m research.duel.takeback follow112 rematch120 rank204.json rank204.npz --device cuda --reproduce gather201.json --trace trace204.npz
python -m research.duel.denial equip route41.npz response29.npz rank204.npz seize204.npz
python -m research.duel.run exchange.npz exchange NIGHT3.npz renewal-6.npz exchangeAJ --both --defender seize204.npz --carrier evade56.npz --seconds 9
```

## Where the emergency decision is available

Use Pursuit against Evade in Q, before changing the wrist.
Take opposing holds lasting at least eight physics ticks on which
the defending player sees an upright, low-puck opportunity within
the ordinary reach limits. Count a read only when its observation
includes part of this same hold, with at least one physics tick
before the end. **Early** means at least 0.10 s before the end.
The skater need only come in range at that time, not stay in
range for every tick. An ending can be the whistle or the end of
the observation period.

| Opportunities | All | With a close read early |
| --- | ---: | ---: |
| Opposing holds | 456 | 385 |
| Emergency motion available at some time | 138 | 121 |
| Emergency motion available early | 112 | 112 |
| General check available early | 375 | 356 |
| At least one available early | 381 | 362 |
| Direct disruptions | 150 | 130 |
| These covered early by emergency motion | 32 | 32 |
| These covered early by general check | 124 | 119 |

The emergency response asks for a carrier slipping past at
speed toward goal. In 189 of the 264 early-range holds where it
could never begin, the visible opponent never had the required
speed at any close read. In 146 the carrier never passed the
predicted line. These counts overlap. Two were ruled out by a
persistent estimate of own control.

The general check uses [both stick forecasts](ENCOUNTER.md).
It can see 250 new early chances in the second column and misses
six of the previous ones. These are **opportunities**, before any
cooldown or decision to change an input. This comparison does not
assert an increase in successful steals. The already trained
emergency stroke needs its own test in play. A broader detector
alone is a poor reason to reuse it in situations it never learned.

```sh
python -m research.duel.pressureclock local/raw local/recount chances.json exchangeQ --models response29.npz tip130.npz eye27.npz
```

## What the harder wrist bought on the ice

The prediction on margin held in this development sample. The
new player lost clean recoveries and moving time, so **keep
Pursuit** in this comparison. There are 246 paired nine-second
openings against Evade, including both colours with active goalies.
Only the defender's wrist decision changed in the code. The
attacker and both goalies can react.

| For the starting defender | Pursuit | Seize |
| --- | ---: | ---: |
| Direct disruptions | 106 | 110 |
| Wins held for at least 0.50 s | 40 | 31 |
| One-second wins | 14 | 13 |
| Advances of two metres after a win, shifts | 3 | 3 |
| Late recovery / separate clear / delay, shifts | 14 / 4 / 9 | 10 / 6 / 13 |
| Late recovery / separate clear with no return for 1 s | 11 / 4 | 8 / 6 |
| Control / rival control, s | 398.46 / 867.37 | 399.53 / 838.21 |
| Loose, s | 923.84 | 955.06 |
| Moving with control / outside pushes, s | 332.66 / 250.98 | 328.22 / 249.68 |
| Full moves / sharp reversals | 66 / 720 | 66 / 747 |
| Goals for / against | 0 / 6 | 0 / 4 |

The 30.23 s gain in margin was almost entirely time taken
from the attacker. The per-shift difference was +0.123 s,
with a paired interval of −0.087 to +0.327 s. Dropping two
starts with early disagreement leaves +30.08 s in total.
Of the remaining 244, only 70 have a changed request. Immediately
before the first change the opponent controlled 48, neither
controlled 19, and the checker controlled three.

The 20 through strokes and 17 backhand options together account
for eight of the nine lost clean wins and 38 more sharp reversals
in the rest of their shifts. They also account for both additional
clears. Those are the first selected options, not comparisons
with other options on equivalent ice. Removing a side of the
stick on this evidence would hide the problem. See
[the separate training experiment](RECOST.md).

Watch 0097-blue at 4.92 s. Red's blade is 0.58 m from the puck
in the ordinary recovery and 2.43 m away after the early clear.
In 0088-red, one tick of control is enough to keep the other
side from restarting the rush. In 0088-blue, follow the puck
after the *next* loss. Red finally has it between 4.62 and
7.22 on the right. The scorer counts these as different events.
Both columns are recorded play. The five examples include losses.

Use the Q and AJ [breakout tables and film caches](BREAKOUT.md).
The `groups` field in the report gives counts and whole-shift
differences by first action and by ownership before it.

```sh
python -m research.duel.afterstroke local/raw local/recount seize.json AJ
python -m research.duel.breakoutfilm local/recount local Q.json AJ.json recover-or-clear.html --seize
```
