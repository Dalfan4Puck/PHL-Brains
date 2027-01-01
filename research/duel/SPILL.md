# Keep it close or protect against a stick?

The [separate warning estimates](NEXTTOUCH.md) on Q reveal
how different a loose puck and a steal can be. At the highest
risk of losing a hold the defender lost it at almost nine of ten
readings but gave it away in only about one in six. Starting an
evasive move on every warning might cause a loss instead of
preventing one.

## Before fitting on the pressure exercise

Train one policy that can choose a step, a pull, both, or the
original play on the [same nine-way exercise](SHOULDER.md).
Give the policy outcomes from **both** defences without telling
it their names. Group repeated openings even when they produced
different requests. Reserve all games divisible by seven before
standardization, sampling or fitting. The earlier forecast
suggests this distinction. Neither its predictions nor future
evidence enter the decision on ice.

For each choice learn a distribution over the next 0.40 s.
Which holds stay intact, which end with a gap and which let the
rival take control? Carry a separate class for an initial misread.
A giveaway takes precedence over a gap. Use both ordinary repeats
at half weight and count a declined change as an ordinary response.
Predict a second set of consequences relative to doing nothing,
including the cost of more uncontrolled stick reversals and the
benefit of moving possession. Only expose the original player's
view. Keep all possible pulls and the unchanged motion.

Predict that **valuing preventing a giveaway more than preventing
an unclaimed spill** will reduce actual early takeovers compared
with treating the two losses equally. Train once. Compare both
readouts of that same fit. Use the same training games, seed,
opponents and original continuations throughout. Do not substitute
the equal-cost rule if the prediction fails.

For a candidate require a reduction in total giveaways over both
opponents compared with the equal-cost decisions, plus no extra
giveaways against either unmodified repeat by opponent. For each
opponent require the same original-hold, control margin, moving
control, goal, reversal and minimum intervention checks as in
the pressure exercise. Count face changes, original carries of
at least 0.5 s, early loose time, shot danger
and goals even on disputed
ownership. The decisions may differ across opponent histories.
Compare the estimates for no change on held games to fitting-set
rates. The conditional classes help interpret a decision, but
their calibration alone cannot qualify a player. Count actual shots in
the full exchanges only if a player reaches that stage.

## Giving giveaways extra weight did not reduce them

The [two practice sets](SHOULDER.md#the-extra-pull-lost-the-first-hold)
give 174 and 181 reliable decisions on reserved games. Against
Seize both scoring rules allowed 27 early giveaways. Against
Pursuit the even cost allowed 21, the extra cost 22. The
unchanged attempts gave 26 and 27 against Seize, 23 and 24
against Pursuit. The model's four-class Brier score improved
on the fitting frequencies from 0.643 to 0.599 and from 0.629
to 0.572. A better forecast did not improve the intervention.

| Opponent | Change | Original hold | Margin | Half-second holds | Face changes | Roll reversals | Early loose | Danger | Goals |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seize | Ordinary | 74.71 s | 103.36 s | 60 | 118 | 807 | 13.92 s | 4.85 s | 6–1 |
| Seize | Separate costs | 71.02 s | 98.86 s | 56 | 115 | 741 | 13.88 s | 3.92 s | 4–0 |
| Pursuit | Ordinary | 84.93 s | 108.44 s | 69 | 136 | 756 | 12.76 s | 3.66 s | 6–1 |
| Pursuit | Separate costs | 82.33 s | 109.54 s | 69 | 132 | 705 | 13.03 s | 3.46 s | 6–0 |

No skater exported. The next [human motion forecast](ANTICIPATION.md)
uses these same opportunities with an extra view of the check.

```sh
python -m research.duel.spill step212 old212 spill.json spill.npz --device cuda
```
