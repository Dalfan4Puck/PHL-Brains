# Learn which contact changes the result

Most of our defensive attempts move the stick. In paired native
practice, most do not change what happens to the puck. The same
wrist movement can make a clean catch when the defender is level,
or knock the puck off the outside of the attacking blade once the
defender is behind.

## Prediction before fitting

Learn the *difference* each short motion makes compared to leaving
the wrist alone. On the 220 previously reserved [short challenges
from behind](GESTURE.md), predict more **controlled recoveries or
safe loose clears** without reducing actual control margin. Count
each play once even if both happen. Report steals and clears
separately, first interruptions, moving control, opposing control,
goals and a comparison for all defenders and for protecting carriers.
Check that a learned clear actually sends the puck away. A free puck
rolling at the defending net gets no safety credit.

## Practice

Use the existing repeated native response table. For the 1,641 training
plays where a defender trails, only 15 ordinary responses leave the
puck safely loose after the interrupt. In 104 plays at least one
other motion can do it. Of the same 1,641, 127 ordinary responses
produce a new carry and 255 have a carry available among alternative
moves. These are ceilings and training counts only. Use seed-fixed
bootstraps, keep the set of 16 options and the previous and current
wrist requests. Use a neural prediction of wrist response. Only
the current observation and the previous and current requests feed
the network. Train on the same 35-game pool, reserving source games
divisible by seven. Human plays enter through the starting positions.
No fitting on development shifts.

The labels use the current 0.4-second trial window. A controlled
recovery here needs 20 ticks in 30 and control at the end. A loose
clear needs 30 consecutive ticks without the opponent taking it back,
1.4 m of daylight, no movement toward goal and no reduction in goal
distance. This trial cannot verify a one-second denial. Do that on
[reacting play](RELIEF.md).

**Before a live comparison** require more combined recoveries and
clears, at least as many of each, improved control margin, no extra
goals against and no loss of moving control for trailing defenders.
Also require nonnegative control margin change for all defenders.
For the attacking seat independently require both margin and moving
time to improve, with no extra goals against. Keep a failed seat off.
The test on these already studied starts is a diagnostic.

## Short trials and decision

The first fit used 6,404 rows and checked 927 from reserved practice
games. Of the 7,417 original positions, 86 failed the duplicate or
reset checks. The ensemble changed 38 of 220 trailing challenges.
It won two new combined events but lost two others. The main measure
tied. It gained three first interruptions. Over all 368 defensive
challenges, loose clears rose by two and controlled recoveries fell
by three. Leave this defence off.

For 559 carriers, 241 choices changed. Across the entire set, own time
rose by 1.385 s, opposing time fell by 0.995 s and moving control rose
by 1.785 s. These are totals, roughly three extra milliseconds of
moving control per play. Each outcome is a fraction of 40 ticks and
is converted to seconds before reporting. Neither side changed goals.

**Next comparison.** Fit no more weights on these cases. Let the
carrier use the successful adjustment only under pressure when its
own possession estimate is at least 54%. Reconsider on the second
decision and cancel if the estimate changes sides. Use the Evade
player and a reacting Pursuit defender across 40 reserved positions
and their opposite colours. Test three seconds of play. The primary
measure is moving control. Require a gain there, at least as much
control margin and no extra goals against. Count large reversals,
full moves, takeaways suffered and actual changes of command. Report
prefix discrepancies and the effects of running the original twice.

## The carrier lost the next race

This adjustment fails against the reacting player. Across 80 games of
three seconds, Evade lost 10.81 s in moving control. The two unchanged
copies agreed on all 80 starts. No discrepancy came before the changed
input. The adjustment changed 152 wrist requests across 50 starts.
The total control margin improved on 19 and fell on 28. Over the full
draw its change was −10.45 s, or −0.131 s per start. Resampling the five
source games gave a range from −0.336 to −0.061 s per start.

| Carrier | Control (s) | Moving (s) | Pursuit control (s) | Long pushes (s) | Moves | Reversals | Goals for / against |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Evade | 126.31 | 106.02 | 26.59 | 16.25 | 45 | 44 | 1 / 0 |
| Adjusted | 117.64 | 95.21 | 28.37 | 17.91 | 42 | 47 | 1 / 0 |

Start 23 on both colours favoured changing the wrist. On 38 it cost
Red 2.35 s of control and Blue 1.40 s. The tiny advantage in a table
of short responses did not survive playing through the contest.
Keep the original handling.

```sh
python -m research.duel.impulse equip evade56.npz impulse111.npz response29.npz soft111.npz
python -m research.duel.rounds collect NIGHT3.npz renewal-6.npz evade56.npz route41.npz contest111 --source tight38.npz close17.npz learn.npz wide55.npz --players evade56.npz soft111.npz --seat carrier --count 40
python -m research.duel.rounds show contest111
python -m research.duel.roundfilm contest111 --arm 2 --dest wrist.html --labels Evade Adjusted
```
