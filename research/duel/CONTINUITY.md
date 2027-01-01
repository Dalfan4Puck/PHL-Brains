# When the last touch still counts

A wrist with [a softer return](FOLLOW.md) looked better on a
0.4 s reset than it did once we credited the touch immediately
before the cut. Compare **two lessons for the same neural skater**
using the same physical outcomes. One sees fresh-start ownership
labels. The other carries the preceding touch forward while the
usual distance, speed, obstruction and time limits permit. Neither
skater gets to see those labels on the ice.

## Prediction before practice

Expect fewer overruns after a challenge and more time skating with
the puck in reach on the corrected lesson, compared with both the
unchanged player and the fresh-start lesson. The main test is the
control margin in the last tenth of a second. Measure the change
in distance from the stick, races, sharp reversals, touches after
a gap, danger and goals. Also count changes when the original player
was unsure who had possession. Both lessons use the same outcomes
for assessment, with prior history included.

Run the [original 7,417 pressing situations](DEFLECT.md) again with
the original phase of the physics clock and the eased return on all
15 alternatives. Take two ordinary controls, in randomized order
as before. Keep unsteady repeats out of both fits. Train on the
same games, withholding multiples of seven. Use the estimates of
possession, both moving blades and the skating frame. Give the
choice of leaving the wrist alone in every play. Include the next
touch and a penalty for creating another race. Value removing the
puck from an opposing stick when beaten. A new clear should buy time
or a chance to recover, and moving the puck towards our own net is
a cost. A player who already has it should protect the next touch.
Train one ensemble for each lesson with matched seeds.

## Moving on

A role needs at least ten changed decisions and a good forecast on
the separate practice games, with no worse goal difference, no more
danger or abrupt reversals than either ordinary repeat. A carrier
also needs improved late margin, improved moving control, no more
time out of reach of the blade and no more races. A checker needs
more controlled time after the contest or more actual clearances
while beaten, with at least as good late margin. Use the skater's
belief to choose a role and include mistakes. Record every goal.

Only try qualified roles of the corrected lesson on the full exchange
schedule, with reacting opponents and house goalies. Compare both
starting seats individually with Switch and then measure the answer
to a learning opponent. Compare complete shifts on control margin,
moving control outside long pushes, successful checks, urgent clears,
escapes, hand changes, reversals, shots and goals. Keep the original
opponents for each pair. Multiple looks at these development games
cannot establish a result against people.

## Fitting and repeating the wrist

The two models predict the same 34 quantities per option. Three sets
of four outputs describe puck position, velocity and the player's
own blade at 100 and 200 ms. The other 22 describe the action's effect
on control, danger, support, the next touch and the chance of another
race. Compare to the mean of the two unchanged wrists. The ranking
in [remember.py](remember.py) puts the most weight on late control.
A beaten defender can accept more separation in exchange for a
clearance. Select from the same physically feasible moves in practice
and on the ice. Use the conservative gain at the same cutoff of 0.108.
The first three commands start a 100 ms movement. The next nine
approach the live parent wrist with [limited acceleration](FOLLOW.md).

```sh
python -m research.duel.continuity contact20.npz age165.npz replay167
python -m research.duel.remember contact20.npz replay167 history146.npz age165.npz response29.npz tip130.npz recognize169.json recognize169.npz --device cuda
```

Use `--parts 12 --shard 0` through `--shard 11` to split the first
command. The second command verifies that each row has exactly one
match. The fitted weights are saved only for the restored lesson
and only if at least one role qualified.

## The extra history changed too few challenges

Of 7,417 starts, 7,386 passed the repeat and recording
checks. The two clocks grade all 936 withheld choices on the same
history. The original is repeated in the final row for each role.

| Role and wrist | Changed | Margin in final 0.10 s | Moving control | Danger ticks | Abrupt reversals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Carrier, original | — | +21.87 s | 144.03 s | 354 | 8 |
| Fresh | 19 / 558 | +21.57 s | 143.59 s | 361 | 8 |
| Restored | 20 / 558 | +21.62 s | 143.38 s | 361 | 8 |
| Carrier, repeat | — | +21.78 s | 143.88 s | 357 | 8 |
| Checker, original | — | −10.07 s | 23.87 s | 557 | 20 |
| Fresh | 6 / 378 | −9.63 s | 24.13 s | 559 | 20 |
| Restored | 9 / 378 | −9.28 s | 24.52 s | 559 | 20 |
| Checker, repeat | — | −10.15 s | 24.06 s | 554 | 20 |

All comparisons here were scoreless. All four checking rows
had five clears from behind. Keeping the previous touch gave
the defender 0.70 s more time with the puck than the first
reference and 0.49 s more than the second. It made only nine
changes and gave up additional danger. The carrier lost movement
and possession margin. No player advanced. See the separate
[next-second estimate](HORIZON.md) on the same choices.
