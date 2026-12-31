# Get there before the last stick check

On the earlier pressB development tapes, count the first stretch of at least 15 ticks where the opponent controls the puck, is 0.65 m ahead in the direction of our goal and is skating toward it faster than 2.7 m/s. Of 276 starting defenders, 191 saw this rush. In 99 of those the puck was already 5 m away or farther on the first tick. Only 45 got their blade within 1 m before or at the end of this stretch, nine touched it, six disrupted the carrier directly, and three earned takeaways. See [the counter](rushes.py). This conditional sample helps diagnose the problem. Making the rush less likely can change which cases remain in that sample.

## Proposed change

Train a small network to anticipate how the carrier will cross the defender's path. A teacher on CUDA gets the actual next locations from practice to compare skating lines, including holding the current request. The player's live inputs are the normal observations and a short history. Neither the future nor the true opponent controls are provided to the player.

The teacher's motion model was fitted on free CTU skating. Check how far a sequence of steps drifts in recorded practice before using it. Score reaching the puck in front of the skater with speed left to follow the play. Lose credit for opening a lane toward the goal, missing wide, turning late, sliding into an obstacle or barging through a player. Keep the wrist, possession reader and legal command limits fixed.

## Primary comparison

Use the frozen nine-second exchange positions on both sides, changing the starting defender from read28 and keeping Switch on the puck. Compare against exchangeB on every start. The main measure is total seconds a controlled opponent spends ahead and skating toward our goal, with all 246 starts in the denominator. Use the pre-existing beatenTicks field. Lower is better. Also report actual possession margin, direct interruptions, clean recoveries, time without possession by either skater, pressured escapes, goals, speed and room conceded near the goal. Check both sides of the trade. A player who just retreats to the crease cannot win on exposure alone. No test games.

## Frozen route reader

The free-skating check used 43,482 held practice windows, each spanning 40 decisions and avoiding collisions. Median position errors at 8, 16, 24, 32 and 40 decisions were 3.4, 7.0, 11.9, 19.3 and 27.5 cm. Extending current velocity instead missed by 12.9, 51.5, 112.5, 190.1 and 283.2 cm. At 32 decisions the 90th percentile of the model error was 44.7 cm. Use those first 32 decisions for teaching. This check does not cover collisions.

From 196,256 candidate views in paired practice, 172,200 had enough continuation. The teacher compared each of 14 first choices with 11 possible continuations. The network trained on 147,602 views, then scored 24,598 from separate training games. It proposed 3,758 changes, with 2,938 better and 247 worse by more than 0.06 on the teacher's scale. The average teacher value rose 0.046. Predicted body contact cost rose 0.0034, so check for jams in real play. The teacher's value is a route estimate. It awards no goals or takeaways.

Freeze `cut36.npz` (SHA-256 `a8beafe40d304b21abd2ffd66c08328f372575b5d4ff4c2c5dbe2c4ea23a7920`) against `read28.npz`. The defender still follows the changing controls of its own neural policy. The route reader keeps a change for at most five decisions and gives it up the instant its read of the carry or the distance falls outside the lesson.

```sh
python -m research.duel.coast stride15.npz coast36.json paired.npz duals.npz battles29.npz --device cuda
python -m research.duel.routes stride15.npz routes36.npz paired.npz duals.npz battles29.npz --device cuda
python -m research.duel.contain fit routes36.npz line36.npz line36.json --device cuda
python -m research.duel.contain equip read28.npz line36.npz cut36.npz
```

## On the ice

Across the 246 paired nine-second shifts in exchangeB and D, qualifying rushes against the starting defender fell from 202 to 184. The defender came within a metre with the blade on 42 and 38 respectively and made contact on nine in each set. Over the whole shift, time spent beaten fell from 481.90 to 451.13 seconds. The mean change was −0.125 s per shift, with the 95% game interval from −0.250 to +0.007. Time exposed to a breakaway fell from 305.08 to 271.64 seconds. The latter change has a 95% interval of −0.238 to −0.037 seconds per shift.

Direct disruptions rose from 106 to 122, with 36 gained and 20 lost. But clean recoveries only rose from 33 to 36. Emergency plays fell from 14 to 13. All were recoveries. Neither player produced a qualifying clear without recovery. Half-second holds fell from 82 to 72. Goals for and against went from 0 and 10 to 2 and 7. Compare with the original player, with 270.69 seconds of exposure and four goals against. The better route fixes part of the regression introduced by the possession reader. It has yet to establish a better defender overall.

In 0072-blue the defender sweeps through on the backhand and wins control at 6.08 s. In 0034-red the defender takes possession near the goalie and guides the puck over the wrong goal line. The last 52 ticks of possession in that play are a warning against training on control alone.

```sh
python -m research.duel.rushes exchangeB r28/exchangeBAll.json rushB.json
python -m research.duel.rushes exchangeD r28/exchangeDAll.json rushD.json
```

## Separate the skating from the reader

The route changed the outcome against the new reader, but that reader had itself lost ground. Try the same frozen route model with the original Switch reader. Compare exchangeG to exchangeA across the same 246 positions with the defender alone changed. Primary measure is time beaten. Check breakaway exposure, goals conceded, direct disruptions, clean takeaways, held control and emergency plays. Since the earlier results led to this question, this is an exploratory comparison.

```sh
python -m research.duel.contain equip switch22.npz line36.npz route41.npz
```
