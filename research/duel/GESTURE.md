# A check and the next two strides

Can a defender change the outcome in the last 67 ms before a check? Can the same player keep the puck away from the other blade when the roles reverse?

## Lesson

Use 7,417 practice situations in 35 training games from contact20. Each has the original request twice, one quiet blade and 14 short alternatives in [gesture.py](gesture.py). Changing roll, pitch or yaw over two decisions permits a short sweep. The 17 runs have identical initial requested poses and velocities. Puck spin is unavailable. Shuffle their order independently for each position. Keep both neutral runs to measure drift. Never train on the original replay as if it were the reset outcome.

For 40 physics ticks, leave the other skater on the recorded controls and return the changed player to the original commands as soon as the wrist limits allow. This is a short lesson about contact mechanics. Neither player adapts to the other in these runs. Half a second of recovered possession cannot be established in 40 ticks.

The network sees only the current view, estimates based on previous views, wrist, normal request and alternatives. Teach it to predict what happens in seven intervals ending at ticks 4, 7, 10, 15, 20, 30 and 40. Keep the blade from going through a rapid reversal for another tap if the original carry works. Favor a change in **control** over merely hitting. On defense value a direct interruption and having the puck at the end. If beaten, give extra credit for a deflection that leaves the puck unowned, away from their blade, moving away from our goal, with no return for 30 ticks. Count giving up a dangerous puck against the defender. On offense count moving with control, keeping the opponent off it and avoiding continuous pushes.

## Decision before fitting

Use training games divisible by seven only for a practice diagnostic. Exclude mismatched resets and neutral repeats with divergent control or interruption outcomes. Report changes for defenders, defenders beaten and carriers separately. Do not put a skill into the next comparison if the mean practice value or the control margin falls in that role. If the change just gets extra hits, keep it off. Disable the unused role entirely.

Compare a frozen change to the same parent on both sides of the paired exchange. Run both opponents live and let roles change without resetting. Count the full shifts. A better 40-tick score alone does not earn the starting job.

```sh
python -m research.duel.gesture contact20.npz layout33 --seed 207133
```

For parallel runs add `--parts 12 --shard k` once for each k from 0 through 11. Use a clean directory, one process per shard.

## Recorded-input check

After rejecting 86 of 7,417 moments, 4,318 carries and 3,013 contests remained. On the separate practice games, 149 of 559 carrier choices changed, with 80 wins and 30 losses under the practice utility. The gain in control margin averaged 0.040. The defender changed 71 of 368 with 37 wins and 23 losses and an average margin gain of 0.034. The 220 challenges from behind are a subset. Those changed 34 times with 17 wins and nine losses. The other choices fell inside the tie band. Both roles therefore passed the short check. Future recorded inputs cannot react to what happened. See [the reacting games](EXCHANGE.md).

```sh
python -m research.duel.tip cache battles29.npz contact20.npz layout33 eye27.npz response29.npz mask33.npz --device cuda
python -m research.duel.tip fit mask33.npz edge33.npz edge33.json --device cuda
python -m research.duel.tip equip read28.npz edge33.npz response29.npz tip33.npz
```
