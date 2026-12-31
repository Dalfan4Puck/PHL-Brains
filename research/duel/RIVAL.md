# A human answer to a challenge

There are two mistakes a short poke score can reward. It can endorse chasing a touch the opponent wins straight back. It can also tell the carrier to protect forever by pinning the puck on the same blade. Try to learn the movement players actually choose while being checked. Use that as a guide to the wrist, leaving both skaters free to respond at 30 Hz.

## Prediction before fitting

Changing the wrist in a contested carry should increase moving control under pressure when starting on the puck. Changing it when starting without the puck should yield more shifts with a clean recovery. Compare each change separately on the same 246 development starts against Switch. Include goals for and against, possession after a check, time lost on breakaways, real sweeps across both faces, how long the puck gets pushed on one side, reversals and stalls. A gain in appearance alone is not enough to adopt the player.

## Distinguish a replay from a command

Learn from nearby opposing skaters in full-strength PHL shifts in G001–040, excluding multiples of eight. Keep games divisible by seven apart for diagnostics, as in the other studies. Human replays show bodies and blades, sampled at 30 Hz. A blade moving across the body is observable. Mouse movements between samples are unknown. Use the opponent's pose from three frames earlier, just as the game sensors do. Keep the same two skaters for the history of a sample. Discard collisions with a third player near the puck.

1. Forecast short paths of the blade in the skater's moving frame. Aim to reproduce a player's response to the puck, opposing stick and closing speed. Offer multiple probable trajectories so opposing motions do not simply average into a stationary stick. Give more weight to examples that end in moving control or a stopped attack.
2. Learn the relation between observed motion and legal requests from CTU practice, where the controls are recorded. Check how much the actual future path helps this model against one with no such path.
3. Translate a predicted trajectory into a bounded change to today's request. Never force a sequence or use true control labels in play. Compare against a prediction that leaves the blade where it is. Report a failure at any stage.

## What the first comparison showed

In 35 practice games, 58,261 contested frames went into fitting and 10,042 into diagnostics. Counting frames does not make them independent. On the latter set, leaving the blade stationary in its moving frame missed the next position at 4 decisions by 0.718 m on average. Extending recent velocity missed by 0.974 m. Predicting several possible paths and blending the most likely and the mean missed by 0.496 m. **Removing the rival entirely did slightly better at 0.489 m**, with a better held log likelihood too. Both models agreed with the direction of about 88% of broad sweeps. This is a failed check for using pressure. No skater was exported.

In a separate inverse problem, knowing the actual future path in CTU practice cut near-contest yaw error from 0.97° to 0.41° and pitch error from 0.60° to 0.31° over 39,230 held decisions. The second fit filter excluded the entire input history and label window around jumps above the learner's wrist limits in an early practice file. The live version has to estimate that path.

**Second comparison.** Most movement is already under way. The opponent may tell us more about its change of course than the whole motion. Train the same network with and without the rival in random frames, so only residual information varies between views. Judge the two views of that one network on identical plays with the same log likelihood and 4-decision motion measures. Keep the independent blind fit above for perspective. Also break out pairs where the rival's blade is closing, and cases where the skater reverses a broad sweep. These are repeated diagnostics. A benefit still needs physical trials.

## The opponent helps the prediction by millimetres

For a single network trained with the rival visible on some samples and hidden on others, compare both views on exactly the same held frames. At four decisions the blend missed the blade by 0.504 m with the rival hidden and 0.499 m with the rival visible. The corresponding misses in 3,816 closing situations were 0.513 and 0.512 m. Across 1,133 major turns they were 0.857 and 0.854 m. This is a weak effect compared to the size of a miss. The blended prediction and the independently fitted blind model above are different controls.

We tried the visible model in real practice. Give it 36% of the correction toward the blended path under pressure, using the learned inverse. The other seat always keeps Switch. Use the same 246 [exchanges](EXCHANGE.md), both directions, nine seconds or the first goal. No early command discrepancies in either comparison.

| Seat changed | Record | Own / rival control in seconds | Direct checks / clean takeaways¹ | Moving control under pressure in seconds | Full moves / quick reversals | Goals for / against |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Defender | A · Switch | 447.77 / 850.35 | 107 / 34 | 122.81 | 91 / 684 | 1 / 4 |
| Defender | L · Learned wrist | 383.19 / 901.25 | 109 / 21 | 106.11 | 65 / 729 | 1 / 3 |
| Carrier | A · Switch | 850.35 / 447.77 | 80 / 24 | 272.95 | 204 / 272 | 4 / 1 |
| Carrier | M · Learned wrist | 816.20 / 483.41 | 64 / 18 | 247.97 | 207 / 254 | 3 / 1 |

¹ Count starts with at least one qualifying check or recovery by the named seat, including after a turnover. A carrier can lose the puck and become a checker.

Own control changed by −0.263 s per shift for L (game-clustered interval −0.477 to −0.041) and −0.139 s for M (−0.366 to +0.090). M made three more full movements and 18 fewer sharp reversals. Its checker still won seven more starts with a clean takeaway. Neither version advanced. See the [hand escape count](ROOM.md) and [choice among several real paths](PATHS.md).

```sh
python -m research.duel.battles arrays pressure50.npz
python -m research.duel.imitate pressure50.npz arc51.npz arc51.json --paired --steps 2200 --device cuda
python -m research.duel.translate inv50.npz inv50.json paired.npz duals.npz battles29.npz --device cuda
python -m research.duel.flow switch22.npz arc51.npz inv50.npz swipe51.npz
```
