# Where will this input put the blade?

The possession reader can locate the opponent's blade much better on recorded plays. But a skater still has to time its own reach. The same yaw change can arrive early, late or at the wrong height, depending on the skater's speed, previous aim and current turn.

**Prediction.** A neural model of our own wrist response to a legal request can place the next blade more accurately than extending the measured blade velocity. On unseen games within practice, measure horizontal and full 3D error at one decision and 100 ms in close contests. Show misses near the puck. The second step is to see whether these estimates help rank actions that actually knocked the puck free in native trials. The last step needs two moving players in the game.

Use the earlier Link and student practice, training games without multiples of eight. Keep multiples of seven out of optimization. Estimate blade displacement under the current request and the likely follow-through over the following two decisions. Never give the predictor subsequent inputs. Translate target positions into the observer's original axes only during training. Separately forecast the puck with no candidate wrist in the puck predictor. That keeps it from moving the predicted puck to flatter a chosen request. This forecast is an estimate under recorded play, not a simulation of what an untouched puck would do.

The action comparison should assess takeaways and clean releases when beaten. A defender flipping the wrist back and forth, gluing a puck to the boards, conceding a breakaway or pushing the puck toward its own goal is a poor outcome. Keep unchanged controls in each trial and use only the old sensors and stick rate limits.

## Result

On 32,294 close observations from separate practice games, a CUDA model of the blade cut median three-dimensional position error from 2.9 to 1.1 cm after one decision and from 15.1 to 5.2 cm after three. The reference extended the current velocity.

A better position forecast didn't settle which wrist request would win the puck. We changed the wrist at 7,417 practice instants. We discarded 88 unstable comparisons and held out 921 from model fitting. Each alternative runs for 40 physics ticks against recorded inputs. The unchanged action runs twice. The comparison averages those two runs.

| Mean paired utility vs unchanged | Without the motion forecast | With it |
| --- | ---: | ---: |
| 553 carries | +0.0650 | +0.0718 |
| 368 defensive contests | +0.0659 | +0.0429 |
| Already beaten, within those contests | +0.0553 | +0.0359 |

With the forecast, defender interruptions rose from 132 to 139 and releases satisfying the practice safety check rose from 8 to 15. The final 100 ms of control got worse. These are short intervention outcomes. They cannot establish half-second possession. The player stayed off the ice.

```sh
python -m research.duel.motion response29.npz motion29.json paired.npz duals.npz --device cuda
python -m research.duel.reach battles29.npz contact20.npz arms20 eye27.npz response29.npz reach29.npz reach29.json --device cuda
```
