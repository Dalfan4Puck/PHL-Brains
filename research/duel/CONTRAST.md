# What did the choice itself buy?

**Prediction, before this fit.** When a player is about to steal the puck or get checked, the direction of a small wrist shift will matter more than its average effect across a shift. A neural model trained on the randomized [sparring](SPAR.md) logs should find some of those opportunities without taking over every move. The main development match measure is the change in own control time minus the rival's with just one skater changed. Include all starts, both orientations and all goals.

## Practice first

The logged player had three independent draws. One chose lateral skating, one chose drive and one chose a small change in stick aim if in range. Each could leave its part of the action unchanged. Learn the effect of changing one of the three now, averaging over the other two as played. Reconsider on a read of changed possession or after six decisions at most. Keep the original bounds, gates and shaping of the movement.

Fit on updates 1–24, 1–96 and 1–272. Check each frozen fit on the next 16, 24 and 48 updates respectively. Count from one for the first **completed** update. Every check uses later randomized shifts. Source positions can recur within training, so each check measures a different sample of actions, including against evolving opponents. It does not show transfer to new games. Keep every seventh training game completely separate for that.

For each interval of a decision, spread the interval's observed net reward uniformly over its duration. Discount the rest of the shift on three physical time scales of 0.25, 0.65 and 1.6 seconds. Use a 1:2:1 weighted mean. A goal or the actual end of a practice shift stops credit. No credit flows from the other player's log or the following opening. The original reward counts both sides' moving possession, steals, a sustained stop, a clearance when beaten, goals and the cost of stalling or jitter. The training file only stores a total for each interval, so the position of a reward within that interval is approximate.

A neural baseline learns the expected return before each decision. For each control, subtract the probability of each choice from the indicator for the sampled choice. Its expectation is zero at this state. Predict the remaining return from the sum of these centered indicators times learned effects, masking unavailable controls. The networks use only the pre-action observation features. Four fits with different dropout and practice game weights vote. Permit at most one override per decision. Require a positive predicted gain above 0.010 reward units after subtracting one between-fit standard deviation. Disagreement is a caution, not a confidence bound.

For the later shifts, compare the recommended change with leaving that control alone. Include contributions from every supported recommendation, even when neither action was played. Use the logged probability of each option, and correct the predicted contrast with the prediction error times the difference of the two inverse-probability indicators. Require both probabilities to be at least 0.03. Report how many were unsupported. Include an unadjusted estimate, the action counts and clustered intervals resampling whole source games. The draws are independent conditional on what the skater saw, but the next action and opponent can react to what happened.

Only take a model with a positive estimated contrast on at least 250 supported decisions into separate held practice. Compare with Switch on the same 40 starts in both colours and both initial roles as in sparring. Go to full comparison only after a gain in possession margin without more goals against in practice. Log a failure as well as a win. A local advantage under randomized continuation is no guarantee the greedy player will work.

## The first recommendation failed in play

Across the next 16 updates there were 19,903 decisions. The model proposed 11,922 changes and 9,171 of them had support under both action probabilities. It expected +0.0904 practice reward per change. The probability-corrected gain was only +0.0031 with a 95% interval of −0.0215 to +0.0264. The long horizon alone was slightly negative (−0.0006). The point estimate met our rule for a practice trial. The interval allowed harm.

In the [paired practices](SPAR.md) control margin fell by 1.59 s for the initial defender and 25.39 s for the initial carrier across 80 starts each. The defender had two fewer clean takeaways and conceded another goal. Keep Switch. The [wrist check](WRIST.md) investigates whether some of the useful changes are being lost in the skating decisions.

```sh
python -m research.duel.contrast train local/duel/rally63 local/duel/c024.npz --updates 24 --device cuda
python -m research.duel.contrast check local/duel/rally63 local/duel/c024.npz local/duel/c024.json --through 40 --device cuda
python -m research.duel.spar local/duel/switch22.npz local/duel/c024.npz local/duel/use024.npz
```
