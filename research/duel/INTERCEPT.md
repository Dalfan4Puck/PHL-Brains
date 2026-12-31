# Can a skater arrive before the puck leaves?

[Late rushes](CHASE.md) show that many missed pokes are wide by more than an extra wrist motion. Teach an earlier approach from the real shifts collected by [both skaters](SPAR.md).

**Prediction before fitting.** Giving the skater feedback on closing usable distance while the rival is still coming through will reduce the seconds spent beaten on a fast carry in the defending zone. Compare with the unmodified Switch defender, including every orientation of all 246 development starts. Also count goals for and against, opponent control, one-second stops ending with us, takeaways and separated clearances from behind, rushing distance, tight checks, time stopped, and wrist reversals. A model that gives up more goals or loses control margin on those shifts does not earn a promotion.

## Training

Use the sampled random decisions and recorded physics, starting with update 19. Only some workers were recording. Keep both views when both learned and count only choices with a matching recording. A missing tape is never a loss or a win. Estimate the effect of a change to lateral skating or drive using the [centered action method](CONTRAST.md). Wrist motion stays with the parent. Require a current opponent control reading of at least 45%, our control under 30%, a low puck 2.1 to 10 m away, estimated rival lead greater than −1.1 m and their speed toward our goal over 1.2 m/s. These criteria enter **before** the move.

At 0.20, 0.40 and 0.75 s after the choice, score the actual contest including goals, continuing possession and emergency clearances. Add a short-term cost when the rival is still attacking and both our body and stick are projected to trail the puck. Estimate the position about a fifth of a second ahead for grading only. Stop the cost on regaining the puck and discourage collisions. Starting geometry is a baseline shared by all actions. There is no motor instruction about left, right, sprint or braking. Hold the ordinary action when the neural estimates disagree. No automatic sprint or poke.

Use completed recordings through updates 96 and 272, then check each on the following 24 and 48 updates. Keep the same action support limits and 250 supported choices as in the standard comparison. Require positive corrected estimates on both the approach label and the original reward at the same decisions. Try the resulting greedy skater in held practice. Go on to the full comparison only for a reduction in dangerous time with at least as good possession margin and no additional goals against.
