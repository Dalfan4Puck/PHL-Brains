# Can the next stride win a loose puck?

Switch skates toward the puck well at range but fails to recover many checks. After 40 updates the challenger sprinted more in many chases and travelled toward the puck much more slowly. We saw this on the first 47 held practices. Just running faster is a poor target. Skating across the puck can be sensible.

**Prediction, before fitting.** Specialize the next decision to a loose puck. Fewer wrong approaches should produce more moving recoveries and a better control margin on the same defending shifts. The primary result is own control time minus the rival's on the 246 exchanges. Keep the original skater as an active choice. Show changes in total own time, time far from loose pucks, pairs of clean takeaways, one second stops, fast beaten rushes, clearances from behind, stickhandling, speed and goals. Also test the same change on the initial carrier. No new game score.

## Learning

Use the actual randomized pushes of [both skaters](SPAR.md). Only act on the player's own estimate that neither skater clearly has the puck, when it is low and within ten metres. Evaluate a single change of drive or lateral input, including leaving the ordinary player alone. Keep the regular wrist and don't replace an ongoing carry. Reconsider the stride every six decisions at most, sooner if the player recognizes possession.

Measure three things **after** the decision on the 100 Hz tapes.

1. The next 0.75 s of our control minus the opponent's. Include a bonus for playing in motion and a cost for leaving a fast opponent behind us. Account for goals in both directions.
2. Actual approach to the loose puck. Use how much closing speed improves while a loose puck is beyond stick reach. Also give credit for braking from the wrong direction. No credit just for sprinting. Do not charge the player for the travel of a released shot or for a puck the opponent now owns.
3. Realized possession time on its own. This is the check on whether the dense feedback helps or just makes for a better-looking approach.

Predict effects on all three, with an extra representation of the proposed skating direction in relation to the moving skater, puck and other player. Differences from the ordinary action drive the choice. Only the delayed observations and regular skater's proposal enter the player. Keep everything about the actual outcome on the teaching side.

Use every recorded shift in updates 19–96, then separately 19–272, of the original course. Correct the estimates using probabilities from each randomized choice on the subsequent 24 and 48 updates respectively. Use the [existing overlap and game clustering rules](CONTRAST.md). Only try a player on reserved practices with at least 250 supported changes and positive estimates for control time, overall play and the original practice reward. Take it to the exchange schedule only if control margin increases in defending practice without extra goals against or more time lost far from the loose puck. Show both the full schedule and a sensitivity check on matched openings. The two arms have the same starts and goalie pair. No evaluation games enter learning.
