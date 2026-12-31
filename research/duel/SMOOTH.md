# Can a hard poke stay smooth?

On the first 472 usable training approaches in the short follow-through
exercise, trying the through stroke everywhere produced 47 full stops
from behind against 15 for the ordinary defender. It also caused 136
rapid reversals against 20 and just 7 clean recoveries against 17.
This is a comparison of forced choices. A defender can't know which
one wins until after it plays. Of the 90 starts with a new full stop
available, 74 allowed one without another rapid reversal. Only nine
also kept the mean change of wrist speed within 0.5 of ordinary play.

## Prediction before changing the mechanics

A wrist that can accelerate over two decisions but has to slow down
to reverse should reduce rapid reversals **per attempted checking
stroke**. Compare the six alternatives with the unrestricted versions
and show mean change of wrist rate, actual stick travel, direct and
clean interruptions, stops, returns, possession margin and goals too.
Keep the unchanged option exactly as before.

Use the same 1,143 training approaches, order, game split, seven
options, six-decision limit and two ordinary plays as in
[the first study](RELIEF.md). The new proposals limit the change of
angular movement in the pitch and yaw plane together. Normalize the
two axes by their original per-decision limits. Allow the vector
of rates to move up to 0.70 in those units in one step. From rest,
a full single-axis movement can be reached in two steps. This is
a chosen mechanical constraint, not a measured human limit.
Do this **before** predicting where the blade will arrive so the
neural selector sees what it can actually request. Keep roll,
skating and the controller outside the intervention unchanged.

For a paired motion check use only training starts valid in both
studies. Include all six alternatives irrespective of outcome.
Count all training approaches, rejected repeats and opportunities
separately. The original measures count two actions beyond the end
of a full sweep, including the handoff back to the ordinary player.

For a player, train the same neural selector on the new actions.
Use the previous held practice tests for full denials, controlled
recoveries, clean checks, control margin, goals and reversals. Stop
if these fail. If two versions qualify prefer the one with fewer
added reversals per active attempt, then more controlled recoveries.
A new match with active goalies is still necessary. Keep game 7
and the other held games out of learning and exclude case 484 as
before. No game or release motor settings change.
