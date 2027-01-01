# Win the race to the puck from behind

Out of 153 [chases](CHASE.md) by A in the exchange schedule there were 13 direct checks. The blade stayed wide in 107 cases, with the defender's body also distant in 99. A correction at the wrist alone has little time left to work. Test **what the feet could have changed on the same rush**. Unlike the [sampled skating study](INTERCEPT.md), in this practice we can play all seven alternatives from a shared approach.

**Prediction before collecting starts.** Learning which turn or burst to use before a danger develops will reduce time spent beaten on a fast opposing carry within 25 m of goal. Compare the initial defender with Switch in the 246 exchange starts, both colours and both active goalies. Check time controlling the puck and opponent control, time stalled, direct checks won, half-second takeaways, emergency recoveries and separated clearances, full moves, wrist reversals and goals in both directions. Fewer dangerous seconds at the expense of possession margin or more conceded goals counts as failure. Prefer a defender who can get the puck back.

Take real rushes from the 35 development training games. Pick by current location, projected approach and opposing speed without using future outcomes. Use at most 60 positions per game and a 0.75 s minimum separation. Withhold those training games divisible by seven. Start the two regular players and compare seven choices for the defender at the first visible threat, including a duplicated original. Let both skaters react and the wrist read the play. Interrupt immediately when the carrier loses clear control or the defender gets close enough to use its stick. End a skating adjustment after at most nine requests. Grade the next 1.5 s. Require aligned approaches and comparable unmodified references. The goalie inputs are fixed only here.

Teach a neural selector with a short learned skating forecast for each choice. Score real returns, movement, penalties for allowing a fast beaten rush or a chance on goal, clean checks, sustained control, and emergency releases. Include a smaller cost for remaining beyond reach against a fast carrier. Keep a zero intervention option for every approach. Only try a player that changes at least ten held decisions, increases control margin, allows fewer dangerous ticks, earns at least as many clean takeaways, avoids a larger goal deficit and has positive average value. Report the ordinary reference alongside any qualifying selection.

## What a single early stride could change

The 1,852 approaches produced 1,731 trials. After 191 unstable
repeats there were 1,321 training examples and 219 from the five
separate practice games. The one nine-model fit changed **27 of
219** first strides. Over the following 1.5 seconds, on all 219
starts combined, dangerous rush time dropped from 73.17 to 72.52 s.
Own control fell from 11.01 to 10.46 s and opposing control fell
from 220.47 to 220.39 s. The defender made 17 direct checks instead
of 19. Both players had two clean recoveries and two emergency plays
in the defending seat. Both lost 0–2. Neither separated a clearance
from behind. Stalled time increased from 2.91 to 4.31 s. The new
policy lost 0.47 s of control margin, so it stays out of matches.

A limitation of these choices is visible **even with the answers**.
Of the 219 starts, only **one** offered a clean win on any of the
six changed strides that was missing on the original one. Eleven
offered a new direct check and two a new clearance from behind.
In the training split 25 of 1,321 offered an additional clean win,
60 a check and three a clearance. Those counts are ceilings for
this one decision and short follow-up. They provide no deployable
rule. A defender who catches the puck still has to choose what to
do with the blade as the two players get close.

```sh
python -m research.duel.race arrays race83.npz
python -m research.duel.turns night-3-brain.npz renewal-6.npz switch22.npz switch22.npz race83.npz chaser83 --rush --seed 573911
python -m research.duel.avoid chaser83 stride15.npz step83.npz step83.json --device cuda --rush --seed 517822
```

For the collection above use `--parts 20 --shard k` for k from 0 through 19.
