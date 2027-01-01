# The first stride after a poke

In [the reply exercise](FOLLOWUP.md) the defender took 11.60 seconds
from the attacker but kept only 1.07. In the [return films](RECLAIM.md)
a skater could make a good second tackle and get credit in the same
second as a bad first one. Can the player learn to get to the loose puck
**before** the other skater recovers?

## Plan before fitting

Use both of the 3,400-start [continuation banks](RECLAIM.md). The
earlier lesson scores the whole 1.5 seconds. The new one gives a
separate signal for taking the first stride **and keeping the next
touch**. Score a full second from the decision, even if the skater
misread the check. Measure the continuous stretch in hand before
the other side gets it, then every tick up to 1.5 seconds. A poke that
eventually leads to a counterattack gets credit for that later gain,
without retroactively calling it a clean steal.

Every candidate faces the same moving opponent, the same actions
and the same controller as the [original](RECLAIM.md). The player
can estimate either that it interrupted a carry or that it just
lost one. A first hold counts for whichever player is learning.
When the learner thinks it made a check, also report a recovery
from the **actual impact**, requiring eight earlier ticks of rival
control, no intervening return and 50 straight ticks during the
next second. Only count one full second of safety when followed
that long. A later recovery after a rival touch is separate.
There is no reward just for a poke, sprint or contact.

- Train on games 1–40 except every eighth and seventh game. Use only
  games 7, 14, 21, 28 and 35 to check this fit. Keep both seats of
  every opening together. The earliest four shards in the first
  bank lack the new physics clocks. List all missing clocks, remove
  those cases from this exercise and retain them in the original.
- Keep the same repeat stability checks. In addition, the recorded
  impact time and ownership through the last observed tick must agree
  across alternatives. Do not use the outcome to filter the choices
  available when the skater is playing.
- Fit one ensemble of seven networks for 430 updates. Compare the
  expected gain with the original action, subtract 0.55 times the
  spread and require a gain above 0.030. Keep the original input
  whenever the model is unsure. Use the same actor and six-request
  maximum. Neither player sees trial outcomes or a contact flag.

**Prediction.** More own seconds before the next opposing grip,
while increasing total moving possession and total control margin.
Require all three against both ordinary runs, with at least 100
eligible decisions and 20 actual interventions. No fewer clean
recoveries from observed checks, no extra goals against, no lower
goal difference, no additional abrupt reversals. Report the two
estimated roles separately. If both models pass, prefer the one with
more early control on common decisions. A useful answer still needs
fresh shifts against a fixed player, in both starting roles, with
the responding goalies. The held five games are used for development
and have been seen in earlier experiments.

```sh
python -m research.duel.firststride after93 other95 firststride.json firststride.npz --device cuda
python -m research.duel.regrip equip switch22.npz firststride.npz intent59.npz collect.npz
```
