# Is the puck already ours to win?

In [the two-length lesson](RECOVER.md) a network with only
818 short fitting examples could identify an urgent carry.
It was worse than a constant at recognizing the half-second
hold the original wrist would manage. The protection variant
got enough time back on the second race to motivate a separate
forecast. Keep the seven-action network and its relative scores
fixed. Change only the estimate used to protect a likely hold.

## Prediction before fitting

Use earlier CTU practice from both sides. Take upright skaters
near a low puck, with a rival nearby. Use exactly the player view
at the present decision and one and three decisions earlier.
Train three small networks for 1,600 updates on whole games from
the usual pool. Learn a full 50 uninterrupted ticks anywhere in
the next 140. Also predict a rival hold, getting a touch and
time on the puck during the second race. Score on games divisible
by seven. No shared inputs between the players.

Require improvement in squared probability error over a constant
both in those practice games and when transferred to the unchanged
wrist in the 119 earlier held approaches. Only the latter have
the exact pair of skaters for the challenge. The likelihood of an
already beaten defender remains the same. Keep both thresholds,
every decision cost and the original hockey checks on the 72
longer approaches. This second look was motivated by the outcome
of the earlier check. It is exploratory.

Report the cost of protecting against a likely hold versus using
no protection, both ordinary references, motion and all goals
even on failure. A qualifying player must face the full 246 starts
against Evade with the Pursuit player as reference. On that draw
look for more time with control relative to the other player as
well as more clean wins or useful clears. Reject gains at the
expense of goals against, extra dangerous time or more reversals.

## Earlier ice predicted ordinary holds better than this chase

Fitting used 275,344 decisions, and 44,408 other decisions had
the full 1.4 seconds for a check. The squared error was 0.0979,
down from 0.2409 for the training average. Of 18,902 predictions
above the cutoff, 15,262 reached a half-second hold. The same
hold can occur in many overlapping windows.

The rate of successful unmodified recoveries was 40.2% in this
comparison and just 10.1% in the check against Evade. There,
squared error was 0.1017 against 0.0908 for the local constant
and 0.0961 for the previous estimate. It is a poor reason to
veto a challenge. In the separate four-second evaluation the
veto changed just one decision from the earlier method, leaving
nine interventions. It also gave up one full stop. Margin
improved by 3.08 s against the first control and 3.43 s against
the second. No goals for and two against in all three. Do not
equip this forecast.

```sh
python -m research.duel.winchance local/duel/ordinary203.json local/duel/ordinary203.npz local/duel/practice local/duel/feet11 local/duel/wrist11 local/duel/stepIn local/duel/pressure local/duel/escape local/duel/reach17 local/duel/rigs --device cuda
python -m research.duel.takeback local/duel/follow112 local/duel/rematch120 local/duel/reserve203.json local/duel/reserve203.npz --device cuda --chance local/duel/ordinary203.npz --trace local/duel/reaches203.npz
```
