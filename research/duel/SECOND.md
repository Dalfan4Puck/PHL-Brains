# Who gets the next puck?

Look at the [four practice choices](RELIEF.md#four-different-answers).
In two of them the better recovery happens after the first second has
already been decided. A small chance of a return in open ice may be
worth it to get the puck. Near the goal an immediate breakup can be
worth a great deal even without possession.

**Prediction before collection.** The same seven options, judged for
four seconds instead of 1.4, will give our defender more total control
minus the opponent's time in control than leaving the hands alone.
This is the primary measure. Report the first 1.4 s and later play
separately. Check lost rushes and goals against even if the margin rises.

Repeat every training approach with the same players as the follow-through
study. Observe all eight paths including the unchanged repeat. Give the
players 120 decisions after the first opportunity. They make ordinary
choices after the one stroke. Goalie commands are held in this practice.
Allow a goal to end the exercise early. Measure immediate denial, the
second race, later time skating in control, whether an attacker who briefly
came back was eventually dispossessed, and risk near goal. Count a recovery
after a challenge only if Blue or Red as the checker takes at least 50
unbroken ticks within the next 300. Report when the former carrier had
a turn first. A loose puck by itself is never a recovery.

Use the same early stability rules as the [short study](RELIEF.md).
Also require agreement on the goal and no more than a 0.30 s swing in
the full control margin between ordinary repeats. Keep case 484 out,
choose on the practice games divisible by seven, fit on the others.
Keep the 64 natural approaches separate in the report. None of these
are the exchange schedule.

The objective pays for margin, motion while in control, a settled
recovery, and a controlled exit. A late interruption earns most when
the carrier is already past the defender and threatening the net.
Punish goals against, rush time, dangerous loose pucks, reversals,
jerky wrists and time stuck in contact. A real controlled return by
the checker after losing the first race can still earn credit.
Use separate auxiliary predictions for early and late outcomes.
The teacher can see physics after the action. During play the network
only sees the same 159 history features and 50 features per option as
the short study.

Require at least ten real interventions, a larger margin, more time in
control after the first 1.4 s, no fewer full stops from behind, no fewer
clean takeaways, no extra goals against and at most one extra sharp
reversal per ten interventions. Require a positive objective change.
Report a failure. A pass earns a separate check in an active game.
The practice selector cannot prove a match advantage.

## Repeat the lesson

Use the same six inputs as in [the shorter practice](RELIEF.md).
Run every shard from 0 through 39 once. Each attempt includes the
same seven decisions and an extra ordinary repeat. The workers can
restart at a completed batch with `--resume`.

```sh
python -m research.duel.repoke NIGHT3.npz renewal-6.npz route41.npz evade56.npz response29.npz back108.npz rematch120 --record 1 --parts 40 --shard 0
python -m research.duel.denial train rematch120 take120.json take120.npz --device cuda --second
```

The network, clock for the stroke, limits on use, uncertainty penalty
and fallback are unchanged. The weight file exists only if this
course passed. Use the same equip command as the short study with
the new weight file. The four illustrations agree on every early
flag for all 20 plays when read through this longer recorder.
