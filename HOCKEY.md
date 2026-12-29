# What counts as better hockey?

**Win more play against the same opposition.** Use human games to see how the team gets there. We want a skater who can recover a puck, control it at pace, create a useful pass, finish an opening and defend the counterattack. We also want teammates with different strengths. Two skaters can help the team in different ways.

[Watch a measured shift](https://dalfan4puck.github.io/PHL-Brains/) · [Challenge](CHALLENGE.md) · [Run the ladder](SANDBOX.md#choose-the-ice) · [Paired scoring](BENCHMARK.md) · [Human data by game](phl_brains/ctu/humans.json)

## Read a scorecard

Start with the **goals for and against** on each paired start. A real goal counts once, regardless of how pretty it looks. Then check these questions. Examine both the candidate forward and the full team. The changes a forward makes can give a teammate a better chance.

| Question | Evidence to look for | Failure to check on film |
|---|---|---|
| Can we get and keep the puck? | Less loose time, more controlled time, longer carries under pressure | Parking it in a corner or losing too much speed |
| Do the hands work consistently? | More substantial moves with continued control, successful sequences on both sides | Empty sweeps and rapid jitter |
| Are we creating chances together? | More clean teammate receptions, continued possession and shots after passes | Safe passes that leave the team pinned in its end |
| Can we finish? | More shots reaching the target, better placement, range and goals | Contact at the pads, wide blasts or aiming at closed corners |
| Can we survive a loss? | Fewer turnovers, fewer opponent targets and goals after a give-away | Getting stuck on the goalie or leaving a breakaway |

These are diagnostic measurements. There is no fixed reward for a stick motion, area of the ice or kind of shot. An improvement in one column can hurt another. Report that trade-off with the number of chances and a replay. A dash means no opportunity.

## Compare to people at 30 Hz

On the [scoreboard](https://dalfan4puck.github.io/PHL-Brains/), switch between similar PHL starts and full games. Watch a paired human clip via **Compare with a human**. The [short-window method](progress/WINDOWS.md) measures 1,488 segments from the same 62 B1692 training games. The independent units are games. A keeper contact on the shot map indicates an estimated incoming path. Goals directly credited to a shot are listed separately from all other finishes.

[The tracker](phl_brains/ctu/tracking.py) uses the same millimetre-rounded body, blade and puck state on recorded humans and simulated players. A replay lacks exact impulses, intentions, native score events and some fast motion. These are conservative estimates. They do not replace official game statistics.

| Measure | Definition |
|---|---|
| Control | The nearest active blade is within 0.88 m and leads the second closest by over 0.12 m. Its skater is upright, the puck is below 0.50 m, and horizontal puck speed relative to the skater is below 8 m/s. Require three consecutive samples. Goalies can contest a puck but receive no skater control. |
| Recovered gap | Rejoin up to four uncertain samples between confirmed spells of the same skater when no other player has the puck, the skater stays within 1.45 m and another blade stays at least 0.65 m away. |
| No clear control | Frames assigned to neither team. Each side's controlled time and these frames add up to exactly one game clock. Includes pressure, airborne pucks, free pucks and some goalie play. |
| Loose outside completed plays | No clear control, excluding the measured flight of completed passes and on-frame shots. A good outlet should not look like a loose-puck mistake. |
| One-second carry | A control spell lasting 30 samples. Exclude shorter spells cut off by the clock, a completed pass or a tracked shot near the end. |
| Completed pass | Consecutive spells of different teammates, within two seconds, at least 2 m of net travel and mean progress of at least 3.5 m/s. No third blade may be within 0.50 m during the gap. An incidental transfer can qualify. Some tips, one-timers and very short passes are missed. We report counts and rates because intended attempts are unknown. |
| Handle | A blade moves at least 0.45 m relative to its skater over 4–18 samples in any direction. The puck must move at least 0.22 m along the same direction in that frame of reference. A continuing sweep needs a direction change of at least 60 degrees or a pause to earn a new move. |
| Retained handle | The skater still controls the puck nine samples later. Censor a move cut short by a tracked shot, completed pass or end of play. Show both count per game minute and success per qualifying move. Also report intensity per ten controlled seconds. |
| Hard attempt | A near-blade puck changes horizontal velocity by at least 3 m/s, reaches 14 m/s and exceeds skater speed by over 3 m/s. Require separation, at least 1 m of shooting depth, at least 7 m/s toward the attacking end and an initial projection within 5 m of center in at most 2.5 s. |
| On-frame path | Follow the original flight until contact, a sudden direction or speed change, the plane or six seconds. Use the last path within 4.5 m and 0.30 s of the box, or interpolate the crossing. A projection uses the measured velocity and gravitational drop, floored at ice level. Blocking or deflection can prevent measurement. |
| Placement | CTU S5 scoring plane at ±40.25924 m, half-width 1.7191 m, height 1.6039 m. Edge or high means the outer sixth on either side or the top third of the box. A high corner satisfies both. The long-range count requires 8 m or more of shooting depth. An open middle can still be the best shot. |

**Human range.** We use only packs 1–12, full-strength intervals and distinct training games. Reset at every shift, roster, period or offset break. Pool both teams' counts inside each game. Divide a count by two team-minutes per minute of play, or by its opportunity count. The human comparison is the median and inclusive 25th–75th percentiles across games with a denominator. [Per-game counts and pooled rates](phl_brains/ctu/humans.json) are separate for 58 B1572 and 62 B1692 games. No league-wide target is assigned to a solo drill, a power play or a small team.

On B1692 the median game had **68.5%** loose time outside completed plays by this strict definition, **8.41** retained handles per team-minute and **66.0%** retention per qualifying handle. **33.0%** of hard attempts were tracked on frame. Continuous games have more neutral time than selected attacking starts. Use ranges to ask questions, not as quotas. Zero corners in a short sample says little about placement skill.

### Long stops by the boards

The [movement check](progress/movement.py) measures one forward per entry on the recorded 30 Hz positions. Count at least 30 consecutive samples within 1.5 m of the rounded boards, over 4 m from the puck, moving slower than 1.5 m/s over the previous 0.1 s. Count the entire qualifying interval. It excludes short turns and most battles near the puck. It can flag a deliberate wait or a fall. Click the seconds under **Review the starts** to see the longest such stop. Check the 100 Hz view for actual board contact. These times can differ.

### Rebuild the reference

```sh
python -m pip install numpy==2.3.5
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12
python -m phl_brains match reference
```

The last command recalculates all 120 training games and compares them to the committed [reference](phl_brains/ctu/reference.py). For a small check use `--pack 1 --out local/sample.json`. Supply `--dir PATH` to use a different cache. No game, model or GPU is needed. Packs 13–15 remain outside this calculation.

## Diagnose contacts at 100 Hz

The simulator has information the human recording lacks. Keep these counters separate from the 30 Hz comparison.

- [Contact control](phl_brains/ctu/score.py) follows one skater's unique blade impulse above 0.003 for up to 0.30 s. It requires proximity, low slip and an upright carrier. Body, pad or competing contact can end it. Contact share divides a team's ticks by both teams' controlled ticks. Solo divides by its own attempt clock.
- [Retention](phl_brains/ctu/possession.py) requires eight consecutive controlled ticks to confirm a spell. It bridges up to 0.25 s of uncontested close recovery. A one-second hold requires at least 60 of 100 ticks in control. Pressure means an opposing blade within 1.25 m of the puck or a body within 3 m of the skater. A retained sweep needs at least 15 of the next 30 controlled ticks within the spell. The forward's pressure and motion counters help distinguish a moving carry from standing still.
- [Shots on target](phl_brains/ctu/finish.py) start from an isolated impulse and a separated puck moving at least 9 m/s with a material velocity change. Follow the flight to the scoring box, goal or obstruction. An intercepted puck counts when the opposing keeper is the only contact near the goal and its last incoming trajectory projects inside. This estimates a save. A skater block, wide attempt or bare post is off target. A post followed by a direct goal still counts. Close shoves can score on the scoreboard without qualifying as shots.
- [Hard releases](phl_brains/ctu/release.py) provide an additional speed diagnostic. An initial horizontal projection toward the net does not establish where the puck finished.
- **Blade face time** uses [contact normals and the rolled blade axis](phl_brains/ctu/host/Lineup.cs) with the skater's handedness. At 100 Hz we count ticks with an impulse over 0.001 and one clear face. Ambiguous contacts stay unclassified. These are seconds of contact. A single touch can span many ticks. Neither puck side nor where the player aimed proves a backhand.
- **Movement** shows control at 4 m/s or faster and active sprint time. Board and net time counts ticks when the body touched those obstacles. A glancing bump counts too. Review the replay before calling it a stall. Longest sequence counts consecutive retained blade moves in one control spell.
- [Team transfers](phl_brains/ctu/score.py) use actual contact control, travel of at least 2 m, a two-second window and no intervening opposing contact. Counts differ from replay-based pass estimates.

All event extraction happens after play. Outcome labels, upcoming frames and reference scores are unavailable to the competing brain.
