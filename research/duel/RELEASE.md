# Can the checker get there before a real shot?

Switch played the slot approaches 152 times against itself with both house goalies. The side near the opposing net scored three times, with zero credited shots. The defender should have to prevent a release as well as a carry over the line. Teaching a skater to hang onto a puck for its own sake can make it miss good shooting chances.

**Prediction before integration.** Let Switch use the existing [Carrier](../carrier/player.py) shot choice, leaving its ordinary skating, pickup, checks and stickhandling in place. Expect more **shots on target by the attacking side across all 152 shifts**. A swing is only a decision. It gets no credit unless an actual shot meets the [CTU separation test](../../phl_brains/ctu/finish.py). Report goals even without a release, releases on target, placement, saves, shots from at least eight metres out, measured release speed, both control times, takeaways, last chances and rapid reversals. Count over each shift, keeping every empty, loose or failed approach. Check for early input or physics differences.

Start with the same opponent, game histories, seeds, orientation pair and goalies as the [slot comparison](SAFE.md). Run a separate pair changing only the defending player to the already trained safety defender in each matchup. The attacking label means the team attacking that net. It may start without possession. Measure the defender's clean takeaways and goals allowed against **each** attacker, keeping losses in view. Both sides can keep playing after a turnover.

The [Finish](../../examples/finish/README.md) and [Drive](../../examples/drive/README.md) models were trained on other studies. We are testing transfer to a two-way neural player. The keeper estimate uses the normal delayed observations. The wrist observes the applied command, enforces the existing one-step bounds on roll, pitch and yaw and returns control to Switch. Normal CTU match interpolation stays on. A short play can end before the blade gets through the puck. Practice performance on an empty sheet cannot tell us how often the opposing skater will beat it to the puck.

**Decision.** Count a release improvement only if shots on target increase against the original defender. For a longer series also require at least as many goals, no more against, and at least 90% of Switch's moving control. A failed release can still be useful for studying a check. Do not promote a player solely for changing shot selection. All starts are public development positions. No change to the league score.

## A shot is possible. It costs possession.

Each column includes 152 six-second starts with both sides played and
both goalies active. Count the player attacking the slot, including any
period where the other team has the puck. A and B use the original
Switch attacker. C and D add the shooting option. B and D face [Safety](SAFE.md).

| Attacker measurement | A | C | B | D |
| --- | ---: | ---: | ---: | ---: |
| Goals for and against | 3–0 | 6–0 | 3–0 | 3–0 |
| Changed swings | 0 | 46 | 0 | 45 |
| Actual shots | 0 | 12 | 0 | 9 |
| On target | 0 | 4 | 0 | 2 |
| Placed | 0 | 1 | 0 | 0 |
| Corners | 0 | 0 | 0 | 0 |
| On target from at least 8 m | 0 | 0 | 0 | 0 |
| Shots ending in a goal | 0 | 1 | 0 | 0 |
| Mean release speed in m/s | — | 22.45 | — | 21.25 |
| Control in seconds | 157.57 | 121.42 | 155.04 | 120.12 |
| Moving control in seconds | 125.08 | 99.36 | 125.51 | 98.22 |
| Rapid reversals | 196 | 289 | 197 | 274 |
| Escapes | 22 | 16 | 24 | 18 |

The primary shot measure rose. Against Switch the paired difference
was +0.026 targets per start with game-cluster interval +0.007 to
+0.048. Five new goals came with two goals lost. The attacker missed
the moving control requirement against both opponents. Even stopping
both plays at the shorter duration in each A–C pair, it fell from
116.72 to 96.96 s. More endings do not explain the cost. Seven pairs
in A–C and five in B–D differed before a legitimate change of input.
No such pair produced a credited shot or a goal. Keep the shot motion
as a training opponent. Do not promote the whole choice policy.

**0066-blue** shows a real forehand release 2.49 m out at 27.07 m/s.
**0067-red** hits the frame at 29.06 m/s. **0046-blue** travels at
30.68 m/s from 11.75 m out and reaches the goalie but its projected
path is off target. **0075-red** gives the puck away just before the
second attempt. In C every shot was within a changed movement. Timing
alone cannot assign cause.

Five C goals lack a release ending in a goal. Two follow a keeper touch
on an on-target shot, one comes a tick after the scorer ends its track
at the goal plane and two have no credited shot. Calling all five
walk-ins would be wrong. Keep both counts. Future work should measure
which attempts the opponent can interrupt and when to [let the first
chance go](TIMING.md).

```sh
python -m research.duel.threat local/raw/slotC --show
python -m research.duel.threat local/raw/slotD --show
```
