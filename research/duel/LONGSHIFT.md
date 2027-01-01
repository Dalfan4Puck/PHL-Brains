# Keep playing after the turnover

A defender should be able to win one challenge, turn up ice,
then be the player who has to protect and shoot. Let a single
skater do all four jobs. No restarts after a check or a loss
of control. The first goal or **24 seconds** ends a shift.
Both goalies play the whole time.

## Before assembling the players

Start with the [Shooter](RELEASE.md) on both sides. This is Switch
with the learned release. It can already chase the puck and shoot.
Give the other player **the very same shooting choices**. Add the
[Inside approach](INSIDE.md), the carrier's [escape](ROOM.md)
and the [read of whether the grip is ready](READY.md). These
decisions come from the same Switch and the shared forecasts
must agree exactly. Keep Inside's pursuit when the checker
believes it is beaten. Keep the regular hand movements and
emergency check. The grip forecast observes the requests the
player really made, including any swing on goal.

This is a fixed combination called Two-way. The short Balance and
slot experiments are still running. None of their results can
choose which skater enters this course. Testing a combination
does not establish the benefit of an individual part.

## One additional start from each development game

Use G059–084 and G090–104 as before. Exclude at least 720
recorded frames around each previous [draw](DRAW.md) and
[exchange](EXCHANGE.md) start. Use the ordinary carrier and
pursuer selection rules in [pool.py](pool.py), without looking
at future play. Rotate through a chase, a close battle and a
head-on approach in game order. Take one legal opening from
each game and play **both colours**, giving 82 shifts per leg.
All initial states and seeds must match. The earlier trials
used these games. No test games. No training on these positions.

| Leg | Starts on the puck | Starts checking |
| --- | --- | --- |
| A | Shooter | Shooter |
| B | Shooter | Two-way |
| C | Two-way | Shooter |
| D | Two-way | Two-way |

**Primary comparison.** Does Two-way have more time in control
than its opponent on the 164 shifts against the fixed Shooter?
Compare possession margin to the corresponding side of A
and report the two starting roles separately. Report all goals
and shots on target, actual speed in control, separate sweeps,
long pushes and sharp reversals, checks followed by half a second
of possession, exits, emergency recoveries and separate clears,
and the total time nobody held the puck. Estimate uncertainty by
resampling source games with their colours and both seats intact.

**Reciprocal play.** Against Two-way, compare the change to the
checker C → D and the carrier B → D. Both players tackle and carry
on each shift. Report if the new defender leaves the attacker
less control, and if the attack keeps the puck better against the new
defender. Check whether time in control leads to actual shots.
Show the first and later possessions separately. Flag any pair
where commands or physics differ before a legitimate change and
keep it in the main count. Report the comparison without those
openings as well. A goal that ends the film cannot add unobserved
possession seconds to a player.

Require a positive possession margin against Shooter, no loss of
moving control or clean takeaways over the same roles on A, no
extra sharp reversals, and at least as many goals and shots on
target relative to the opponent as in A. These are development
criteria. The players run in our offline 1v1 sandbox only.

## Repeat the shifts

Use the same two earlier pools as the [draw](DRAW.md) and
[return games](EXCHANGE.md) for the new fixture search. Supply
the arrays and exchange moments for the same 41 games. Generate
the combined player from the published parents, or begin with
the saved player and positions. For the 1v1 environment follow
[the usual setup](REPEAT.md). All output paths must be new.
The first three starts alone use `--count 3` with `--both`.
That makes six plays. To watch them supply their six keys in
the desired order to `shiftfilm`. Leave out `--keys` for the
full draw. The replay uses local data and works offline.

```sh
python -m research.duel.longshift course local/arrays local/exchangePool local/pools long263.npz
python -m research.duel.longshift equip balance239.npz inside186.npz shot99.npz twoway263.npz
python -m research.duel.run long263.npz exchange NIGHT3.npz renewal-6.npz local/raw/longA --both --defender shot99.npz --carrier shot99.npz --seconds 24
python -m research.duel.run long263.npz exchange NIGHT3.npz renewal-6.npz local/raw/longB --both --defender twoway263.npz --carrier shot99.npz --seconds 24
python -m research.duel.run long263.npz exchange NIGHT3.npz renewal-6.npz local/raw/longC --both --defender shot99.npz --carrier twoway263.npz --seconds 24
python -m research.duel.run long263.npz exchange NIGHT3.npz renewal-6.npz local/raw/longD --both --defender twoway263.npz --carrier twoway263.npz --seconds 24
python -m research.duel.shiftfilm long263.npz local/raw both-ends.html --keys 0001-blue 0001-red 0002-blue 0002-red 0000-red 0000-blue
python -m research.duel.recount local/raw local/longscores --sets longA longB longC longD --records-only
python -m research.duel.prefix local/raw/longA local/raw/longB local/longscores/steadycheck.csv
python -m research.duel.prefix local/raw/longA local/raw/longC local/longscores/steadycarry.csv
python -m research.duel.prefix local/raw/longC local/raw/longD local/longscores/twincheck.csv
python -m research.duel.prefix local/raw/longB local/raw/longD local/longscores/twincarry.csv
python -m research.duel.shiftstats local/raw local/longscores report.json
```

The schedule digest is
`ec20112b4ce2caea4e0a473125f8d445914a04ce1ab4c7086ceba782a2f6d14c`.
The opening archive has SHA-256
`232f5853270161c2eef4353385b8e8c63f6bc03258e7bb7a38a8e90fec8161b6`.
For the combined player the digest is
`f7e203c2a392c5a00e5ce311be762173dfbb8d2c3aaee7b306553ec06717e6a0`.

## Reading the clock

Each side's first control is its first unbroken run, even a
brief one. Later control includes all subsequent runs for that
skater. Control, speeds, touches and outcomes come from the
tape at 100 Hz. The separate estimate in the viewer comes from
the player's observations at 30 Hz. Use the [clean recovery and
exit definitions](BREAKOUT.md) without resetting the clock.
Direct checks are counted as events and can recur. A separate
clear needs the beaten skater to create separation, the opponent
to stay off the puck for a whole second and no clean recovery.
The report also counts a shot within three seconds of the start
of a clean recovery if it comes from that same possession or
within 0.15 s of letting go with no opposing possession. This
last measure is for finding examples. It cannot add a goal.

In the first six plays in D, the two skaters had 69.24 seconds
of control out of 144. They averaged 6.38 m/s during that time.
Shift two at 1.49 shows Blue taking the puck from behind on the
backhand and holding for 0.96 s. At 4.35 Red takes it back,
then shoots just over a second later. The puck travels at 29.7 m/s
but misses. At 12.22 in the fifth shift the two skaters are up
against the boards, both touching the puck and neither in control.
There were four shots, one on target and no goals. The examples
are the first three positions played both ways. They cannot
establish an advantage over Shooter.

## A recovery and a clear in the same shift

[Open the 82-shift replay](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-both-ends/two-way-full.html)
and select shift 21, 0020-blue. Both players use the same brain.
At 13.74 s Blue's backhand and Red's stick are both on the puck.
Neither controls it. At 13.92 Blue begins a hold that lasts
2.57 seconds. At 15.90 the skater has cleared the check while
making progress up ice. At 18.00 Blue again breaks up a Red
carry from behind. At 19.10 neither player has the puck. The
second play is a separate clear. It cannot also earn a clean win.

In D there were 218 direct interruptions, 47 clean recoveries
including 22 with the backhand on the disrupting contact,
21 one-second holds and 11 skating exits. Of 89 interruptions
from behind there were 16 clean recoveries, four skating exits
within those recoveries and six separate clears. The other
skater got the puck back within a second without a clean win
on 106 of all 218 interruptions. These are events. Several
can happen in one shift.

Control occupied 930.84 of 1,914.03 seconds. The two skaters
made 208 full sweeps and 58 shots, 22 on target. There were
three goals in total. The player's two seats in this leg are
identical opponents. This comparison alone cannot measure gain
over an earlier brain.

## Against the same shooter

[Put the two players side by side](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-both-ends/two-way-matches.html).
The four tabs change one skater at a time. The film chooses paired
checks, swings in possession margin, finishes and the middle swing
by a fixed rule. The scorecards include **every** shift, even those
excluded from the clip choices. This is recorded CTU play.

Two-way led Shooter by **47.38 seconds of control** and 7 goals to 4
on B and C. The 95% interval for the possession difference per shift,
resampling all 41 games with both colours and both roles intact,
is **−0.28 to +0.89 s**. The mean is +0.29 s. An advantage in new
games is uncertain. In A both opposing seats together have exactly
the same score and control. The comparison below follows those
same seats when they change in B and C.

| In 164 shifts | Shooter in A | Two-way vs Shooter |
| --- | ---: | ---: |
| Own control | 927.83 s | 941.33 s |
| Opposing control | 927.83 s | 893.95 s |
| No skater in control | 1,903.12 s | 1,926.84 s |
| Time in the first hold | 167.76 s | 166.53 s |
| Time in subsequent holds | 760.07 s | 774.80 s |
| Subsequent holds of 0.50 s | 422 | 436 |
| Time moving with the puck | 801.81 s | 823.97 s |
| Speed during control | 6.48 m/s | 6.57 m/s |
| Control in long pushes | 144.44 s | 156.16 s |
| Full sweeps / sharp reversals | 213 / 1,214 | 199 / 1,237 |
| Clean recoveries / held one second / skating exits | 35 / 10 / 5 | 47 / 19 / 11 |
| Checks while beaten / clean wins on those / separate clears | 66 / 11 / 2 | 68 / 17 / 3 |
| Clean takeaways allowed | 35 | 46 |
| Shots / on target / targets against | 60 / 24 / 24 | 57 / 26 / 24 |
| Shots from at least 8 m / placed / corner | 45 / 10 / 2 | 44 / 9 / 2 |
| Mean release speed | 23.18 m/s | 22.88 m/s |
| Shots from a clean win within three seconds | 1 | 1 |
| Goals for and against | 6–6 | 7–4 |

The recovery counts here are **events**, including repeat successes
within a shift. The 25 clean wins by the new starting checker were
in 19 shifts. The 18 in the old seat were in 15. There can be
several time windows in one game.

**What changed when starting on defence?** On A → B the checker
won 19.07 more seconds of possession, conceded 5.02 fewer, and
increased clean wins from behind from 5 to 11.
Its exits went from one to five, sharp reversals from 711 to 671
and goals from 2–4 to 2–3. It took six fewer shots. Watch the
first example on the checker tab. In 0011-blue Red challenges at
7.22 s on the left and 7.20 on the right. Both eventually get the
puck. Only the right-hand version gets a half second within the
first second, holds from 7.58 to 11.51 and skates free at 8.03.
In the second example, 0018-blue, the old skater makes the late
check and exits at 23.45. The replacement is still pursuing.

**And on attack?** On A → C the carrier gained 2.76 s of moving
control but lost 5.57 s of total possession, allowed nine extra clean
wins and lost 14 full sweeps. The 63 extra sharp reversals more than
erased the defensive improvement. Goals went from 4–2 to 5–1. This
is why the player still misses the smoothness requirement.

**When both have learned to check**, changing just the defender
(C → D) raised its own control from 449.39 to 486.32 s. The attacker
still had 444.52 s, up 0.51 s, so the new checker did not reduce this
carrier's total. Its exits rose from zero to four. Opposing shots
on target fell from 22 to 18. The defender's goals went from 1–5 to
1–2. Changing just the attacker against that defender (B → D) gave
it 444.52 s versus 444.56, 18 targets versus 19, 101 full sweeps
versus 97, and goals of 2–1 versus 3–2. **The new attacker has yet
to protect better against the new checker.**

**Early differences.** A → B had 9, A → C had 10, C → D had 10
and B → D had 5. Excluding their union of 17 shifts leaves 65 starts
in each arm. On 130 head-to-head shifts the margin is +67.37 s
(95% interval −0.18 to +1.24 s per shift), recoveries 29 to 42,
sweeps 167 to 160, sharp reversals 975 to 962 and goals 6–6 to 7–4.
The sign of the wrist change depends on these omissions. The full
set remains primary.

### What went in

The game credits all goals. The existing shot test ends a shot on
first keeper contact. For five of Two-way's seven goals the last
attacking touch was a measured shot from 8.75 to 15.85 m out, with
only the keeper touching the puck afterward. Four of those five
were on target by the unchanged projection. For example in 0038-red
the shot is at 2.60, the keeper touch at 3.68 and the goal at 3.96.
See **Carry vs Shooter** and **Finish on the right**. In 0021-red
the attacking skater touched it again 0.56 m from goal. In 0029-blue
there was no recorded attempt by the scoring side and the defending
skater made the final player contact. There were no direct goals on
a Two-way shot before another player touched it. Shooter had two.
A keeper deflection cannot establish shot placement.

### Rebuild the paired review

Unpack the four long archives together using the [release steps](REPEAT.md).
Use new output and cache folders. The first command also creates
the four comparison tables, the prefix checks and `report.json` in
the scores folder. Use this in place of the manual recount above.
The second command lists every goal, the latest measured attempt
if there was one, and the last touches.

```sh
python -m research.duel.shiftpairs local/paired-scores local/paired-cache local/two-way-matches.html --from-tapes local/raw
python -m research.duel.goalpath local/raw local/paired-scores local/last-contacts.json
```
