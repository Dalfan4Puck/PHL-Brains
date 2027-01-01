# Defend the crease and play on

In [the slot](SLOTREAD.md) the Safety model conceded three
goals and two shots on target to Shooter. Inside conceded five
and four. Safety won two fewer clean takeaways. What if a
skater could challenge the opponent early **and** choose
between protecting the puck and knocking it out of danger
when beaten in front?

## Prediction before equipping

Give [Two-way](LONGSHIFT.md) the trained [Safety](SAFE.md)
choice near its own net. Call this skater Cover. The single
change is a learned decision about which movement to use, if
any. It can check the puck to either side, pivot, brake or
change direction. No guaranteed clear, prescribed side or
message from a goalie. Its original shot and carry choices
remain available. The stability model records what the
skater really did. Neither side knows the other player's
name or current requests.

Use the same 76 natural development positions from [the slot
trial](SAFE.md) in both directions, six seconds or the first
goal, with real-time decisions from both skaters and both
goalies. In G, Two-way plays itself. In H, only the opening
defender changes to Cover. The same opponent shoots and takes
back possession in each game. Keep every start including
attacks without a shot, early divergences and shifts without
a check. Repeat any early divergences and show that sensitivity.

Expect **fewer goals against**. Require no extra opposing shots
on target, no loss of control margin or clean takeaways or the
sum of recoveries and separate clears from behind, no more
rapid reversals and no worse goal difference. Track moving
control, sweeps, shots for, pressure and the result of checks.
An exit from danger is distinct from a controlled breakout.
One skater can still play a loose puck into its own goal.

Cover reuses the weights of two frozen models. This is one
integration experiment. The development positions have already
been used to test the parts separately. Neither position nor
outcome is used in the controller. All practice and games
remain offline.

```sh
python -m research.duel.netcover twoway263.npz safe41.npz cover286.npz
python -m research.duel.run slot41.npz angle NIGHT3.npz renewal-6.npz local/raw/slotG --both --defender twoway263.npz --carrier twoway263.npz --seconds 6
python -m research.duel.run slot41.npz angle NIGHT3.npz renewal-6.npz local/raw/slotH --both --defender cover286.npz --carrier twoway263.npz --seconds 6
```

## Fewer goals against and the same number of takeaways

[Watch the seven pairs](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-both-ends/cover-the-crease.html).
They include every changed goal, both colours of a fourth opening,
a new poke and a missed check. Both goalies played in all 304 shifts.

| Opening defender on 152 shifts | Two-way | Cover |
| --- | ---: | ---: |
| Goals for and against | 0–5 | 0–2 |
| Shots against / on target | 14 / 4 | 12 / 2 |
| Own control / moving | 284.11 / 242.58 s | 293.71 / 250.86 s |
| Opponent control | 115.20 s | 113.23 s |
| Unclaimed | 491.22 s | 494.49 s |
| Control in long pushes | 54.87 s | 51.34 s |
| Checks / clean wins | 28 / 11 | 27 / 11 |
| Sustained wins / skating exits | 5 / 2 | 5 / 2 |
| Checks while beaten / separate clears | 16 / 1 | 16 / 1 |
| Full sweeps / abrupt reversals | 66 / 319 | 65 / 323 |

The margin rose by 11.57 s. Only 27 pairs differed. On the
other 125, the physics and commands agreed all the way. Three
of the 27 drifted before a different command could have mattered
(0015-red, 0024-red and 0070-blue). Dropping those or replacing
each with fresh runs of both players gives the same margin gain
of 11.70 s and the same reduction from five goals against to two.
The 95% interval for the change in own control per start,
resampling games, is −0.03 to +0.16 s. With only three changed
goals, more games could easily change this result.

**The first decision matters.** On 0066-blue the first difference
was Red braking at 0.07 s. On the right Red kept control from
0.09 until the end. On the left Red gave the puck back and Blue
put a shot on target at 4.04. On 0018-red Blue added sprint at
0.47. Both sticks reached the puck again at 1.12 only on the
right. On 0044-red the old player made a backhand check at 0.80
then carried toward the wrong net. The new one braked and changed
its stick angle earlier. Neither the opening position nor a shot
credit alone explains the three changes.

**The hard part remains.** Red won the first battle on both
versions of 0053-blue. On the left it came away with the puck at
0.27. Much of that was a push. On the right it needed until 1.34
for a sustained grip. The same change worked better in the other
colour. Cover missed the smoothness requirement. It stays a
candidate, with no evidence here for an increase in clean wins.

### Rebuild every comparison on this page

Use the [recordings](REPEAT.md) from the same release. No game
installation needed. Leave both output folders empty and new.

```sh
gh release download mentor-both-ends -R Dalfan4Puck/PHL-Brains -p slotG.zip -p slotH.zip -D local/downloads
python -m zipfile -e local/downloads/slotG.zip local/raw
python -m zipfile -e local/downloads/slotH.zip local/raw
python -m research.duel.creasereel local/slot-scores local/slot-cache local/cover.html --from-tapes local/raw
```

For the sensitivity check, extract `crease-repeats.zip` into
`local/raw` and use

```sh
python -m research.duel.sensitivity local/raw local/slot-scores local/raw/coldcover294 local/slot-repeat --slot --only netcover
```
