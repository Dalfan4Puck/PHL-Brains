# What the numbers mean

**Goals decide a game. Everything else on this page explains how a team got there.** Forwards can help in different ways, so there is no fixed reward for a stick move, a spot on the ice or a kind of shot. If one number gets better and another gets worse, report both.

[Watch a measured shift](https://dalfan4puck.github.io/PHL-Brains/) · [Compare two players](BENCHMARK.md) · [Human ranges](progress/README.md#human-hockey-reference) · [Every training game](phl_brains/ctu/humans.json)

## Read a scorecard

Start with goals for and against on each pair of shifts. Then look at the forward and at the whole team. A forward can help by giving a teammate a better chance.

| Question | Look for | Check on film |
|---|---|---|
| Do we get the puck and keep it? | Less loose time, more control, longer carries under pressure | Parking in a corner, or losing too much speed |
| Do the hands work? | More real moves that keep the puck, on both sides | Empty sweeps and jitter |
| Do we create chances together? | More clean receptions, with control or a shot after them | Safe passes that go nowhere |
| Can we finish? | More shots on frame, better spots, more range, more goals | Shooting into pads or a closed corner |
| Can we survive a loss? | Fewer turnovers, fewer shots and goals against | A forward stuck on the goalie, or a breakaway |

A dash means there was no chance to measure it.

## Measured at 30 Hz, the same for people and bots

[The tracker](phl_brains/ctu/tracking.py) sees only positions and speeds, rounded to the millimetre, from recorded people and from simulated players. It guesses what happened from motion. These are not official statistics and they do not show what a player meant to do.

| Measure | Rule |
|---|---|
| Control | The nearest blade is within 0.88 m of the puck and closer than any other blade by more than 0.12 m. Distance runs from centre to centre in three dimensions. Goalies and fallen skaters can contest a puck. The skater is upright, the puck is below 0.50 m, and it moves less than 8 m/s relative to the skater. Three samples in a row confirm it. Goalies get no control time. This is close control, not proof of contact. |
| Recovered gap | Two confirmed spells of one skater join when at most four samples lie between them, no player controls the puck in that gap, the skater's blade stays within 1.45 m of the puck and every other blade stays at least 0.65 m away. |
| No clear control | Every sample that belongs to neither team. Both teams' control and this time add up to the game clock. |
| Loose outside completed plays | No clear control, minus the flight of completed passes and on-frame shots. A good pass should not look like a lost puck. |
| One-second carry | A control spell of at least 30 samples. A shorter spell does not count against the skater if the clock, a completed pass or a tracked shot ended it. |
| Completed pass | Two teammates control the puck one after the other with at most 60 samples between. The puck moves at least 2 m in a straight line, at 3.5 m/s or more on average. No other blade centre comes within 0.50 m of it. A lucky transfer can qualify. |
| Handle | The blade moves at least 0.45 m relative to its skater within 4–18 samples, and the puck moves at least 0.22 m the same way. A sweep that continues needs a turn of at least 60 degrees or a pause before it counts again. |
| Retained handle | The skater still has control nine samples later. A move cut short by a shot, a pass or the end of play is left out. |
| Hard attempt | The nearest blade is a skater's, within 0.78 m. Around that sample the puck's speed changes by at least 3 m/s. One sample later it moves at 14 m/s or more, over 3 m/s faster than the skater and at least 7 m/s toward the attacking end. Two samples later it is more than 0.90 m from that blade. It starts at least 1 m in front of the goal line and points within 5 m of the middle in at most 2.5 s. One flight gives at most one attempt. |
| On-frame path | Follow the flight until it crosses the goal line, a blade comes within 0.42 m, it turns by about 14 degrees or more, it loses about a third of its speed in one sample, or six seconds pass. Use the last path within 4.5 m and 0.30 s of the line. An attempt with no such path counts as off frame. |
| Placement | The scoring box is 1.7191 m to each side and 1.6039 m high, at 40.25924 m from centre ice. Edge or high means the outer sixth on either side or the top third. A high corner is both. Long range means 8 m or more along the rink. An open middle can still be the best shot. |

### How far to trust these labels

We rebuilt the tracker from this page and compared every call with the recorded stick contacts in training games.

- **Passes are usually real, and many are missed.** Stick contacts support 157 of 191 detected passes in 12 games, and 83% in the other 108. The tracker finds fewer than half of the transfers that contacts confirm. It misses one-touch passes, redirects and long passes near two seconds.
- **The pass count depends on the two-second window.** Moving the window by 10% moves the median pass rate by about 19%. Only compare runs measured the same way.
- **On-frame counts look about 5% low.** A shot stopped before it is 0.90 m clear of the blade is not an attempt. A shot that goes in off the post can count as off frame.
- **One slip is fixed.** The first human reference let fallen players hold the puck. The corrected one drops 152 frames and two passes in 120 games. No median moved by more than a tenth of a point.

[The full check](research/labels/README.md)

### Long stops by the boards

[The movement check](progress/movement.py) looks for a forward who parks. It counts stretches of a second or more within 1.5 m of the boards, over 4 m from the puck and slower than 1.5 m/s. It can also flag a deliberate wait or a fall, so watch the clip.

### Human range

We use packs 1–12 only, at full strength, and start over at every new shift, roster, period or gap. Both teams' counts are pooled inside each game. The range is the median game with the middle half of games around it. The two game builds stay separate, with 58 games on B1572 and 62 on B1692. Do not use these ranges for solo drills or small teams.

The scoreboard can also compare a shift with [similar human starts](progress/WINDOWS.md), 1,488 of them from the 62 B1692 games.

People are not a target. Real games have long neutral stretches that a short attacking start does not. Zero high corners in a short sample says little about aim.

```sh
python -m pip install numpy==2.3.5
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12
python -m phl_brains match reference
```

This recalculates all 120 games and compares them with the saved reference. NumPy 2.3.5 needs Python 3.11 or newer. For a quick look, add `--pack 1 --out local/sample.json` to the last command.

## Measured at 100 Hz, simulator only

The simulator records contacts that human games lack. Keep these counts apart from the 30 Hz ones. They use different rules.

- [Contact control](phl_brains/ctu/score.py) follows one skater's blade contact with an impulse above 0.003 for up to 0.30 s. The puck must stay close, below 0.50 m and moving with the skater, and the skater must stay up. A body, a pad or another blade can end it.
- [Holding the puck](phl_brains/ctu/possession.py) needs eight controlled ticks in a row and bridges gaps of up to 0.25 s if nobody else touches the puck and the skater's blade stays within 1.75 m. A one-second hold needs control in 60 of 100 ticks. Pressure means a rival blade within 1.25 m of the puck or a rival body within 3 m of the skater. A kept sweep needs 15 controlled ticks out of the next 30.
- [Shots on target](phl_brains/ctu/finish.py) start from a contact that sends the puck off at 9 m/s or more. The shot counts if it reaches the box, or if the goalie alone stops it within 6 m and 0.5 s of the goal line, on a path into the box. A block by a skater, a wide shot and a bare post do not count. A post followed directly by a goal does.
- [Hard releases](phl_brains/ctu/release.py) only show speed and first direction.
- [First touches](progress/retrieval.py) count approaches in 1v1. One starts when a skater comes within 3 m of a low, slow, free puck. It is won if that skater's blade is the next to hit it, within 1.25 s. It is kept if 0.20 s of control follows within half a second.
- Blade face time counts ticks of contact on one clear side of the blade. A single touch can last many ticks, and neither side proves a backhand.
- Moving control is contact control at 4 m/s or faster. Board and net time counts every tick the body touches one, even a glancing bump.
- [Team transfers](phl_brains/ctu/score.py) need contact control at both ends, 2 m of travel, at most two seconds and no rival touch between.

All of this is worked out after play. A brain never sees any of it.
