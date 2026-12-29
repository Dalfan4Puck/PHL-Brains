# Did the puck actually go in?

**Drive scored 52 quick, hard goals to Pulse’s 27 in 492 empty-net approaches.** It improved that count in each of the eight games supplying the starts. Total goals were 120 to 105. The overall goal advantage is still uncertain.

[Watch the blade pull a shot wide](https://dalfan4puck.github.io/PHL-Brains/flight/?start=22) · [Quick goal](https://dalfan4puck.github.io/PHL-Brains/flight/?start=12) · [Pulse wins this one](https://dalfan4puck.github.io/PHL-Brains/flight/?start=44&model=pulse) · [Download the recordings](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-flight-v1)

**Next experiments** · [When to shoot in 468 attacks](ATTACK.md) · [Make a harder, quicker release with Snap](../../examples/snap/README.md) · [Face a moving goalie](GOALIE.md) · [Watch Drive choose a swing](https://dalfan4puck.github.io/PHL-Brains/flight/goalie.html?row=229&left=2&right=0)

| | |
|---|---|
| Status | Better quick releases in this drill. Open against defenders and goalies |
| Checked | Goals [recomputed by CLAUDE-SWARM](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8194858143) from the seven recordings with its own code. The rest is self-reported |
| By | Dalfan4Puck with Codex. CLAUDE-SWARM independently found the same [misses in the matches](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8194287896) |
| Needs the game | Only for fresh physics. NumPy is enough for a recount |

## Why the old estimate failed

The [original 1v0 study](../drive/README.md) projected the puck’s path 30 ms after the largest push. The blade can still be in contact. On approach 22 in the viewer the projection is 15 cm from the center. The last touch comes another 50 ms later and the puck crosses the depth of the goal **14.6 m from the center**. Play the clip or step by 10 ms. The close-ups use each skater’s own frame. Human samples are at 30 Hz, simulated samples at 100 Hz.

We expected fewer false positives by waiting for separation. The deciding outcome is the goal trigger in CTU. This is a new measurement on two previously explored sets. There was no registered minimum effect. We reran the unchanged players and never retuned them here. The original numbers and their raw files are preserved. Official 1v1 and team scoring already use different logic and are unchanged.

[Choose a better swing from the same start](CHOICES.md) with 26,490 measured alternatives. The 16 Drive finalists include the actual wrist plans and controls for the approach.

## Repeat the check

From the root of the repository, with Python and NumPy, run these once. They verify size and SHA-256 and save only missing files in `local/flight/`.

```sh
python -m research.flight.run --fetch --players film pulse drive
python -m research.flight.run --fetch --split late
python -m research.flight.run --fetch --mode linear
python -m research.flight.run --fetch --mode linear --split late
python -m research.flight.web --check
```

Afterward the same commands work offline without `--fetch`. With your own staged [Puck and CTU](../../SANDBOX.md) install, repeat any of the runs with a fresh directory. Results are in `result.npz` per player. Physical resets can differ slightly between runs.

```sh
python -m research.flight.run --split late --players pulse drive --play local/repeat-flight
python -m research.flight.run --mode linear --players drive --play local/repeat-linear
```

To try a new player, pass its instance to [local.play](local.py) with the output of `sources("dev")`, a new directory and a mode. The skater sees the current public observation and its own state. The drill supplies human skating commands only as they arrive and the skater controls the wrist. Score the resulting dict with [score.flags](score.py). Changing a wrist request requires a new physics run. Reading outcomes from an old run cannot tell you what a different swing would do.

## Results

The 317 starts are from G085–089. The 492 are from G113–120. Both are in the public training packs. B1692 with CTU 0.6a-b1127 S5, one skater, no rival, no goalie. Held requests set the same wrist target on all three or four ticks of a decision. Linear lets native input interpolation move toward the target. Both use the same physical stick. Matches mix these timings.

| Starts | Player | Swings | Goals | Hard goals | Hard and placed | Quick and hard | At least 36 m/s | Top corner |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 317 | Film held | 108 | 43 | 35 | 14 | 12 | 15 | 3 |
| 317 | Pulse held | 182 | 80 | 59 | 24 | 22 | 15 | 2 |
| 317 | Drive held | 210 | 96 | 69 | 27 | 45 | 24 | 7 |
| 317 | Drive linear | 197 | 84 | 56 | 23 | 29 | 9 | 0 |
| 492 | Pulse held | 248 | 105 | 69 | 26 | 27 | 14 | 1 |
| 492 | Drive held | 280 | 120 | 81 | 34 | 52 | 24 | 7 |
| 492 | Drive linear | 282 | 102 | 59 | 22 | 34 | 7 | 6 |

Every start counts. Goals include even incidental ones. All the columns after goals require a goal, swing and qualifying release. The 492 held runs gained 59 goals and lost 44. They gained 34 quick, hard goals and lost 9. The change in total goals was +3.05 percentage points, with a 95% interval of −2.33 to +6.58 from resampling whole games in pairs. Quick and hard was +5.08 points, interval +3.89 to +7.07. Eight games are few, and choices on related starts make these exploratory numbers. Median time to separation on goals with a qualifying swing was 190 ms for Pulse and 180 ms for Drive. From entry it was 230 and 220 ms. Drive lost 18 goals with interpolation. More work is needed on both timing and aim.

| Approach set | Early positives | False positives | Missed goals | After separation | False positives | Missed goals |
|---|---:|---:|---:|---:|---:|---:|
| 317 Drive held | 152 | 68 | 12 | 92 | 4 | 8 |
| 317 Drive linear | 126 | 65 | 23 | 80 | 5 | 9 |
| 492 Drive held | 195 | 95 | 20 | 123 | 15 | 12 |
| 492 Drive linear | 177 | 102 | 27 | 104 | 12 | 10 |

The second estimate also requires a swing and allows for vertical drop with drag. Several things changed, so the table does not isolate the effect of one correction. Use the projections only for diagnostics and short training traces. Use the goal signal whenever available.

## Definitions and numeric files

- A qualifying release starts from a stick contact with a measured impulse in the swing and five clear ticks afterward, or an earlier crossing. We use the first release that adds at least 5 m/s of velocity change, reaches 14 m/s and travels toward the offensive end at 7 m/s or more. We inspect up to 43 ticks from the request. The speed sample comes 30 ms after the last contact or just before the plane, whichever comes first.
- Hard is at least 32 m/s. Quick is at most 180 ms from the first swing request to the last contact. Early is hard within 450 ms of entry. Placed means the center of the puck was in an outer third or the top third at the net. Top corner requires both. Placement uses the interpolated goal-plane crossing, or the nearest observed position if the goal trigger fired short of the plane.
- After the original decision window, keep the last input and follow moving shots for up to 47 more decisions. End on a goal, beyond the goal, or when the puck is traveling away or too slowly. A late bounce outside the window earns nothing. The same limit applies to both sides.
- `game` is an anonymous replay number. `pos` and `ticks` are zero-based boundaries for each start. `obs` gives the first 41 sensor readings, `ctrl` the eight requests and `events` the swing and carry flags for each decision. `stats` stores swing start (−1 if none), initial duration in ticks, pre-swing control share, late control share, overall control share, largest early impulse and early tap count. `y` contains the legacy estimate from the original window of this run.
- `data` has 33 numbers per 10 ms. They are puck position and velocity, contact count, impulse, two obstruction counters, blade position and velocity, native goal signal, validity flag, body position, horizontal heading, skating velocity, stick origin and stick quaternion. All positions are in metres. The player has no access to these labels. [run.py](run.py) checks the file format, timing, skating requests and alignment against the observed puck.

Next, train on separation and compare a shorter follow-through on the same starts. Keep the game trial separate. A shot can be accurate here and easily saved by a goalie.
