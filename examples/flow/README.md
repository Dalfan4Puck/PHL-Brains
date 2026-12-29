# Flow · keep control while the skater turns

**Active scored from 15.2 m at 37.9 m/s after 190 ms. Smooth held the puck longer.** Watch [the goal from the skater’s heading](https://dalfan4puck.github.io/PHL-Brains/drive/flow.html?shot=1&view=eyes), [the blade](https://dalfan4puck.github.io/PHL-Brains/drive/flow.html?shot=1&view=hands) and [a save in the high corner](https://dalfan4puck.github.io/PHL-Brains/drive/flow.html?shot=2&view=zone). Every committed swing is available, including the ones that failed to release a shot.

The goal is to get through pressure still able to make a useful play. In a turn, keep the puck through the last 150 ms. In a game, get shots on net without shoving the goalie or losing all your speed at the boards. Compare the motion with human carries. Neither wrist has proven a scoring advantage.

## Start in a fresh checkout

The models and five inference tables are included. From the repository root, run these with Python and NumPy. The tests run offline. The last two commands download anonymous practice data from [this release](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-flow-v1) once into `local/flow`. Omit `--fetch` on a machine that already has the files.

```sh
python -m unittest tests.test_flow
python -m examples.flow.turns --fetch
python -m examples.flow.games --fetch --verify-web
```

**Check a change on actual recorded inputs.** This works with the bundled Drive shot selector. The recorded shifts used Claude's optional Finish selector. Changing the selector or wrist can produce an early difference. Use the index to inspect the decision. The rest of the recording describes the original player's moves.

```python
from examples.flow import records
from examples.flow.player import Flow

bot = Flow(hands="active", release="drive")
for j, leg, tape, obs in records.shifts(style="active"):
    slot = 0 if j % 2 else 5
    diff = records.check_controls(bot, obs, tape["commands"][:, slot, :8])
    if diff is not None:
        k, proposed, recorded = diff
        print(j, k, proposed, recorded)
        break
```

For an exact check, follow the [pinned Finish instructions](../../research/flight/ATTACK.md#run-new-physics) in a clean worktree. Run `python -m examples.flow.games --check`. It checks 21,291 skater decisions and 20 request times. The public implementation matched every recorded command within 0.00002 here. The recorded digests identify the original experimental runners. Source cleanup and repacking the tables changed those digests.

## Compare four more versions

[Watch the same play end in a save or a goal](https://dalfan4puck.github.io/PHL-Brains/drive/routes.html?shot=1&view=zone). Use the button next to Swing to switch shots while keeping the clock in place. To download the [four additional series](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-routes-v1) and verify all six from scratch, run

```sh
python -m examples.flow.games --fetch --more --verify-web
```

With the optional Finish player, add `--check` to replay all 64,325 decisions and 45 swing requests. You can also check the Snap player on its own with NumPy. See [games.build](games.py) for how to switch just one component. The style names for `records.shifts` are `finish`, `course`, `coach`, `smooth`, `active` and `snap`.

```python
from examples.flow import games, records

games.tally(records.DEFAULT, "snap", fetch=True, check=True)
```

The goalie and the opposing skater have the same controllers in all six series. In shift 6 the Smooth and Snap recordings have identical commands for 709 decisions and identical physics for 2,363 ticks. Snap releases in 190 ms at 36.6 m/s. It crosses the line 0.15 m above the ice. The game awards a goal 10 ms later. The shot event alone says `plane`, so check the actual goal flag. With the same lead-in, Finish releases in 200 ms at 35.0 m/s and the keeper saves it. Both series have four shots on target overall.

## Plug in your own hands or routes

* [Wrist.step](wrist.py) accepts the current sensor dictionary, the previous heading and wrist state, **the five movement commands actually chosen** and its own 15 numbers of memory. It returns roll, pitch, yaw and updated memory. See [the player](player.py) for the eight previous values. Begin with `Wrist.initial`. Reset the carry state on loss or shot. Keep training-only labels outside the policy.
* [Course.step](course.py) takes the same sensor and preceding state, the route memory and the coach's proposed movement. It returns five keys and a new state. Start with `Course.initial`. A zero in state slot 7 leaves the decision with the coach. The skater calls the route planner before the wrist.
* [Flow](player.py) uses the Inside coach by default. It can take an edited coach, use standard hands or leave all skating with the coach. Use `--release drive`, `--release snap` or the optional `--release finish`. These select the shot. All variants keep the same Draw setup just before shooting.
* [The numerical models](forecast.py) only see current public sensors, the player's own memory and commands it is considering. The player is a research controller and exceeds the small JSON entry limits. Keep any submitted league entry separate.

[Discuss the next experiment](https://github.com/Dalfan4Puck/PHL-Brains/issues/1). A useful next step is to get the blade to the other side of the puck as often as people do while keeping the fast, smooth skating. Bring the change, every comparison, the first decision that differs, and one play where the change lost.

## Play new tests in Puck

Set up [your local sandbox](../../SANDBOX.md) on Windows with Puck B1692, CTU S5 and the house inference weights. Make each output directory new. The first command runs two wrists on ten solo starts. The second plays 12 paired shifts against Gather. The third repeats the pair with all skating decisions left to the coach.

```sh
python -m examples.flow.turns --play local/ten-turns --count 10 --styles smooth active
python -m examples.flow.player local/flow-active --hands active --release drive
python -m examples.flow.player local/coach-active --hands active --release drive --coach-only
```

To run the two published combinations, substitute `--release finish` with each of `--hands smooth` and `--hands active`. The two players see the same house lineup. No league credentials are needed. `--starts D01` plays just the first pair. Use `--count 288` to play the full turn set.

## What happened with a defender and both goalies?

All series used Gather, D01 through D06 in both colors, 30 seconds per leg or until a goal. One goal ends the shift early. Contact control is credited at 100 Hz. Its share divides by time credited to either player. The rest of the clock includes loose puck time.

| Twelve shifts | Goals | Contact control in seconds, player / Gather | On net / shots | Near edge or high | Gather on net / shots |
|---|---:|---:|---:|---:|---:|
| [Original coach and wrist](https://dalfan4puck.github.io/PHL-Brains/drive/flow-finish.html) | 0–0 | 70.69 / 36.67 | 1 / 3 | 1 | 2 / 4 |
| [Course and original wrist](https://dalfan4puck.github.io/PHL-Brains/drive/flow-course.html) | 0–0 | 80.72 / 38.36 | 3 / 6 | 3 | 2 / 4 |
| [Original coach and Smooth](https://dalfan4puck.github.io/PHL-Brains/drive/flow-coach.html) | 0–0 | 116.14 / 26.66 | 0 / 3 | 0 | 1 / 4 |
| [Course and Smooth](https://dalfan4puck.github.io/PHL-Brains/drive/flow-smooth.html) | 0–0 | 109.19 / 34.68 | 4 / 7 | 2 | 2 / 3 |
| [Course and Active](https://dalfan4puck.github.io/PHL-Brains/drive/flow-active.html) | 1–0 | 98.10 / 25.71 | 4 / 10 | 2 | 2 / 2 |
| [Course, Smooth and Snap](https://dalfan4puck.github.io/PHL-Brains/drive/flow-snap.html) | 1–0 | 111.09 / 38.86 | 4 / 8 | 2 | 1 / 3 |

The first five rows use Finish at Drive’s usual moment. Compare rows three and four to see why possession alone misses something. With the same wrist, the planner gave up 6.95 seconds of control but cut time touching the boards from 7.60 to 1.88 seconds, and the skater put four shots on net. Look at both totals and the plays before changing a player.

[Earlier comparison](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8197983011). A third experiment increased the value of skating toward the slot. It went 1–1 with 3 of 7 shots on net and 86.04 seconds of control. Each is a short development run. The more aggressive wrist allowed long loose-puck waits in one series. On the primary two runs Smooth moved in control for 87.78 s and Active for 79.82 s.

Active made 11 committed swings and Smooth made 9. A swing can miss the puck and a touch without a planned swing can count as a shot. Active’s goal followed a planned swing. The puck crossed at a height of 0.67 m, well short of a high corner.

### Does the movement look human?

We also used the [one-second carry definition](../../progress/form.py) at 6–8.2 m/s and an average of at least 3 m from the closest opponent. The blade has switched sides when its lateral offset from the puck goes from above 25 cm to below −25 cm or vice versa. The clearance test excludes tiny side changes. Each window starts its count from zero. Speed is the median of the within-window 90th percentile blade speed relative to the body, sampled at 30 Hz.

| Open ice | Seconds | Side changes per second | Blade speed |
|---|---:|---:|---:|
| Human examples from G059–084 and G090–104 | 4,098 | 0.69 | 7.22 m/s |
| Course and Smooth | 50 | 0.24 | 3.94 m/s |
| Course and Active | 41 | 0.34 | 4.30 m/s |

The games command prints both rows for the bots. Add `--human path/to/replays` to measure the human reference with your copy of the [public training recordings](../../README.md). The fast direction changes remain well below the human reference. A good shot cannot settle this question. The camera in the viewer uses recorded positions and an estimated eye line. Use Hands to see the working blade and its path.

## Same path, different wrists

The 72 starts used to compare variants and the following 288 starts came from the same five development games, G085–089. In game order the first set used 10, 16, 11, 16 and 19 starts. The six-controller comparison used 79, 46, 49, 59 and 55. The rows are distinct, but the games repeat.

A human's five movement commands drive the skater. Each wrist tracks the resulting puck and body in a new CTU run. Carry commands are interpolated over the 3, 4, 3 physics ticks of successive decisions. Four starts differed by at least 0.0001 across the initial 41 inputs and one ended early. The table uses the remaining 283 starts for every wrist.

| Wrist | Control | Final 150 ms | Both contact faces | Reversals | Blade speed |
|---|---:|---:|---:|---:|---:|
| Craft | 63.18% | 41.30% | 25.8% | 0.088 | 5.33 m/s |
| Draw | 65.47% | 45.23% | 34.6% | 0.177 | 6.59 m/s |
| Previous forecast | 65.82% | 41.86% | 37.5% | 0.134 | 6.82 m/s |
| Smooth | 73.25% | 53.36% | 41.3% | 0.035 | 6.32 m/s |
| Active | 69.09% | 44.55% | 50.9% | 0.088 | 6.94 m/s |
| Wide | 72.09% | 50.60% | 43.5% | 0.085 | 6.42 m/s |

Reversals count two consecutive 30 Hz lateral blade steps in opposite directions, each over 5 cm. Both contact faces uses the game's two contact channels during a measured blade impact. This differs from counting crossings. Turn speed averages each trial’s 90th percentile. Smooth improved control over the previous forecast in all five source games. Active used both faces more, with lower control than Smooth.

Small differences at reset can grow into different plays. In a ten-start rerun with only the three new wrists, even the longest matching approach could diverge after contact. Reconstruct the original numbers from the recorded data and compare new players **within** a fresh paired run.

### Model and data notes

CUDA training used recorded human movement in G059–084 and G090–104 and contact trials from the training split. The skater considers 84 human examples of 32 skating decisions and their mirrors. It predicts motion in four-decision intervals, scores predicted control and checks for the boards, nets, nearby players and their sticks. It follows four decisions before replanning while in control. A distant pickup remains the coach’s job.

The wrist considers 24 learned types of 15-frame strokes. It holds a destination over several decisions, tries nearby commands and uses five short contact forecasts to choose among them. The models were adapted to interpolated commands. Smooth blends only similar wrist requests. Active adds 13.75% of the latest angular step before applying the same limits. Wide gives more weight to a full motion. The release still uses the separate shooting model.

The [file definitions](records.py) pin all twenty downloads. Numeric tables load with pickling disabled. The turn files contain the reset, recorded skating, observations, commands and 100 Hz measurements. The last axis of `data` is blade right and ahead, puck right and ahead, blade and puck height, gap, relative speed, custody, contact, two face channels, puck depth and a preparation indicator. Use `length` to remove padding. [The scorer](turns.py) has the column definitions. Game packs contain numeric tapes for both skaters and both goalies, outcomes, and the 160 public inputs at each decision. Use the latter for new policies. Reserve the full tape for analysis.
