# Can the skater turn and still get a hard shot away?

> The practice table uses an early estimate taken 30 ms after peak contact. The stick can still turn the puck wide. Use the [goal-trigger check](../../research/flight/README.md) for full-flight results. Match events are unchanged.

[Watch the goal](https://dalfan4puck.github.io/PHL-Brains/release/duel.html?shift=8&time=25.2) · [Watch the save](https://dalfan4puck.github.io/PHL-Brains/release/duel.html?shift=2&time=0.35) · [Join the experiment](https://github.com/Dalfan4Puck/PHL-Brains/issues/1)

The player in both clips runs locally. Its skater decides how to move, Tempo handles the puck, and a neural selector chooses a complete swing. **Film** took both shots. **Mixed** saw more moving examples during training. Neither model has earned a promotion to the house player.

## 1. Compare the hands offline

Run from the repo root with Python and NumPy. Both ensembles and 55,528 new CTU trials are in the clone.

```sh
python -m unittest tests.test_moving
python -m examples.release.moving
```

The same skater and puck start each of 22 swings. The selector sees the current state and possible wrist inputs. We then look up the measured result. All starts count, even awkward ones where the player would usually keep skating. These are development results on G85–89.

| Approach | Model | On frame | Placed | On frame at ≥32 m/s | Median contact on frame |
|---|---|---:|---:|---:|---:|
| Shooting | Film | 135/242 | 51 | 98 | 150 ms |
| Shooting | Mixed | 138/242 | 41 | 99 | 150 ms |
| Carrying | Film | 56/245 | 16 | 27 | 150 ms |
| Carrying | Mixed | 59/245 | 21 | 32 | 150 ms |

Aim high or into the outer third of either half of the goal to count as placed. The [projection](../../phl_brains/ctu/tracking.py) assumes free flight before a save or deflection. To change what the skater prefers, try one change in [value](moving.py), rerun the comparison and keep all four columns. A big increase in speed can come with worse placement.

## 2. Test your approach on a team tape

```sh
python -m examples.release.skater --skater examples/cradle-lines.brain.json --tape cradle-lines --fetch
```

The first run downloads the [12-shift practice tape](../RINK.md#team-play-and-an-extra-1v1-comparison). Omit `--fetch` after that. This check uses only D01–D04. On D01 blue, the player can start on decision 14 and the pose lasts through decision 17. Those four decisions were the only opening on these eight recorded shifts. That leaves a lot of room to improve how we skate into range.

* `pose_frames` gives zero-based decisions where [offer](moving.py) passes. It checks control, reach, height, which side of the puck the blade is on and direction to goal. Skater range is over 4.25 m through 21.5 m. Check how often the pose lasts 1, 2 or 3+ decisions with a defender's blade within 3 m.
* `swing_starts` gives decisions where an idle selector would start a shot. It can start on the first frame. The six models rank 768 swings, penalizing disagreement, high blade speeds and abrupt yaw reversals. We accept an on-frame score of at least 0.48 or a fast on-frame score of at least 0.25. These scores are estimates. The selector has no knowledge of whether the goalie will save the shot.
* A fixed tape is useful for checking timing. A different skating command cannot change that recording. Use the live test below for new trajectories, possession, pass and goal comparisons.

For an agent with its own observations, use the [160 sensor names](../../REFERENCE.md). The two previous readings are the prior attack direction and the last wrist command actually sent. Use the current direction for the very first observation.

```python
from examples.release import moving

nets = moving.weights("film")  # or "mixed"

def try_release(sensors, last_direction, last_wrist):
    if moving.offer(sensors):
        pick = moving.choose(sensors, last_direction, last_wrist, nets)
        if pick.accepted:
            return pick.swing  # 13 rows of roll, pitch, yaw
```

## 3. Play new shifts

On a local [Windows CTU installation](../../SANDBOX.md), run both sides of each of the first four starts. Output goes to a new practice folder.

```sh
python -m examples.release.skater --play local/film-practice --model film
python -m examples.release.skater --play local/mixed-practice --model mixed
python -m examples.release.skater --skater examples/cradle-lines.brain.json --mode 2v2-g --against rush --play local/team-practice
```

Open `run/match.brain.html` inside each folder. The [controller](skater.py) reserves the skater's `mem.7` for the [handoff](../handoff.py) on that decision. It applies the first eight requests at 30 Hz, coasts for one decision and blends back into the base wrist. Roll changes by at most one notch, pitch by 14° and yaw by 27° per decision during a release. Keep a separate memory for each player. This is a practice controller outside the v1 submission format.

In the eight filmed 1v1 shifts against Gather, Film put 2 of 3 shots on frame. Mixed put 1 of 3 on frame. Both won 1–0. In the earlier D01 chance, Mixed sent the puck at 35.4 m/s and missed wide. Watch the entire approach when judging a change.

## 4. Train your own selector

Install PyTorch for your machine. CUDA is optional. The trainer defaults to CUDA when available and accepts `--device cpu`. Use `--steps 10` for a quick installation check. The full commands each train six networks.

```sh
python -m examples.release.train_moving film --out local/film.npz
python -m examples.release.train_moving mixed --out local/mixed.npz
```

The trainer prints a comparison on the same G85–89 starts. Use your own arrays directly with `moving.choose` after loading with `dict(np.load("local/mixed.npz", allow_pickle=False))`. The checked-in model names stay fixed for comparing results. Floating point and optimizer details vary across machines.

[Training code](train_moving.py) combines the first 22 choices in each [synthetic setup](README.md) with `steering.npz`. These are anonymous poses reconstructed from the [PHL sample](../../README.md) followed by new CTU S5 physics runs. The available actions and outcomes are simulated. The human recordings do not provide exact 100 Hz mouse controls. Shooting starts hold the initial movement fixed. Carrying starts use the reconstructed movement sequence, identical across the 22 choices for a given start.

| Key | Shape | Meaning |
|---|---|---|
| obs | 2524 × 160 | Pre-shot sensors, movement request and previous wrist |
| arms | 2524 × 22 × 13 × 3 | Candidate motions, order roll, pitch, yaw |
| outcomes | 2524 × 22 × 13 | Same [outcome columns](README.md) as the solo lab |
| spin | 2524 | Initial angular velocity around the vertical axis, radians per second |
| game | 2524 | Source game number, keep all variants of a game together |
| source | 2524 | 1 for 1,244 shooting poses and 2 for 1,280 carrying poses |

Training uses G59–84 plus synthetic training rows. Film uses the first 704 shooting and 256 carrying poses before the split, Mixed uses the full bank. Their training counts including synthetic starts are 1,831 and 3,084. Shuffle only the fit rows. The player estimates rotation from the current and previous heading. The model has no access to later steering or future puck positions.

For a larger experiment, report new games separately. In a local check on 93 shot sequences from G115–120 we tried 219 overlapping starts at three lead times. Gather had 52 fast shots on frame, Film 95 and Mixed 100. Placed shots were 38, 41 and 37 respectively. Those numbers include an active wrist controller and the initial skating request held constant for a short interval. A whole game can play out very differently.

## 5. Compare the frozen player in 36 real shifts

[Watch both skaters from the same starts](https://dalfan4puck.github.io/PHL-Brains/compare/film.html) · [Fastest on target beside a human](https://dalfan4puck.github.io/PHL-Brains/motion/?run=filmT&clip=power&view=ice) · [Watch the approach at T10](https://dalfan4puck.github.io/PHL-Brains/release/film.html?shift=20&time=24.2)

The [practice result](runs/film-test.json) and [positional recording](runs/film-test.json.gz) cover all T01–18 starts in both colors, up to 30 seconds per shift. Both skaters faced Gather and the same house goalies on B1692 with CTU S5. The 100 Hz and 30 Hz checks reproduced the results from the tapes. This experiment changes both the carry and the release. You cannot attribute the difference to either one alone.

| Measure | Cradle | Film |
|---|---:|---:|
| Goals for and against | 1–2 | 1–2 |
| Starts ahead on time in control, colors combined | 16/18 | 16/18 |
| Share of controlled time, 100 Hz | 70.9% | 67.6% |
| Share of all time with the puck, 30 Hz | 34.4% | 30.2% |
| Loose time, 30 Hz | 49.7% | 54.3% |
| Kept moves per minute | 10.22 | 19.98 |
| Kept moves / moves | 178/241 | 357/464 |
| Shots on frame / attempts | 8/22 | 6/10 |
| Placed / on frame | 3/8 | 2/6 |
| On frame at ≥32 m/s | 1 | 2 |
| Median shot speed | 25.33 m/s | 22.04 m/s |

Film made more exchanges and gave up puck time and shot volume. Across 32,157 decisions we found seven neural swing starts. Three tracked shots followed within 200 ms. One reached the target. In T10 blue the 100 Hz scorer recorded a **39.26 m/s save**. The 30 Hz replay samples it at 38.36 m/s. The [only goal](https://dalfan4puck.github.io/PHL-Brains/release/film.html?shift=4&time=27.4) came from a 15.23 m/s close finish outside the neural swing. [T11 red](https://dalfan4puck.github.io/PHL-Brains/release/film.html?shift=21&time=18.5) shows a 35.07 m/s miss. Goals and hard releases are both sparse. These shifts give us a baseline, with no change to the league player.

Standard Python reads the checked-in results. Use the second command only with your [local Puck and CTU setup](../../SANDBOX.md) to replay the frozen player. Keep development on D starts.

```sh
python -m examples.release.duels --details
python -m examples.release.duels --play local/film-test
```

Use `--resume` with the same path after an interruption. To compare your own completed 1v1 series on the identical public schedule, use `python -m examples.release.duels --candidate path/to/run --details`. The comparison rejects different opponents, opening positions, settings or runtimes.
