# Pickup v1 · Reach a moving puck cleanly

This is an optional diagnostic for the approach before contact. [Test complete hockey plays in CTU](BENCHMARK.md) and [see the current team challenge](CHALLENGE.md).

The aim is to be a useful forward in Puck. A strong approach should set up control, a pass or a shot. Our first test isolates one necessary skill that we can reproduce without the game. **Can you put your blade where the puck is going without getting tangled in traffic?**

[Scoreboard](benchmarks/v1/README.md) · [Replay format](phl_brains/ice/README.md) · [Policy fields](REFERENCE.md) · [Experiment guide](CONTRIBUTING.md)

## Run a comparison

```sh
python -m phl_brains bench
python -m examples.train_pickup --out trial.brain.json
python -m phl_brains bench trial.brain.json -o dev.json
python -m phl_brains watch E09-46 trial.brain.json
```

Open `rink.brain.html` and watch the measurement frame. The solid player is recorded. The rings show the simulated paths. Full replay continues with the actual human play. The bot does not get to see the rest of the clip.

Use `--json` to print a machine-readable result. Each file records the benchmark version, split, canonical brain hashes and data fingerprint, aggregate scores, paired gains and losses, each game, overlapping slices and every case ID. A miss on the target is a valid experiment. A nonzero CLI exit means the run failed. The same brain versus itself should have zero delta.

## What happens in a race

1. The public [tracks](phl_brains/ice/README.md) are sampled at 30 Hz. The race clip has 90 frames numbered 0–89. A single skater has a recorded stick entry at frame 48 after at least 19 frames with no recorded stick entry or exit. That skater becomes the runner.
2. At frame 29, initialize body, velocity, hand, stamina, blade and angular speed from the replay. Initialize eight memory cells to zero. Estimate forward roles by attacking depth at takeover, with the focus skater counted as a forward. The source has no verified forward/defense assignments.
3. For frames 29–46, use [the public observation builder](phl_brains/challenge/observe.py). Your skater and puck are current. Other players are delayed three ticks. The clock starts at zero with 30 seconds remaining. No clip ID, event label, future position or opponent command reaches the policy.
4. A simple pursuit player supplies movement and wrist defaults. The contestant runs through the [league interpreter](phl_brains/runtime.py) once per tick. Assigned controls override the defaults. The [practice model](phl_brains/challenge/motion.py) advances your skater, so the next decision reflects the last one. The rest of the scene stays on recorded tracks.
5. [Measure at frame 47](phl_brains/challenge/race.py), 0.6 seconds after takeover, one tick before contact. The runner never decodes frames 48–89. The recorded skater's location is used for scoring only after takeover. Multiple reasonable approaches may exist.

## Score

**Primary metric** — Mean three-dimensional distance in metres between the working blade center and the recorded puck at the final frame. Every race has one vote. Lower is better. The first target is at most 90% of the paired Rush gap.

**Checks** — Match or exceed Rush's count of clean arrivals. Record no more blocked races than Rush. Keep mean route error within 0.05 m of Rush or improve it. A candidate meets the milestone on a split only if it passes all four comparisons. Both development and test count for the main challenge. Recent scores are reported separately.

| Measurement | Definition |
|---|---|
| Clean | Final blade gap ≤ 0.65 m and no obstacle flag at any simulated step |
| Blocked | Any of the next three flags, counted once per race |
| Wall | Body crosses the 0.38 m rail buffer while moving outward faster than 1.8 m/s |
| Traffic | Body center comes within 0.70 m of another recorded body, including either goalie |
| Net | Body enters a conservative rectangle at either net, within 1.96 m of the centerline and between 0.25 m in front and 1.50 m behind the goal line |
| Route error | Final horizontal body distance from the human receiver |
| Gained / lost | Clean only for the candidate / clean only for Rush, on the same race |
| Speed | Mean final horizontal body speed in m/s, diagnostic only |

The 0.65 m threshold is a practical proximity check. A blade center inside this radius can still miss the puck. The test does not infer which blade face made contact or whether the skater would keep possession. In the table, the four overlapping slices are assigned from the opening view. **Boards** means puck or skater under 3 m from a rail. **Pressure** means a delayed rival skater under 4 m away. **Fast** means puck speed at least 10 m/s. **Off side** means the puck starts more than 0.5 m across the body from the stick hand. This last slice is a reach direction, not an offside call or a proven backhand.

## Freeze a candidate

Use train for fitting and dev to select changes. After freezing, score the public test. Record the commit, brain hash, training packs, commands, tried variants and at least one regression. Do not use public test frames to fit, pick thresholds or choose among variants. Hide neither failures nor previously inspected splits.

```sh
python -m phl_brains bench trial.brain.json --split test -o test.json
python -m examples.scoreboard
```

The default track has only two development and three test games. Hundreds of frames from one player are correlated. Inspect every per-game result. Treat a gain that comes from a single recording as provisional. These are public, reusable tests, so a secret final evaluation cannot be inferred from them.

### Does it transfer to more matches?

Optional full-game downloads are separate. `--recent` uses 48 eligible non-overlapping races per game, in recorded order. The 10 recent development games and 20 recent test games use the same scoring rules with their own Rush comparisons. The pack manifest has separate hashes. Run from the repository root.

```sh
python -m phl_brains data --pack 13
python -m phl_brains bench trial.brain.json --recent -o recent-dev.json
python -m phl_brains data --pack 14 15
python -m phl_brains bench trial.brain.json --recent --split test -o recent-test.json
```

Recent race IDs such as `G121-001` also work with `watch` once their pack is downloaded. Fitting examples accept only packs 1–12. Contributions that use other datasets should disclose the source and any overlap risks.

## Calibration and limits

- `python -m examples.calibrate` recomputes the frozen acceleration and yaw coefficients from the seven bundled training games, using ridge regression. `python -m examples.check_motion` drives the practice model with the human skating controls. On 96 development races, mean body error after 600 ms was **0.197 m** versus **0.755 m** for coasting. The respective medians were 0.162 and 0.640 m. This check does not measure wrist accuracy.
- The wrist uses a finite-speed geometric approximation. Pitch and yaw matter. Roll is accepted by the interpreter but does not change the blade center here. Real contact impulses, grip, puck response, exact stamina and goaltender decisions are outside the model. Aggressive inputs may expose approximation errors. Report those cases separately.
- The [CTU runner](SANDBOX.md) uses the released house players, runs the full rink at 100 physics steps per second and applies 30 decisions per second. The same entry can run in both environments. Confirm progress with matched lineups and side swaps before concluding it helps a team.
- For a performance PR, keep v1 inputs, interpreter, reference, scoring and data fixed. Test a proposed new task or scoring correction on a separate version. A maintainer can reproduce a score with a reviewed data-only brain on clean main. A changed benchmark cannot verify its own improvement.
