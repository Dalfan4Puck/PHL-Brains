# Pulse learns when to move the puck and when to shoot

[Watch a sweeping transfer](https://dalfan4puck.github.io/PHL-Brains/approach/?start=95) · [See a 35.8 m/s release](https://dalfan4puck.github.io/PHL-Brains/approach/?start=154) · [Find the shot we took too early](https://dalfan4puck.github.io/PHL-Brains/approach/?start=175) · [Coordinate with the team](https://github.com/Dalfan4Puck/PHL-Brains/issues/1)

A strong forward should keep the puck moving, get into shooting position and find the net before a defender closes the gap. In the [goal-trigger rerun](../../research/flight/README.md), **Pulse** scored 80 times in 317 empty-net approaches, including 59 hard goals. The tables on this page measure early direction and can count shots that later leave the blade wide. In the first eight 1v1 shifts against Gather, Pulse had **zero tracked attempts**. Getting these shots away in a game is still an open problem. Pulse is a practice model.

## Start here without Puck

From the repository root, use Python with NumPy. All weights, examples and solo recordings are in the clone.

```sh
python -m unittest tests.test_pulse
python -m examples.pulse.check
python -m examples.pulse.approach
python -m examples.pulse.web --check
```

Open [the comparison](../../docs/approach/index.html) locally or [use the hosted player](https://dalfan4puck.github.io/PHL-Brains/approach/). The human might decide to carry or pass. Both models get the same initial situation and real skating requests. They choose their own wrist inputs on an empty CTU rink. A player never sees future inputs. A release that starts late can finish after the last frame in the viewer.

| 1v0 starts | Model | On net | High or wide third | Hard on net | Hard and placed | Quick and hard |
|---|---|---:|---:|---:|---:|---:|
| All 317 | Film | 62 | 31 | 48 | 24 | 38 |
| All 317 | Pulse | 108 | 37 | 75 | 25 | 60 |
| 164 frontal | Film | 6 | 3 | 2 | 2 | 2 |
| 164 frontal | Pulse | 34 | 15 | 19 | 9 | 14 |

- These are **development** results from five games, G85–89. They are held out of fitting. We used these games to compare variants. They overlap other checks here and multiple starts come from one game.
- Starts have a blade gap below 0.72 m, the puck within 23 m of goal and a projected opening of at least 5° at 150 ms. Frontal means a loading angle below 0.98 radians. See [player.py](player.py). The observations come from reconstructed starting poses. The first blade and puck coordinates differ from the human reference by under 3 cm per axis.
- The [measurement](approach.py) uses the strongest impulse at 100 Hz, then samples up to 30 ms later. A shot needs a speed change vector of at least 5 m/s, speed of 14 m/s or more and speed toward the line of at least 7 m/s. We [project its flight](../../phl_brains/ctu/tracking.py) to the plane of the goal. There is no goalie or defender. Hard means at least 32 m/s on target. Quick means the strongest contact happened 10–180 ms after the first neural swing began.
- Pulse gained 64 on-target plays and lost 18. Median speed on target changed from 34.22 to 33.94 m/s. The gain is in **how often** a hard shot reaches the target. High or wide placement on hard shots improved by just one.

### Do the hands look right?

Each row uses the common duration of all three clips at 30 Hz. Travel is the horizontal path length of the blade in the skater’s coordinate frame. Span is the 90th minus 10th percentile of its lateral position. An abrupt reversal needs more than 6 cm in opposite directions on consecutive frames.

| Starts | Measure | Human | Film | Pulse |
|---|---|---:|---:|---:|
| Frontal | Median travel, m | 4.45 | 1.09 | 4.24 |
| Frontal | Median span, m | 1.54 | 0.23 | 1.90 |
| Frontal | Mean abrupt reversals | 0.49 | 0.17 | 0.22 |
| Other | Median travel, m | 3.30 | 4.38 | 4.66 |
| Other | Median span, m | 1.14 | 2.42 | 2.84 |
| Other | Mean abrupt reversals | 0.44 | 0.23 | 0.18 |

The angled swings are too broad. Look at missed shots and what happens after contact. Moving the stick across the body alone doesn't prove either blade face touched the puck. Over 428 handling starts, the active timing model raised mean control from 62.6% to 66.6% versus fixed timing. The fraction with contact on both faces fell from 53.5% to 48.4%.

## Test a change

1. Edit the preferences in [transfer.grade](transfer.py) or [release.rank](release.py). Try changing just one. Run `python -m examples.pulse.check`. It scores the new choices against recorded outcomes, including a separate 22-choice bank for each of 487 earlier poses. The approach viewer shows the frozen recordings until new runs replace them.
2. Try `python -m examples.pulse --tape cradle-gather --fetch` to run the player on a [fixed 1v1 recording](../RINK.md). Omit `--fetch` next time. You can pass `--skater examples/cradle-lines.brain.json --tape cradle-lines --fetch` for team play. Report pose frames, transfers and swing starts. A different wrist or turn cannot change the puck on an existing tape.
3. To get new trajectories, use your own [Windows Puck and CTU S5 sandbox](../../SANDBOX.md) with B1692. These commands use new output directories.

```sh
python -m examples.pulse.approach --model film --play local/film-solo
python -m examples.pulse.approach --model quick --play local/pulse-solo
python -m examples.pulse --model quick --play local/pulse-duel
python -m examples.pulse --mode 2v2-g --skater examples/cradle-lines.brain.json --against rush --play local/pulse-pair
```

The solo commands save `result.npz` and print your player next to both frozen results. The other commands use real goalies, resume with `--resume` and write `run/match.brain.html`. By default we use both colors of D01–04. Set aside D05–06 and the T starts for a frozen change. [Bring back](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) your commit, commands, the same opponent and starts for each player, retained moves, shots and goals on each side, a win and a failure. Share the start, side and time of the play. Include any drop in control or placement.

The player stores 73 numbers per skater. The [skating brain](../cradle.brain.json) gets `mem.7` set during a wrist handoff. The default plan `quick` uses the active timing model and prefers early hard shots. Try `front` for transfers only on frontal entries, `early` for more room to start a placed shot, or `narrow` for the original pose test. A swing plays eight requests, coasts for one and blends back. Each decision can move at most one roll notch, 14° pitch or 27° yaw. A carry uses a smaller 11.5° and 17° limit. These constraints limit jumps. Check the physical blade as well.

## Does the forward see the net?

Run [the window count](chances.py) without training or game files. This first command fetches one public practice pack. The second downloads the remaining packs in the comparison. Omit `--fetch` once cached.

```sh
python -m examples.pulse.chances --fetch
python -m examples.pulse.chances --tape all --fetch
```

The 11 series use D01–04 in both colors, from 1v1 to 5v5. We checked 74,852 decisions by the candidate skater. Different series feature different skaters, and these are fixed recordings. Neither shooter can change what happens next.

| Shooting window | Raw frames | Frames with view | Raw visits | Raw visits with any view | Visits after filtering |
|---|---:|---:|---:|---:|---:|
| Film | 202 | 52 | 25 | 13 | 13 |
| Pulse | 345 | 90 | 49 | 21 | 21 |

A raw frame passes the current-pose check. A visible one also has at least 5° between the posts from the forecast puck position 150 ms later. Group frames within three decision indices to count a visit. Filtering before grouping can split a visit. The last column counts the groups left after the filter. Capping Pulse at Film’s 21.5 m instead of allowing 23.5 m leaves 19 visible visits.

`python -m examples.pulse --tape cradle-gather` gives the decision indices in `raw_pose_frames`, the filtered `pose_frames` and the actual selector's `swing_starts` on those observations. Use the difference to tell whether the feet, the angle or the swing choice is limiting a player.

## Train on GPU or CPU

Add PyTorch to your environment. Use `--device cpu` without CUDA. Each run writes to a new path and evaluates the resulting weights. For a quick installation check, add `--steps 2`. The original run used 295 steps per timing network and 3,675 steps per release network. We reproduced each array on the same GPU and software. Floating point results can differ on other systems.

```sh
python -m examples.pulse.train timing --device cuda --out local/my-timing.npz
python -m examples.pulse.train power --device cuda --out local/my-power.npz
```

Nine timing networks estimate 22 outcomes for each of seven handling choices. Six shot networks each rank 768 possible swings from the player's current pose using 151 inputs. We trained on 1,972 handling starts and 74,458 shot examples, including 6,610 follow-up swings. The follow-up set matters. On 1,417 held-out swings after a transfer, 29.85% projected on target. Film predicted 65.21% on average, Pulse 30.76%. Mean squared probability error fell from 0.338 to 0.165. The most confident predictions still overshoot. Confirm important claims on ice.

### What is in the arrays?

Use [the loaders](./__init__.py) with NumPy. They check file digests, exact shapes, types and finite values. All recordings are numeric. Keep games together when splitting data.

- **handles.npz** has one 160-field [observation](../../phl_brains/sensors.py) per start, a game number and 7 × 22 labels per start. The [seven timings](transfer.py) vary the delay, duration or direction of the same learned motor. In order the labels are control, proximity, late control, late proximity, joint side change, face change, both faces, normalized width, sweep quality, best shooting chance, duration of opportunity, early chance, late chance, initial control, early blade proximity, yaw reversal, slip, peak acceleration penalty, weighted control, contact count, travel score and early proximity. Labels are scaled or clipped to [0, 1]. Shooting opportunities here are estimates from Film.
- **swings.npz** holds simulated outcomes of 8,172 follow-ups selected before their result was known, including rejections. `group` gives the handling row, timing index and decision. `choice` indexes [the 768 motions](../release/moving.py). `obs` and `spin` describe the decision. `arms` holds 13 roll, pitch and yaw requests. The measurement used requests 0–7, then held request 7 for up to three more decisions. The outcome columns are contact, shot, on target, placed, corner, speed, velocity change, one-based contact tick, projected x and height, peak blade speed, reversal magnitude in degrees and impulse. No contact gives tick −1. `drift` records the largest position, velocity and heading component errors at the repeated decision. Training excludes rows with position error ≥2 cm or velocity error ≥0.45 m/s. The test includes all rows.
- **approaches.npz** holds the reset state, previous heading, 26 movement requests and the matched recordings. Human and bot frames give blade right, ahead and height, puck right, ahead and height, skating speed and puck speed, in m and m/s. `length` marks valid bot frames. In `results`, the first ten columns match the swing outcome fields above. `details[..., 0]` gives the first swing decision or −1. The public practice runner holds the last skating request for a late release. Replaying both controllers matched all ten outcome columns and first decisions at float32 precision here.

These trials use the [earlier release data](../release/MOVING.md) and [PHL training games](../../phl_brains/ice/README.md). No private user entries or game installation files are required for the offline checks.
