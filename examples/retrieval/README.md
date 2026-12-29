# Teach a skater to pick up a loose puck

The [Gather entry](../gather.brain.json) is ready to play. To change how it learns, start here. One CPU is enough to train from the two bundled tables. The first two commands install the reference packages in a Python 3.11–3.13 environment. Run from the repository root.

```sh
python -m pip install numpy==2.3.5
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m examples.retrieval.train --out local/learned
python -m unittest tests.test_retrieval -q
```

This writes `local/learned/gather.brain.json` at step 100 and `local/learned/glide.brain.json` at step 300. For Gather alone add `--steps 100`. Choose an empty path for each training run. The trainer prints the canonical brain IDs. Check yours against the two published entries with the same Python and CPU libraries. We reproduced both files with 64-bit Python 3.13.14 on Windows. Other numerical environments can produce different weights.

## What the policy learns

1. [Fit the skating model](model.py). Predict the change in lateral speed, forward speed and yaw rate for one tenth of a second of real CTU motion. The training and validation episodes are separate. Mirror the motion across the forward axis. The reference fit had mean absolute validation errors of 0.014 m/s, 0.034 m/s and 0.016 rad/s respectively. Repeated predictions can accumulate much larger errors.
2. [Train the skater](train.py). A small network takes 19 measurements, uses two hidden layers of 32 units, and chooses steer, drive, sprint, pivot and brake. We start with 380 updates imitating rough turn and brake timing. The next updates use the frozen motion model to try approaches to synthetic moving pucks. Speed, alignment, time to reach and the cost of overshooting affect the loss. Try changing one term in `roll` or the approach distribution in `tiles`. We used seeds 23 for the skating model and 32 for the policy.
3. [Export an entry](entry.py). We keep the decision network. The game runs its own physics. In solo play and 1v1 the entry steps in below 8.5 m/s puck speed while the player is upright and outside close control. With another skater on the team it falls back to [Stride](../stride.brain.json). Goalies are counted separately. Gather also eases the blade down for a low puck, if the nearest opposing skater’s stick is more than 1.4 m from the puck. After close control it leaves nine decisions to the original controller. Glide leaves thirteen and never adjusts the wrists.

The reported **simulated reach** tests a position and relative speed in the learned motion model. It has no blade collisions, pressure, boards, teammates or goalies. Verify actual contact, possession and shots in the game before claiming an improvement. These are early checkpoints of one training schedule. A larger step count alone is a poor way to choose a player.

## Play against a skater who can also pick it up

Complete [local setup](../../SANDBOX.md) with your own Windows Puck and CTU installations. Keep the right-hand opponent fixed. This first run plays Gather on both sides. The side swaps repeat the same matchup. For a trial, edit a copy of the player or train an alternative and change the first file only.

```sh
python -m progress.practice --formats 1v1-g --play examples/gather.brain.json --against examples/gather.brain.json --out local/even
python -m progress.practice --formats 1v1-g --play local/learned/gather.brain.json --against examples/gather.brain.json --out local/challenge --compare local/even
python -m progress.retrieval local/even/1v1-g local/challenge/1v1-g --details
```

With an unchanged training run you should get the same player. Small physics differences may still occur. Use the [fixed Rush comparison](../GATHER.md) to reproduce the original test. A change of opponent starts a new comparison.

### What counts as a pickup

[The recovery report](../../progress/retrieval.py) checks the recorded physics and scores each qualifying approach by the first entry in the command, in both colors. Follow each timestamp in the corresponding `match.brain.html`. Each line reports the following.

- **Waiting** counts entire stretches of at least 1 s with puck speed below 1 m/s, puck height below 0.40 m, a skater within 5 m and both skaters’ blades more than 0.88 m from the puck. This is shared time, including possible plays near a goalie. It does not decide whose fault the delay was.
- **Races** begin on a crossing inside 3 m after six 30 Hz samples outside. The puck must be low, slower than 8 m/s and beyond both skaters’ blades. We exclude a touch or clear control within the preceding 0.20 s. If the tape ends before the 1.75 s window can be scored, we count it separately as **short**.
- **First** requires the first distinct blade impact in the next 1.25 s at 100 Hz. Ties and opposing or goalie touches count as lost. No qualifying impact is a miss. **Kept** requires first contact followed by at least 20 consecutive physics ticks of [contact-based control](../../HOCKEY.md) within 0.50 s of that impact. A shorter touch goes in First only.
- **Control** and **moving** use the full physical clock. Moving requires control at 4 m/s or faster. Compare rates per minute and raw counts. Different routes create different numbers of approaches, and several can occur in one shift. Treat the paired start as the unit for checking how reliable the results are.

## Collect new skating data

Optional. After game setup, `python -m examples.retrieval.calibrate --out local/skating` runs 480 training episodes and 112 separate validation episodes in CTU S5 on B1692. Then add `--data local/skating` to the training command and choose a new output folder. Each episode uses one skater with randomized starting velocities and up to 43 intervals. We discard intervals near the ends of the training area or involving a fall. The drill has its own session and never reads a benchmark opening or a human replay.

The two gzip files are headerless numeric CSV. [fit](fit.csv.gz) contains 20,409 intervals and [check](check.csv.gz) contains 4,792. Each row has 15 values before reflection.

| Columns | Values in order |
|:--|:--|
| 1–7 | Lateral speed / 3, forward speed / 6, yaw rate / 2, stamina, sprinting, sliding, stopping |
| 8–12 | Steer, drive, sprint, pivot, brake |
| 13–15 | Change in lateral speed, twice the change in forward speed, twice the change in yaw rate |

Speeds are body-relative m/s and yaw is in rad/s. The [loader](model.py) checks the released row counts and uncompressed SHA-256 hashes. Fresh physics runs may vary. Keep new data, logs and match tapes local.
