# What the house player intended

The [decision table](bench.csv) reconstructs the home and away benches on saved team shifts. Each row is an actual tactical choice made by the public house model after it saw the recorded positions, before the entry could change the controls. The source is [Unit.check](../phl_brains/ctu/roster/team/scrimmage.py). The model chooses only at eligible decisions. Most frames have no new call.

## First question to test

When the house player called a pass, did a custom wrist change any of the next commands? Run these commands from the repository root with NumPy. Reading the table uses no PyTorch or game installation.

```sh
python -m examples.bench team-2v2-g
python -m examples.bench s5-dev
```

| D01–06, both sides | Commands replayed | Bench choices | Pass calls | Pass calls in slots 0 or 5 | Of those, changed wrist within 12 commands |
|---|---:|---:|---:|---:|---:|
| Edge vs Rush, 2v2 with goalies | 9,463 | 249 | 21 | 11 | 2 |
| Edge vs Rush, 5v5 | 10,421 | 450 | 53 | 18 | 3 |
| Gather Lines vs Rush, 2v2 with goalies | 10,265 | 425 | 24 | 17 | 5 |
| Gather Lines vs Rush, 5v5 | 10,800 | 519 | 52 | 16 | 6 |
| Stride vs Rush, 2v2 with goalies | 9,463 | 247 | 21 | 11 | 2 |
| Stride vs Rush, 5v5 | 10,421 | 440 | 48 | 18 | 3 |
| Cradle Lines vs Rush, 2v2 with goalies | 10,265 | 368 | 37 | 29 | 14 |
| Cradle Lines vs Rush, 5v5 | 10,800 | 458 | 60 | 21 | 14 |
| **Across 96 shifts** | **81,898** | **3,156** | **316** | **141** | **49** |

All five changed calls in these first two sets were by **Rush**. A changed wrist could follow a good pass, or it could disrupt the pass. Use the actual next touches and the matching replay to tell them apart. A comparison in which the entry lets the house command stand would require new physics. These are development runs with recurring starts.

```python
from examples.bench import choices

for r in choices("s5-dev"):
    if r["action"] == "pass" and r["wrist_changed"] == "1":
        print(r["leg"], int(r["tick"]) / 100, r["actor"], r["receiver"])
```

### Read the clock

- `pack`, `leg` and `start` identify the [public tape](RINK.md#team-play-and-an-extra-1v1-comparison). Leg numbers start at one. Entry slots are 0 (red) and 5 (blue). `candidate_slot` says which side is the named challenger. `entry_slot` is 1 for **either** custom forward. Read the original [lineups](rink.py) before assigning credit.
- `command` is the zero-based 30 Hz decision. `tick` is its **first** zero-based 100 Hz tick. The first three decisions cover 3, 4, 3 ticks. Read the preceding state from `tape["f"][command]` and subsequent impacts from `tape["ticks"][tick:]`. To see how to difference the contact counters, read [score.samples](../phl_brains/ctu/score.py).
- `actor`, `action` and `index` identify the call. A pass or shot index selects a proposal. The receiver is the best available pass option even if the actor decides to shoot. Receiver −1 means no option. `pass_count` and `shot_count` count the available proposals. `distance` is the bench’s distance to its attack target in metres. `gap` measures the puck to blade gap.
- `p_*` gives the five final action probabilities. `value_*` is the corresponding score **after** the bench's preference adjustment, with zero for a missing action. The bench takes the largest probability. `intent_*` is the imitation model's preference earlier in the decision. `has_pass` distinguishes a missing proposal. When available, `pass_value` is `value_pass`. The estimates `progress`, `secure` and `stolen` are forecasts from this proposal. None of those is an observed outcome.
- `frames` covers the call and up to eleven following commands. `aim_changes` counts changed roll, pitch or yaw commands. `path_changes` counts commands whose explicit 100 Hz wrist mask or target sequence differed. `changed_commands` counts their union and `wrist_changed` flags any such change. `feet_changes` counts changes in the five skating inputs. `following_frames` and `following_changes` repeat the wrist count for the next twelve commands **excluding** the call. Both windows stop at the end of the shift. Maximum absolute differences of 0.00002 or less are ignored.

## Get the controls in NumPy

[Eight small numeric files](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-bench-v1) contain both benches' calls and the proposed commands and wrist paths of slots 0 and 5. The first command checks dimensions, distributions and clocks. The second also downloads the full match recordings, re-scores the games and compares all 3,156 choices against the table.

```sh
python -m examples.decisions all --fetch
python -m examples.decisions all --fetch --check
```

```python
from examples.decisions import plans

for leg, outcome, data in plans("cradle-full", fetch=True):
    print(leg, data["coach"].shape, data["wrist"].shape)
```

Each leg keeps its own clock. The eight files span **272,992 physics ticks**. [The reader](decisions.py) splits the arrays by their recorded lengths before validating them. The raw 36-column proposal rows follow [the bench log](../phl_brains/ctu/roster/team/scrimmage.py). Column 14 (zero based) is an extrapolated shot width that can be extremely large. Use the verified CSV columns for pass analysis. Both `peak` values were zero on every leg.

## Reconstruct it without a game

Use the [house inference environment](../SANDBOX.md) with Python 3.11–3.13, NumPy 2.3.5 and CPU PyTorch 2.11.0. The first run downloads the public team tape and inference parameters, verifies their digests and writes one shift to a new folder. Omit `--leg 1` for the full pack. The reader accepts any of the eight team packs listed in [bench.py](bench.py). Only packs in the checked-in CSV have reference choices.

```sh
python -m examples.bench team-2v2-g --leg 1 --fetch --replay local/bench-example
```

[The program](bench.py) replays the complete shift from the original opening, including frames with no new choice. It checks the recorded physics against the score. Then it compares all untouched players’ 30 Hz commands and 100 Hz wrist paths against the house output, including both goalies. It stops on mismatch. The maximum error across all eight sets was zero. Only the two entry slots can override controls. The original bench does not log whether an identical input was assigned again, so the comparison can detect only changes.

The output includes a CSV and one numeric NPZ per leg. `red` and `blue` contain the raw choices. `coach` and `wrist` contain the two proposed control streams before entry edits, in slot order 0 then 5. `peak` holds the largest command and wrist discrepancies among untouched players. Load with `allow_pickle=False`. Future outcomes and bench proposals are for offline analysis. The competing skater can read only its [public sensors](../REFERENCE.md).
