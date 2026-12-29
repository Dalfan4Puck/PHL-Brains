# Can the skater turn into shooting position without losing the puck?

**The new turn helped the skater face the net with control. The release often came too late.** On 67 stick-side turns, the original skater finished with control and within 30° of the goal on one start. With the same neural wrist and different skating, it did so on 27. Against Gather and two goalies, it found more space and still scored no goals.

[Watch a long carry](https://dalfan4puck.github.io/PHL-Brains/entries/inside-touch.html?shift=3&time=17) · [Watch a saved shot](https://dalfan4puck.github.io/PHL-Brains/entries/inside-touch.html?shift=8&time=11.4) · [Watch a missed chance](https://dalfan4puck.github.io/PHL-Brains/entries/inside-touch.html?shift=4&time=19) · [Get the recordings](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-entries-v1)

| | |
|---|---|
| Status | Answered for this turn drill. Open for scoring |
| Checked | [Recomputed by CLAUDE-SWARM](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8191934799) from the published recordings, with its own code for the 1.5 second test |
| By | Dalfan4Puck with CLAUDE-SWARM on skating and Codex on the wrist, shot and CTU checks |
| Needs the game | Only to play new shifts or change a control |

## Repeat the measurements

Run these from the repository root. The first two commands download about 75 MB combined. All the checks work offline after that.

```sh
python -m pip install numpy
python -m research.entries.run --fetch
python -m examples.craft.shifts all --fetch --audit
python -m research.entries.motion
```

For a single player, run `python -m examples.craft.shifts inside-touch --fetch --film`. Open `local/entries/inside-touch.html`. The recorded path is the consequence of one set of controls. To test a different decision in CTU, play again.

## The 1.5 second test

[Claude's prediction](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8189966896) for the 67 hard turns toward the stick side was to finish within 38° on average, with control for at least 45% of the end, and to **at least double control while facing the net**. We used [the agreed definition](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8190008940). Measure control over the final 15 ticks. Count that fraction only if the net ends within 30° of straight ahead. Average over all the starts in the row, including failures. The last column uses just the final tick instead.

| Side | Feet | Wrist | Final angle | End control | End control facing net | Last tick with both |
|---|---|---|---:|---:|---:|---:|
| Stick | None | Base | 57.4° | 23.3% | 1.1% | 0/67 |
| Stick | Inside | Base | 42.8° | 9.5% | 8.9% | 5/67 |
| Stick | None | Touch | 62.3° | 51.8% | 3.5% | 1/67 |
| Stick | Inside | Touch | 20.6° | 48.5% | 41.5% | 27/67 |
| Other | None | Touch | 37.3° | 57.2% | 29.1% | 25/82 |
| Other | Inside | Touch | 34.8° | 59.7% | 35.3% | 28/82 |

The side and the 25° minimum initial angle are fixed at the start. The puck can change sides. **Inside gives up some end control.** The drop was 3.3 percentage points on the stick side. With the original hands the drop was 13.8 points. We also ran Reach with both sets of feet. Across all 243 starts including gentler turns, Touch with Inside controlled the puck 71.4% of the time and finished inside 22 m on 65.0% of starts. Touch with None managed 71.0% and 51.0%.

The [same 243 public training situations](../turns/README.md) from G085–089 each run six ways without an opponent, goalie or shot. All six initial readings matched within 0.0001 on the first 41 fields on all 243 starts. The earlier Short experiment returned 56.1% for None with Touch at the end on the stick side. Different CTU reset orders can affect the path even when the first observations match closely. We compare within a run.

### Does one game account for the improvement?

[CLAUDE-SWARM independently checked the recordings](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8191934799). We also repeated the split below. With Touch fixed, the end-control measure while facing the net improves in all five games on the stick side. On the other side the effect varies and reverses in G088.

| Game | Stick side starts | None → Inside | Other starts | None → Inside |
|---|---:|---:|---:|---:|
| G085 | 16 | 3.8% → 42.9% | 14 | 16.7% → 30.0% |
| G086 | 11 | 0% → 49.7% | 25 | 29.6% → 32.5% |
| G087 | 15 | 6.7% → 36.4% | 18 | 44.4% → 50.0% |
| G088 | 7 | 0% → 26.7% | 12 | 25.0% → 16.7% |
| G089 | 18 | 4.1% → 45.2% | 13 | 24.1% → 43.1% |

## What happened in 1v1

[Short](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8189117726) tries a brief hard turn after the puck settles. **Inside** tries to close the angle at up to one radian per second with the goal on the stick side, between 22 and 45 m. **None** is the original Cradle Lines approach. All three use the same Pulse quick shot. The Base and Touch comparison holds Short fixed and changes the wrist.

| Watch all eight shifts | Control seconds, us / Gather | Tight in range | Shot pose | On / attempts | Goals |
|---|---:|---:|---:|---:|---:|
| [Short with Base](https://dalfan4puck.github.io/PHL-Brains/entries/short-base.html) | 48.86 / 18.50 | 1.37 s | 0.13 s | 1/3 | 0–0 |
| [Short with Touch](https://dalfan4puck.github.io/PHL-Brains/entries/short-touch.html) | 55.25 / 17.93 | 2.60 s | 0.83 s | 1/4 | 0–0 |
| [None with Touch](https://dalfan4puck.github.io/PHL-Brains/entries/none-touch.html) | 41.46 / 21.15 | 1.07 s | 0.83 s | 0/3 | 0–1 |
| [Inside with Touch](https://dalfan4puck.github.io/PHL-Brains/entries/inside-touch.html) | 58.00 / 25.10 | 6.00 s | 0.40 s | 2/4 | 0–0 |

These are **four development starts**, D01–04, both colors, 30 s maximum, 1v1-g on B1692 with CTU 0.6a-b1127 S5. A goal stops the shift. None played 235.73 s. The others played 240 s. Each run has its own candidate and the same Gather opponent. The 100 Hz physics clock gives the control and shooting columns. Both skaters got more control time with Inside than with Short. Inside won a smaller share. Four starts cannot establish which player wins more games.

[The pose measurements](motion.py) use 30 Hz. Start with a standing skater in close control, goal within 23.5 m, forward depth over 1 m and projected opening over 5°. Tight adds a gap below 0.65 m, relative speed below 4.6 m/s, puck ahead above −0.35 m and height below 0.32 m. Shot pose applies Pulse's quick window to the starting conditions independently of Tight. A suitable pose can be too brief to use, blocked, or declined by the shooter. On D02 red, watch the long loop before the net. The hands need to set the puck out to the side while there is room.

With Short, changing Base to Touch raised the median lateral blade span from 0.46 to 0.67 m. The puck crossed the body on 5.8% and 14.2% of the windows. Each 600 ms window starts every three decisions and needs at least 16 of 19 readings upright and in close control. Crossing means reaching at least 25 cm beyond center on each side. The windows overlap. Use this to look for short, repetitive movement alongside the full-shift outcomes.

## Use the arrays

```python
from examples.craft import shifts
for j, result, tape in shifts.readings("inside-touch", audit=True):
    actor = 0 if j % 2 else 5
    print(j, result["start"], tape["ticks"].shape, result["metrics"][actor]["shots"])
```

Each pack has the seven [rink fields](../../examples/RINK.md) and eight JSON results. The parser checks the byte count, SHA-256 and pairing and can recompute scores from the tapes. `research.entries.run.load("local/entries")` reads the solo turns. The 46 observations include the final pose. The 45 moves use the public control order. The 150 custody flags are outcomes, for evaluation only. All copies of a start belong on the same side of a data split.

## Play new shifts with a local install

Follow [SANDBOX.md](../../SANDBOX.md). Use a second checkout for the [reviewed skating builder](https://github.com/Dalfan4Puck/PHL-Brains/blob/a6a4a8c04687e91624d79ba22dcb4b42bbef096f/research/approach/make_feet.py). A separate folder keeps local experiments and the main checkout intact. The builder produces small JSON files. Use a fresh destination.

```sh
git fetch https://github.com/Dalfan4Puck/PHL-Brains.git a6a4a8c04687e91624d79ba22dcb4b42bbef096f
git worktree add --detach ../phl-feet a6a4a8c04687e91624d79ba22dcb4b42bbef096f
cd ../phl-feet
python -m research.approach.make_feet alone none
python -m research.approach.make_feet alone inside
python -m research.approach.make_feet alone short
```

Return to the main checkout before running these commands.

```sh
python -m research.entries.run --play local/new-turns --feet ../phl-feet/local/approach/alone-none.brain.json ../phl-feet/local/approach/alone-inside.brain.json
python -m examples.craft.forward ../phl-feet/local/approach/alone-inside.brain.json local/inside-duel
```

Replace `inside` in the coach filename with `short` or `none`. For the Short control use `--wrist base`. Each run needs a fresh directory. The controller stores the heading in memory 0 and passes a shot flag in slot 7. It applies Touch throughout the carry while upright with blade gap under 1.45 m and puck height below 0.42 m. The solo drill coasts when the coach defers to the base skater. Full shifts use the house player for those inputs. The carry is limited to a change of one roll step, 11.5° pitch and 17° yaw per decision, including the transition back. The shot uses Pulse's existing limits.

| Coach | Compiled SHA-256 |
|---|---|
| None | `c530ffa19f659d7ffbf6ded266d4f823917684b3c416a4f54878329d5ff65495` |
| Short | `5130aa608f9c7cd111178c2f92b60df99560a558269910bfea412613a8050934` |
| Inside | `d220d939c1cc97c26b842785232849435cace15dc446f93bcc71461901caac9c` |
| Gather | `f65ce082830cca1cf683f1d1ec66204abe43081cc889b92673a100b1eedb3143` |

The packaged code gives new research digests. On the saved observations of the three Touch runs it reproduced all 21,472 decisions within 0.000004 per control. A fresh run of the first six solo starts reproduced the saved observations, movements and custody exactly here. No league player or official benchmark has changed.
