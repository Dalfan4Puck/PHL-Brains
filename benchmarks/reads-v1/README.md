# Reads v1 · Who touches the puck next?

[Scores by game and slice](scores.json) · [Builder and baselines](../../phl_brains/challenge/reads.py) · [Script](../../examples/next_touch.py) · [Replay data](../../phl_brains/ice/README.md)

Can a player read where a play is going before the puck arrives? The puck leaves a blade fast. A tenth of a second later you name the next player to touch it, or nobody within three seconds. This is a prediction drill on human replays. It does not run Puck or CTU and says nothing yet about winning a match.

## Run it

```sh
python -m examples.next_touch                  # smoke check on bundled clips, no download
python -m phl_brains data --pack 13
python -m examples.next_touch --recent         # score the saved baselines on dev
```

Python 3.10+ is enough. To refit everything, download packs 1–13 and run the command below. It needs about three minutes of processor time in one process. Python 3.10 and 3.13 gave identical models and scores, saved here as `scores.json`.

```sh
python -m examples.next_touch --recent --fit --out local/reads.json
```

## The question

| Choice | Rule |
|---|---|
| Games | Whole games only. Train is packs 1–12, dev is pack 13, test is packs 14–15. Standard 5v5 frames. |
| Continuity | Blocks are joined only if game, shift, roster and offset agree. |
| Release | One player has the only stick event in a tick, it includes an exit, and no blade is still in contact. One-touch plays count. |
| Question | 3 ticks (0.1 s) after the release. No blade may touch the puck in between. Horizontal puck speed must be at least 15 m/s. |
| Answer | The player with the next recorded stick entry in the following 90 ticks (3 s), or nobody. |
| Input | The puck now. All ten players as they were 3 ticks ago. The slot of the player who released it. |
| Scored | The recording covers all three seconds, or a goal ends play. This never depends on who touched the puck. |

Slower pucks are mostly dribbles. On packs 1–12 the same player touched next after 36,144 of 41,526 releases at 5–10 m/s, and after 609 of 19,539 at 15 m/s or more.

A player's body position, body velocity, blade position and fallen state are visible. These are the fields and the delay that [observe.py](../../phl_brains/challenge/observe.py) uses for other players. Contacts, facing, stamina and skating inputs are left out. No player is "me" here, so all ten are delayed. The builder needs no later frame to choose a release or build an input. A test changes every later frame, one at a time, and checks that the question stays the same.

### Awkward cases

- **Simultaneous touch.** Two players can enter in the same tick. Either pick is right. The log loss uses their summed probability.
- **Same player.** The releaser is a valid answer. This is the next touch, not the next distinct player.
- **Goalies.** They can release and touch like anyone else. Only stick contacts are recorded, anywhere on the stick. A pad or body save is invisible as a touch.
- **Rebounds.** Boards, nets, pads and bodies do not end the flight. The next stick touch is still the answer.
- **Goals.** If the puck goes in before another touch, the answer is nobody. We call it a goal when the recording stops with the puck at a goal mouth. In the training packs, 296 of 297 such reads led to a centre faceoff in the same period or ended the game in overtime.
- **End of a shift.** If the recording stops early for any other reason, the read is counted and not scored. That holds even if someone touched the puck first. Keeping only those reads would remove quiet flights and keep touches.
- **Light touches.** They count. In the training packs, 3.5% of touches changed the puck's velocity by less than 0.5 m/s.

## How often each answer occurs

| | Train | Dev |
|---|---:|---:|
| Games | 120 | 10 |
| Releases | 19,539 | 1,415 |
| Scored | 19,250 | 1,388 |
| Teammate | 6,628 | 449 |
| Opponent | 4,981 | 308 |
| Opposing goalie | 1,407 | 116 |
| Own goalie | 204 | 12 |
| Same player | 579 | 31 |
| Nobody in 3 s | 5,208 | 458 |
| of which goals | 297 | 28 |
| Simultaneous | 243 | 14 |
| Not scored | 289 | 27 |

## Development scores

Pack 13, 1,388 scored reads from ten games. **We have not run the test split.** Every number learned from data uses the training packs.

| Baseline | Name in the file | Top-1 | Right team | Log loss | Top-1 by game |
|---|---|---:|---:|---:|---:|
| Always nobody | `nobody` | 0.3300 | 0.3300 | – | 0.297–0.381 |
| Nearest other blade | `nearest` | 0.0648 | 0.3199 | – | 0.027–0.085 |
| First on the straight line | `straight` | 0.3919 | 0.4827 | – | 0.335–0.471 |
| First on the path, with rebounds | `rebound` | 0.4697 | 0.5548 | – | 0.405–0.577 |
| Training frequency by role | `roles` | 0.3300 | 0.3300 | 2.0916 | 0.297–0.381 |
| **Race** | `race` | **0.5778** | **0.6354** | **1.0918** | 0.492–0.647 |

"Right team" asks whether the picked player is on the team that touched the puck. Nobody is its own side. Lower log loss is better. The first four rows make a hard pick, so their saved log loss only reflects the 0.000001 probability floor.

- **First on the path.** The puck loses 3.0% of its speed every tenth of a second, or 4.3% at 25 m/s and above. A rebound keeps 19% of the speed into the boards. These are medians over free flight in the first and last training packs. A player coasts for up to 0.6 s, reaches 0.25 m at once and covers 4.5 m/s after that. The last two numbers gave the most right picks on 2,400 training reads. The straight-line row uses the same numbers and stops the puck at the boards.
- **Race.** Every tenth of a second each player may touch the puck, if nobody has yet. His chance depends on how far he is from the puck's path at that moment, whether he can get there at 7 m/s, how fast he is already skating to it, his blade, the height and speed of the puck, whether he is a goalie and whether the puck has crossed the goal line. It has 14 weights, fitted by Newton steps in the standard library on the same 2,400 reads. The inputs were chosen by fitting on nine training packs and checking on packs 1, 5 and 9.

The race beat the rebound pick in all ten dev games. The gain is 10.8 points of top-1, with a 95% interval of 7.6 to 14.1 from resampling whole games.

### What we learned

- **Being nearest means little.** On dev the closest other blade touches next 6% of the time.
- **Play the rebound.** Following the puck off the boards adds 8 points of top-1 over the straight line.
- **Watch who is already skating to the spot.** Without that input the race lost 4 points of top-1 on the held-out training packs.
- **The race is not told who is on which team.** Adding it changed the held-out log loss from 0.9664 to 0.9662.
- **Opponents are harder to read than teammates.** On dev the race finds 62% of teammate touches and 44% of opponent touches.
- **There is room left.** In a scratch test a small neural net on the same view matched the race's top-1 on packs 1, 5 and 9. Its log loss was 0.91 against 0.97. Better probabilities look like the next step.

| What happened next, on dev | Reads | Race top-1 | Rebound top-1 |
|---|---:|---:|---:|
| Teammate | 449 | 0.6236 | 0.5390 |
| Opponent | 308 | 0.4351 | 0.4156 |
| Opposing goalie | 116 | 0.6983 | 0.6552 |
| Nobody | 458 | 0.5939 | 0.4061 |

These rows are sorted by the answer. A predictor that never says nobody looks good in the first three, so read a whole column together. The slices in `scores.json` use only what is known at the question, such as a puck heading on net. Use those to compare two predictors.

## A next touch is not a completed pass

Print the contacts of any read with `--show`.

```sh
python -m examples.next_touch --show E03-51/124
```

| Read | What happened |
|---|---|
| `E03-51/124` | The puck leaves slot 0 near the goal at 32 m/s, goes past the goal line and comes back off the end boards. A teammate touches it 37 ticks after the release, behind the goal line. The label is *teammate*. It looks like a missed shot and a recovery. |
| `E04-54/122` | A shot-speed release turns sharply with no recorded stick contact. A teammate touches the loose puck 88 ticks after the release while it is 2.3 m up. An opponent touches it one tick later. The label is *teammate* with no clear control. |
| `G005/5/3727` | A teammate touches a 35 m/s puck in front of the net after 9 ticks. The opposing goalie touches it on the next tick. A pass, a tip and a shot all fit the label. |
| `G001/6/2136` | A teammate and an opponent enter in the same tick, 92 ticks after the release. Neither can be called the receiver. |

The first two are bundled, so `python -m phl_brains watch E03-51` shows the play.

## Limits

- The data has no intended receiver, no shot label and no possession label. A good score means reading the next touch, not passing or defending well.
- A nobody answer can hide a pad save or a body block. We cannot count those.
- The builder waits for 0.1 s with no touch, so it leaves out quicker deflections and blocks. It also skips releases with two blades in the same tick.
- Dev has ten games, all on build 1692, and they are harder than any training pack. The rebound pick scored 0.470 there and 0.479 to 0.532 on the twelve training packs. Nobody was the answer in 33% of dev reads and in 24% to 30% of reads in each training pack.
- Reads within a game are not independent, and people may recur across games. An interval from ten games is rough.
- The path ignores nets, posts and bodies. The race assumes that a player keeps skating the same way for half a second.
- The bundled clips were chosen by a later contact and are short. Dev has 12 scored reads there. Use them to check that code runs, never as a score.
- The question comes at a release. It does not measure positioning before the puck is played.

## Try your own

Write a function that takes a `View` and returns eleven probabilities, slots 0–9 and then nobody. They must sum to one.

```python
# mine.py
def predict(view):
    puck, players, releaser = view
    return [1/11] * 11
```

```sh
python -m examples.next_touch --recent --entry mine:predict
```

The script prints your gain over the race with an interval from resampled games. Fit on packs 1–12 with `phl_brains.challenge.reads.recent("train")`. Give a model only `read.view`. The other fields contain the answer. Freeze your predictor before running `--split test`, run it once and report both results. A change to the population, horizon or inputs needs a new version name.
