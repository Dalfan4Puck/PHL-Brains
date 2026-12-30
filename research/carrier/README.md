# Can a skater turn with a loose puck?

**Still open.** In one solo chase, looking ahead extended the first continuous carry from 2.35 to 7.57 seconds. In one open-ice duel both players together had **less** control. Try this as a pickup candidate. It has no evidence of a team advantage yet.

| | |
|---|---|
| Status | Open, local research |
| Checked | Self-reported. One of the three starts reproduced in a second working tree on the same machine |
| By | Dalfan4Puck with Codex |
| Needs the game | No for the 160-field policy or tests. Yes for the recorded shifts and new practice lessons |

## Give a skater the puck

For [the loose-puck comparison](https://github.com/Dalfan4Puck/PHL-Brains/issues/36), create one callable per active seat. The only input is one current observation in `phl_brains.FIELDS` order. Put the usual proposed controls in the last eight fields. Return order is strafe, drive, sprint, pivot, brake, roll, pitch and yaw.

```python
from research.carrier.pickup import Pickup

skater = Pickup()  # do this once per seat
skater.reset()     # on entry or after a break in the observations
commands = skater(row)  # (160,) -> (8,) at 30 Hz
```

Use `Pickup(skating=False)` to keep the earlier feet with identical wrist feedback. The caller decides who goes for the puck and when to hand control back. Do not share state across seats. On the first frame the skater has no history. For the caller, the test is who has the puck a few seconds later and whether this team creates a chance. A first touch can still be a bad giveaway.

Run a complete local example with NumPy from the repository root. No Puck, PyTorch or external weights are needed for these two commands.

```sh
python -m unittest tests.test_carrier -q
python -c "import numpy as np; from examples.drive.check import data; from research.carrier.pickup import Pickup; row = data()['obs'][0, :152]; print(Pickup()(np.r_[row, np.zeros(8)]))"
```

## Watch a practice shift

Use the [local CTU setup](../../SANDBOX.md). Download [tonight-1-brain.npz](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/tonight-1/tonight-1-brain.npz) to `local/`. This network supplies the last eight fields in the standalone player. The adapter above can take those fields from your existing skater instead. The game uses its regular house goalies.

```sh
python -m research.carrier.play local/tonight-1-brain.npz local/earlier --feedback research/carrier/tracking.npz --seconds 16 --starts 1v0-G075-3460 1v1-G064-7571 1v1-G059-4842
python -m research.carrier.play local/tonight-1-brain.npz local/later --feedback research/carrier/tracking.npz --stride research/carrier/skating.npz --seconds 16 --starts 1v0-G075-3460 1v1-G064-7571 1v1-G059-4842
python -m research.carrier.watch local/later/01-solo local/boards.html
python -m research.carrier.watch local/later/03-both local/rush.html
```

Open the HTML files locally. Each shows the entire recorded shift with synchronized 100 Hz overhead, hand and first-person reconstructions. The camera is approximate. All positions, contacts and control times come from the CTU recording. Use a new output name for another run. For paired legs against the house use `--against house` on a 1v1 start. The solo player is always Red.

## Before the run

- I expected the skater to leave the turn with the puck at speed. The main observation was control while moving at least 4 m/s after a recovery.
- There was no preregistered minimum effect. I tried a key-prediction policy, which repeated a brake, then the version with the skating forecast. I also tried earlier wrist and shot selections. These are development examples, with no acceptance decision.
- Earlier debugging included the public D01 example. Do not treat D01 as independent evidence for this player. No exam openings or exam tapes went into either fit.

## What moves the player

This is a hybrid research skater. The proposal comes from the caller, Flow and its original coach handle the approach and carry, Lanes can get out of traffic, and the existing shot models rank complete wrist motions. The team network does not own the final controls here.

- **Wrist.** Three small networks predict contact, retention, nearby blade and puck positions and speed after each candidate command. Compare actions in the same state and penalize disagreement. With a puck coming towards the player, check where it will cross the reachable arc. Stop a stale release if the puck has escaped. There is no access to the future recording.
- **Skating.** Near a low puck at speeds up to 5.8 m/s, compare 72 combinations of skating keys with two continuations each. Roll the existing learned skating model forward about 0.53 s. Estimate blade reach, speed, room next to the boards, people and nets, and progress toward goal. A human movement model contributes a weak preference. Choose the first four decisions, check the current state during them, then replan. No keys are forced on a timer throughout the play.
- **Limits.** The skate forecast treats a free puck as sliding with drag and a possible board rebound. Its accuracy falls after an impact. The wrist can still cup the puck to one side. A scramble goal does not establish shot quality.

## What happened

Base code `4dee1b2`. Puck B1692 with CTU S5. Both skaters used the same variant for each leg. One shift per configuration and start with a 16 s cap, ending on a goal. All three starts are from the learning split.

| Start | Without skating forecast | With skating forecast |
|---|---|---|
| 1v0-G075-3460, board chase | 5.31 s control, 4.68 moving | 8.33 s control, 7.63 moving |
| 1v1-G064-7571, open ice | 0.70 s Red, 5.24 s Blue | 0.97 s Red, 2.76 s Blue |
| 1v1-G059-4842, rush | 0–0 after 16 s | Blue wins at 7.90 s. No shot credited |

In the board chase both recordings matched through tick 656 inclusive, including the first touch at 645. I counted uninterrupted custody from 645 up to, excluding, 880 or 1402. In the rush Blue touched it last at 735–736. The goal followed a turnover. Running the later rush again on the same computer produced the same tape SHA-256, `5364b5fd00caf2f25239f8de6ff01bec792be82f5fd85cdacd6fa57bbe9bf224`. Another native run may differ.

### One failure to look at

Watch the open-ice duel. The earlier Blue keeps it for 2.78 s from 10.04 s alone. The later Blue has less than that across the whole shift and neither team shoots. Whether an earlier handoff to a teammate helps is open.

## Refit the two models

The committed numeric weights are sufficient for play. To rebuild, first get the training data with the [brain corpus instructions](../brain/README.md). The wrist reader expects the registered training shift collections under `local/`. The corpus reader verifies the source archives. The skating script reads the resulting `local/lessons/G*.npz` files. The solo and 1v1 lessons use the original motor on eight 10 s learning starts, without either new model. Use a new directory for fresh recordings.

```sh
python -m research.carrier.lessons local/tonight-1-brain.npz local/carrier-lessons --pairs 4 --seconds 10
python -m research.carrier.data local local/carrier-lessons local/transitions.npz
python -m research.carrier.fit local/transitions.npz local/track.npz
python -m research.carrier.human local/lessons local/human-keys.npz
python -m research.carrier.stride_fit local/human-keys.npz local/skates.npz
```

The two fit commands accept `--cpu`. The wrist models used 61,396 transitions from D03–D05 and the eight lessons. On 18,759 D06 transitions, contact Brier score was 0.0474 versus 0.1393 for predicting the training frequency. Average next blade error was 1.61 cm versus 15.84 cm for no displacement. Overlapping windows come from the same games. They are not independent contests.

The skating models used G059–G084 and G090–G104, setting aside G065, G076, G081, G094 and G101. In 111,911 check windows they predicted about 48% of the next dominant key combinations, versus about 21% by frequency. Movement keys in the replay lessons are reconstructed. A good key prediction can still brake at the wrong time.

| File | SHA-256 |
|---|---|
| tonight-1-brain.npz | `ab8b531379c0933da4ceda83b2e23e074ea611a7072f74c6e54ebe4c8ab1d15e` |
| tracking.npz | `d1745d383def3b8fcb97d54c3824f48c052a7b8179b7a7d254216603114b2988` |
| skating.npz | `96f45c1ee3764970d0dd8b28faa53089b740c58427c5ecfc644060e329c54384` |
