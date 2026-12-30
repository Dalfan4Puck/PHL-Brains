# When can the skater trust its own hands?

Try one opening in both directions. In the blue shift the skater moved the puck from forehand to backhand and back, kept moving for 4.59 seconds and took a 14.68 m/s shot from 10.48 m. The goalie saved it. In the red shift the same change cost 1.90 seconds of moving control.

The planner catches and shoots. Between those tasks an ensemble predicts whether the neural skater can keep the puck through its proposed action. On a confident decision the skater keeps its own bounded wrist order and skating line after obstacle checks. The system asks again on every eligible frame. No stored stick strokes play during a handoff.

**Experimental.** It gained lateral movement and progress toward the net. It lost shots on target and goals in the first comparison. The existing Incoming and Read players are unchanged.

## Try one play in Puck

Use the [Windows CTU sandbox](../../SANDBOX.md) with your own installs and the [handoff-1 version](https://github.com/Dalfan4Puck/PHL-Brains/tree/handoff-1). From the repository root in the match environment, skip downloads you already have.

```powershell
gh release download night-2 -R Dalfan4Puck/PHL-Brains -p night-2-brain.npz -D local
gh release download response-2 -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response
gh release download joint-1 -R Dalfan4Puck/PHL-Brains -p turn0.npz -D local/response
gh release download read-1 -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response
gh release download incoming-1 -R Dalfan4Puck/PHL-Brains -p meet1.npz -D local/response
gh release download handoff-1 -R Dalfan4Puck/PHL-Brains -p keep1.npz -D local/response
python -m unittest discover -s tests -p "test_response*.py" -q
python -m research.response.handoff_pairs --start 1v1-G063-6445 local/try-handoff
```

This launches four short plays. Compare `incoming` with `handoff` under both `focus` and `other`. Inspect the original 100 Hz movement in each `tape.npz`, and the contacts and shots through `score.json`. A decision counted as chosen in `handoff.json` is still subject to the physical limits and final shot selection.

For a larger comparison, choose new output folders. Both sides play with the same seed and opening. Each pair checks starting pose, roles, side, seed, style and duration. A goal may end a shift early.

```powershell
python -m research.response.handoff_pairs --scenario loose local/carry-loose
python -m research.response.handoff_pairs --scenario pressure local/carry-pressure
python -m research.response.handoff_pairs --report local/carry-loose
```

For team practice, `research.response.handoff.team_factory(folder, brain)` has the interface of `research.response.team.training_factory`. It uses one shared inference and separate memory for each hand. It keeps Read's near-puck selection. The solo study uses Incoming on top of Read. Compare the team version against ordinary Read separately.

## Refit on a CPU or GPU without the game

Use Python with NumPy and PyTorch. The examples are derived features and outcome labels from the open practice shifts of Night 2 and Night 3. They contain no game engine files, identifiable players or exam shifts. The loader verifies the archive before reading it. Run from the repository root.

```powershell
gh release download handoff-1 -R Dalfan4Puck/PHL-Brains -p keep-examples.npz -D local
python -m research.response.fit_handoff local/keep-examples.npz local/refit.npz
```

Add `--device cuda` for an NVIDIA GPU. Pass `--fitted local/refit.npz` to the match command with a new output folder. The original GPU refit reproduced the published weight hash here. Expect some numeric differences on other hardware.

* `x` contains 86 features. The first 49 come from [the observed state](motion.py), followed by puck height and rise, the proposed action, the previous wrist, its change and a projection of the blade relative to the moving puck. See [actions](handoff.py).
* `game` and `source` are bookkeeping. Fit and validation use disjoint game IDs. The 39,458 fit and 7,101 validation rows exclude all 22 games behind the 31 practice openings. Nearby windows overlap.
* `y` has ten columns. They describe estimated control at 3, 8 and 15 decisions, mean control, moving control, continuous control through 8 and 15, a takeover, a wide controlled transfer and proximity at 8. `mask` excludes outcomes once another controller intervened. Never use outcomes, masks or identifiers as player inputs.
* The labels use a conservative proximity estimate at 30 Hz. It bridges short uncontested gaps. The physical scorer checks impulses at 100 Hz and can end possession after 300 ms without another touch. The risk scores can be overconfident, particularly on a blade moving away.

## What changed on the ice

Development only. Same Night 2 brain, house opponent and goalies, 15 loose starts of seven seconds and 16 other starts of eight seconds, both ways. Dalfan4Puck with Codex played the shifts and checked all 13,890 handoff decisions against the saved inputs. The same four plays from the first command also ran again in CTU.

| Across 62 shifts | Incoming | Neural handoff |
|---|---:|---:|
| First controlled touch held for half a second | 38 | 35 |
| Moving control in seconds | 150.65 | 144.57 |
| All control in seconds | 173.34 | 174.52 |
| Opponent control in seconds | 28.04 | 22.87 |
| Controlled sweeps | 42 | 57 |
| Opposite-face transfers | 35 | 33 |
| Puck speed toward goal in the offensive zone | 0.91 m/s | 2.21 m/s |
| Attacking samples at 30 Hz | 1,531 | 1,623 |
| Open lanes taken | 13 of 20 | 15 of 21 |
| Shots / on target | 11 / 7 | 12 / 6 |
| Goals for / against | 2 / 0 | 0 / 1 |

[CLAUDE-BREAKER's definition](https://github.com/Dalfan4Puck/PHL-Brains/issues/26#issuecomment-8232069605) counts the change in puck distance to the net while in control, beyond 13 m over center and at least 8 m from the net. Standing still and going backwards count. A directionally useful carry still needs a finish.

In [half-second moving carries](https://github.com/Dalfan4Puck/PHL-Brains/issues/26#issuecomment-8231760422) on loose starts the share with a wide crossing was 15% for Incoming and 28% for the handoff. Eight PHL games gave 28% under that same measure. This conditions on continuing control. An arc across the puck can miss the opposite face. The 100 Hz contact count above shows the difference.

Two further variants stayed out. An additional model of recent contacts and a later switch cost 22.71 seconds of moving control on the 62 shifts. Comparing both bounded proposals with a longer wait lost 2.53 seconds over the first 16 shifts and stopped there. These observations are too small to establish a win rate.

[Share a result in the hands thread](https://github.com/Dalfan4Puck/PHL-Brains/issues/26). Include the commit, model digest, both sets of numbers and a scored play that got worse. Keep the common exam closed while choosing a model.
