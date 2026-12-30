# Can one forward keep the puck while skating and still get a shot away?

**[Give the neural skater its hands back](HANDOFF.md)** in carries it predicts are safe. Refit the model without the game or replay a matched 1v1 in CTU. It moved the puck toward the net faster and lost goals. This remains an experiment.

**[Compare learned stick paths in 1v1](MOTION.md)** against Incoming. Motion gained control on loose pucks and lost it on rushes and battles. The guide explains how to refit the model, run both colours and check the tradeoff.

**[Try an incoming puck](INCOMING.md)** from both directions. You can compare the first decision on a CPU with no game installation. In local CTU the same skater takes each deflection with prompt and delayed puck information, then races the house skater in a separate match test.

**[Run the mid-swing correction experiment](READ.md)** for the Read and Fixed 1v1 skaters. Watch two versions start the same stroke, then compare the corrected goal with the high miss. The guide includes nine rushes and fourteen other practice starts.

**[Try the Joint reception experiment](JOINT.md)** to compare eight changed passes with a skater repeating its original inputs. It gets more moving control on passes but loses shots in 1v1. **[Recovery](RECOVERY.md)** remains the comparison skater.

In nine 16-second 1v1 practice shifts, the same Pupil B skater went from 11.44 to 26.38 seconds of moving control. He took one shot off the post, scored zero goals and allowed the opponent more control. **Winning is still open.** This is a playable experiment with a neural player, learned motion models and hand-written selection rules.

| Study | Details |
|---|---|
| Scope | Local CTU S5 practice with one controlled skater, red or blue |
| Evidence | Development, self-reported by Dalfan4Puck with Codex |
| Opponent | Unchanged house, with the same goalies and initial state in each pair |
| Base | PHL-Brains `0bcdc77308f57d1189716a4ed0b31a1c33cbf67e` |
| Inference | CPU, Python 3.13, NumPy 2.3.5, PyTorch 2.11.0. No training or GPU required |

## Try the skater

Use a checkout at the [response-1 tag](https://github.com/Dalfan4Puck/PHL-Brains/tree/response-1). Follow the [local Windows CTU setup](../../SANDBOX.md) with your own Puck and CTU installs. In the same Python environment, from the repository root, download [the four numeric files](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/response-1) into `local/response`. The runner checks every SHA-256 in [the manifest](./__init__.py) before loading the player.

```powershell
gh release download response-1 -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response
python -m unittest discover -s tests -p test_response.py -q
python -m research.response --list
python -m research.response --out local/rush
python -m research.response --start 1v0-G102-12024 --side red --seed 34 --style good --out local/diagonal
```

The default plays red on 1v1-G077-20283. Look near 9.97 s for a 24.2 m/s release and at 10.28 s for the post. The separate 1v0 is against a goalie. A 20.3 m/s backhand released near 7.08 s went on target and was saved. These are selected examples. Each run needs a new output folder. Inspect `score.json` for the referee, `tape.npz` for every decision and physics tick, and `response.json` for the player's attempts. An attempted motion can miss the puck completely.

## Play the comparison

```powershell
python -m research.response --rushes --variant pupil --out local/before
python -m research.response --rushes --out local/after
python -m research.response.compare local/before local/after
```

Both runs use the focal skater of all six rushes and three carries in the 1v1 learning openings, five blue and four red, in sorted order with seeds 900 through 908 and style `teacher`. Each opening runs once per player. The comparison checks the starting state, roles, side and length. Times in the JSON count 100 Hz ticks. You can also compare two single shifts. Use `--variant carry` to remove the shot selector while keeping the skating and handling layers.

| Across 144 seconds | Pupil B | Response 1 |
|---|---:|---:|
| Positive contact with control in the first 0.8 s | 8/9 | 8/9 |
| Control | 18.26 s | 32.66 s |
| Moving control | 11.44 s | 26.38 s |
| Control runs lasting 1 s after a hit | 1 | 6 |
| Longest such run | 1.06 s | 1.63 s |
| Broad lateral sweeps with two controlled contacts | 2 | 5 |
| Requested yaw changes over 20° in one decision | 130 | 5 |
| Of those, with the puck over 4.5 m away | 20 | 0 |
| Board or net contact | 1.89 s | 0.00 s |
| Opponent control | 2.50 s | 12.44 s |
| Our control within 15 m of goal | 2.66 s | 1.24 s |
| Shots / on target / goals for / against | 0 / 0 / 0 / 0 | 1 / 0 / 0 / 0 |

Moving control improved in eight starts. Biggest gain was 1v1-G059-4842 (+3.41 s). The loss was 1v1-G071-23645 (−0.91 s). In 1v1-G063-25676 the blade still trailed a lateral slide and pushed the puck farther away.

A sweep counts at most once per continuous custody run. The first hit must be over 0.40 m ahead. Over 12–74 ticks the puck has to move at least 0.85 m across the body and the blade at least 0.80 m, with another hit and 8 ticks of control to spare. Hits require an impulse over 0.003 during custody. These are motion diagnostics. A turn can count. Inspect the play before judging its quality.

## What is learned and what is chosen

* The [Pupil B](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/pupil-b) recurrent network chooses the skating action. On approach its own blade input is masked as in training. The separate hand controller reads the measured blade and puck. [Course](course.py) checks a short forecast of skating choices when a collision is likely.
* [Hands](hands.py) aims at an estimated arrival, then evaluates bounded changes every 1/30 second. A network trained on human carries supplies likely destinations. A second model trained on 21,930 short CTU trials forecasts contact, velocity, distance and retention for proposed motions over 0.20 s. Selection weights and the initial reach geometry are hand-written.
* [Finish](finish.py) asks a model trained on 11,286 short CTU trials how the puck would leave the blade. It ranks strokes by estimated flight from the puck to the goal, including diagonal shots. The forecast and its decision thresholds can be wrong. Goal-line events come from CTU.

This is a comparison of two packages after exploratory iteration on learning data. More than twenty local trial sets informed the design. There was no preregistered margin or blind test. The setup can isolate an execution failure without attributing the entire gain to one network. The next question is whether the blade can get to the far side of a sliding puck early enough to reverse it while skating into shooting range.
