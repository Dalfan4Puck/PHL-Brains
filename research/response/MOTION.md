# Can a human stick path help the skater carry the puck?

**Keep [Incoming](INCOMING.md) as the comparison.** Motion gained 12.12 seconds of moving control across loose-puck starts, then lost 21.43 across the second set. The second result failed the [criterion posted before the run](https://github.com/Dalfan4Puck/PHL-Brains/issues/26#issuecomment-8230704258). Motion is available for study. It is off by default.

## Record one attempt in local CTU

Use the [motion-1 checkout](https://github.com/Dalfan4Puck/PHL-Brains/tree/motion-1), the [match Python environment](../../SANDBOX.md), and your own Puck and CTU installs. Run from the repository root. Skip files already present. The runner checks the published hashes. Use a new output directory each time.

```powershell
gh release download night-2 -R Dalfan4Puck/PHL-Brains -p night-2-brain.npz -D local
gh release download response-2 -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response
gh release download joint-1 -R Dalfan4Puck/PHL-Brains -p turn0.npz -D local/response
gh release download read-1 -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response
gh release download incoming-1 -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response
gh release download motion-1 -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response
python -m unittest discover -s tests -p "test_response*.py" -q
python -m research.response.motion_pairs --scenario loose --start 1v1-G080-630 local/first-motion
```

Look at the red player's change of side around 4.8–5.7 seconds. Each arm writes the same [teamplay](../teamplay/README.md) tape format. Find the four shifts under `local/first-motion/<incoming or motion>/<focus or other>/1v1-G080-630`. Check `response.json` for the side and `motion.json` for how many decisions considered a learned path, chose one or changed the highest ranked option. A choice can change even if a conventional path wins.

## Repeat both comparisons

```powershell
python -m research.response.motion_pairs --scenario loose local/loose-pairs
python -m research.response.motion_pairs --scenario pressure local/pressure-pairs
python -m research.response.motion_pairs --report local/pressure-pairs
```

Both arms use Night 2, stored style, one controlled skater against the house skater, and the same goalies. Play both colours. Loose uses 15 openings at seven seconds each, starting with seed 950. Pressure uses the other 16 rush, carry, battle, pressure and pass openings at eight seconds each, starting with seed 5900. Add the zero-based index in sorted order to each seed. The game can end early on a goal. These are development comparisons. No sealed exam was used to pick a version.

| Measure | Loose, Incoming | Loose, Motion | Pressure, Incoming | Pressure, Motion |
|---|---:|---:|---:|---:|
| Shifts | 30 | 30 | 32 | 32 |
| First control by 2 s, ours / theirs / neither | 16 / 6 / 8 | 16 / 6 / 8 | 16 / 12 / 4 | 16 / 12 / 4 |
| Our early wins held 0.50 s | 14 | 13 | 5 | 6 |
| Shifts with a controlled touch by us | 29 | 28 | 31 | 31 |
| First controlled touch by us held 0.50 s | 24 | 24 | 14 | 13 |
| Our control, seconds | 76.07 | 87.44 | 97.27 | 75.71 |
| Our moving control, seconds | 66.91 | 79.03 | 83.74 | 62.31 |
| Opponent control, seconds | 19.30 | 16.54 | 8.74 | 15.70 |
| Two-second carries | 9 | 10 | 10 | 6 |
| Controlled changes of face | 14 | 17 | 21 | 15 |
| Wide sweeps | 15 | 18 | 27 | 19 |
| Yaw order jumps over 20° / while far | 13 / 0 | 15 / 0 | 24 / 0 | 21 / 0 |
| Shots / on target | 5 / 4 | 4 / 4 | 6 / 3 | 9 / 4 |
| Goals for / against | 1 / 0 | 1 / 0 | 1 / 0 | 1 / 0 |

Use [compare.py](compare.py) for the definitions. Times in the JSON are ticks at 100 Hz. The change of face requires two controlled contacts on opposite faces and at least 58 cm of lateral travel by both blade and puck. A sweep requires at least 80 cm by the blade and 85 cm by the puck. Each counts at most once per controlled stretch. Large command jumps are a warning signal. They do not measure the whole motion.

Moving control rose in 16 loose shifts, fell in 13 and tied in one. On the other openings it rose in seven, fell in 21 and tied in four. Add the two sides per opening and only 9/15 and 3/16 improved. Across both sets Motion lost moving time, even though the longest carry got longer in each set. We also tried a separate human similarity score and a skating change in development. Both lost moving time on loose starts and neither is part of Motion.

## How the controller works

The [network](motion.py) sees the current puck, blade, skater, turning rate, nearby pressure and distance to the boards. It proposes 36 possible paths at 0.10, 0.20 and 0.30 seconds. A linear inverse model maps those paths to wrist orders in CTU. The existing short and long contact models in [Join](together.py) evaluate those and the usual pushes, pulls and recoveries. Human likelihood also contributes to the ranking. The skater uses one rate-limited step and measures the puck again.

This is a hybrid controller. It uses learned models and hand-written selection rules. It starts offering new paths only after several near-puck observations while moving above 2 m/s. It leaves the initial reception and active shot routine alone. A different carry can still change the next shot or the next loose puck. No contact labels, future frames or replay identifiers enter the live decision.

In loose practice, 648 of 2,586 eligible decisions chose a proposed path. In pressure practice 578 of 2,322 did. The physical movement can differ from what the network predicts. Check the tape, especially when the skater has to get the blade around a moving puck.

## Train and play your own version

For this part the game is only needed to play. See [the replay reader](../replays.py) for the format of the PHL sample. Download packs 1–4 once. Keep G113 onward out of training.

```powershell
python -m phl_brains data --pack 1
python -m phl_brains data --pack 2
python -m phl_brains data --pack 3
python -m phl_brains data --pack 4
python -m research.response.motion_fit sample local/paths.npz
python -m research.response.motion_fit fit local/paths.npz local/new/motion1.npz
python -m research.response.motion_fit inverse local/response/wrist-fit.npz local/new/inverse1.npz
python -m research.response.motion_pairs --scenario loose --fitted local/new local/my-motion
```

The reference fit uses CPU PyTorch with one thread and seed 27047. The optional `fit --device cuda` needs a CUDA build of PyTorch and can give different weights. The runner records hashes and checks custom array names, shapes, types, scales and finite values against the release. Use your own trusted fits.

The [training script](motion_fit.py) selects continuous, low-puck, moving carries in full-strength human games, with a single likely owner for ten 30 Hz samples. It learns the path families and model from 174,277 overlapping windows in G001–034. Selection used 33,720 windows in G035–040. The test concerns short 1v1 play, so this is a different setting. The inverse fit used 79,764 practice windows from the Night 3 simulator and reserved 24,853 for diagnostics. The release includes the aggregate normal equations in `wrist-fit.npz`. If you have a complete local Night 3 practice folder with `advice` and `shifts`, you can also run `python -m research.response.motion_fit calibrate local/night-3 local/my-fit.npz` to recompute them. The public summary alone lacks some of those tapes.
