# Can the forward escape a jam and rejoin the play?

**Yes on two problem rushes. Scoring strength is still open.** [Watch all three players at once](https://dalfan4puck.github.io/PHL-Brains/drive/escape.html) or [download the two new series](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-recovery-v1). We changed the skating after a stall. We kept the same wrist and shot selector. The original player sometimes held forward against the net for more than ten seconds.

## Compare the two rushes

We tested two variants of [Flow Active](../../examples/flow/README.md) against Gather with goalies in CTU S5. The problem appeared on both sides of the D03 development start. We deliberately picked this case because we had seen the skater get stuck.

| Player | Stalled against the net | First sustained speed, rush 1 / 2 | Back within 2.8 m of the puck, rush 1 / 2 | Moving control |
|---|---:|---:|---:|---:|
| Active | 22.34 s | 16.01 s / never | 18.08 s / never | 9.35 s |
| Exit | 1.82 s | 7.83 s / 6.81 s | 10.18 s / **7.29 s** | 12.31 s |
| Lanes | **1.31 s** | **1.40 s / 4.69 s** | **6.48 s** / 10.62 s | **13.53 s** |

The first skating change occurs at decision 335 in [rush 1](https://dalfan4puck.github.io/PHL-Brains/drive/escape.html?rush=1) and decision 540 in [rush 2](https://dalfan4puck.github.io/PHL-Brains/drive/escape.html?rush=2), counting from zero. All skaters, commands and physics agree up to that point. The viewer checks these lead-ins before building the clips. A stall against the net is actual net contact below 1.35 m/s while the puck is more than 2.8 m away. Speed means the first 250 ms continuously above 3 m/s. Time to speed and time to approach start at the intervention. Getting close to the puck is only an approach. Moving control uses the game's recorded touches and the [custody measure](../../phl_brains/ctu/score.py).

Exit backs away, then tries the same crowded lane again in rush 1. Lanes gives itself room to turn. In rush 2 the extra room costs time chasing the puck. Nobody scores or puts a shot on target on these two rushes.

## Check the full series

| Player | Goals | Shots on target | Placed | Custody | Moving custody | Stalled near obstacles | Holding forward while stalled |
|---|---:|---:|---:|---:|---:|---:|---:|
| Active | 1–0 | 4 / 10 | 2 | 98.10 s | 79.82 s | 29.69 s | 29.60 s |
| Exit | 1–0 | 4 / 13 | 2 | 104.04 s | 84.72 s | 6.64 s | 2.84 s |
| Lanes | 0–0 | 4 / 11 | 3 | 104.75 s | 86.79 s | 4.34 s | 2.27 s |

Each row covers six starts, played on both sides for up to 30 seconds each with a goal ending the shift. The Active and Exit clocks ran for 349.70 s, Lanes for 360 s. These are totals. The broader stall count adds board contact, proximity to the frame, the opposing skater within 0.95 m or the opposing goalie within 1.2 m. See [events](recovery.py) for the exact masks. **Most of the difference comes from the two rushes above.** On the other ten legs Active stalled for 2.69 s, Exit for 1.90 s and Lanes for 1.90 s.

**Why the 0–0 needs context.** On five of the twelve legs, a change in skating came first for both variants. On three other legs per variant the 100 Hz physics diverged before any new command. That includes the Lanes run of the seventh leg, where Active and Exit scored. The other four legs per variant were identical. Keep the scores, report the early differences, and collect fresh starts before generalizing.

We also tried Lanes as one forward with three house skaters and a goalie against a side with one Cradle Lines entry in 5v5. It controlled the puck for 31.02 s across 12 shifts and made no completed transfers or shots. The stock forward in the same slot had 23.30 s of custody, five completed transfers and two shots. That compares the whole forward to the stock player. It does not isolate the recovery change. Check team play separately before replacing any house skater.

## Recount and watch with NumPy

Use the repo root and NumPy 2.3.5. No game installation is needed. The first command fetches and verifies the original Active series and two new recordings into `local/flow`. It audits all 36 tapes. Use `--folder` to select another directory.

```sh
python -m research.teamplay.recovery --fetch --audit
python -m research.teamplay.film --verify
python -m unittest discover -s tests -p "test_recovery.py"
```

Each set includes a JSON result, a ZIP of numeric tapes, and the 160 public inputs on every 30 Hz decision. `recovery.shifts("lanes")` yields the leg number, results, tape and observations. Inputs are sufficient for decisions. Reserve contact labels, future positions and the other players' commands for analysis. [Source and hashes](recovery.py) · [Video data builder](film.py).

## Run a new match

Set up the [sandbox](../../SANDBOX.md) with your own B1692 and CTU S5 installation. The default Drive shot selector ships with the repo.

```sh
python -m research.teamplay.exit local/short --starts D03
python -m research.teamplay.exit local/long --lanes --starts D03
python -m research.teamplay.exit local/full --lanes --format 5v5 --against examples/cradle-lines.brain.json
```

For the recorded experiment use the [pinned, reviewed Finish selector from Claude](../flight/ATTACK.md#run-new-physics). Then verify the original decisions and play both sides. The recorder used the experimental source before cleanup, so runner manifests identify that source. A fresh simulation can diverge after a collision.

```sh
python -m research.teamplay.recovery --check
python -m research.teamplay.exit local/exit-finish --release finish
python -m research.teamplay.exit local/lanes-finish --release finish --lanes
```

With Finish, the public code matched all 10,491 Exit and 10,800 Lanes commands to within 0.00002. It produced 14 and 12 swing requests respectively. Output parity is measured with recorded observations.

## Train your own proposal network

The public replays contain the movement examples. The extraction uses NumPy. The trainer also needs PyTorch. Use a CPU build for the small example. It makes eight updates using one game. On machines without the game, training and offline checks work independently of the native match runner.

```sh
python -m phl_brains data --pack 6
python -m research.teamplay.lessons local/replays local/courses --games 1
python -m research.teamplay.train local/courses local/small.npz --smoke
```

For the full run use a CUDA build of PyTorch or select `--device cpu`. Training writes only numeric tables to a fresh output. The commands below run the full training, then use the result in the local sandbox.

```sh
python -m phl_brains data --pack 6 7 8 9 10 11
python -m research.teamplay.lessons local/replays local/courses
python -m research.teamplay.train local/courses local/mine.npz --device cuda
python -m research.teamplay.exit local/my-rush --weights local/mine.npz --starts D03
```

- [Extraction](lessons.py) uses only public training games G059–G104. We fit on G059–G084 and G090–G104, holding G085–G089 aside for development. The local rebuild matched all 46 cached game arrays. It selected 790,643 eligible observations across 41 fit games.
- The [trainer](train.py) learns 112 representative 32-decision keyboard sequences and a 133,496-parameter network. It takes recent motion, local traffic, both goalies, the puck and an intended outcome. During training, achieved progress, reach, displacement and time at low speed supply that intent. The printed key agreement has this conditioning information and does **not** measure playing strength. In a match [the player](lanes.py) requests the outcome using only current and past inputs.
- After 7,400 updates the rebuilt archive matched [the shipped weights](lanes.npz) byte for byte here. CUDA reductions, PyTorch versions and different hardware can change a fit. Record your own digest. The runner checks the numeric schema and reports the digest used.

## What the player controls

[Exit](exit.py) waits for five slow off-puck decisions near an obstacle. It compares 37 routes using both [Relay 8 predictors](TRAFFIC.md), discounts disagreement, and reserves only the feet for 12 to 20 decisions. It yields earlier for an incoming puck, close control, a planned shot or a fall.

Lanes tests those routes plus 21 from the learned proposal network. It commits to the first course for up to 28 decisions. While returning to play it reconsiders every eight decisions, using momentum, traffic and predicted distance to the puck. There are hand-written eligibility and ranking rules around the neural forecasts. A useful next test is to learn **when to give control back**. Keep the matched starts, report the time back to the puck and the passes, and show both the best and worst rush.
