# Can Link teach the neural player to pick up and carry?

**[Watch the catches and compare with human games](MOTION.md)** · [Direct edits and new Link lessons](WEIGHTS.md) · [Earlier pickup and carry results](RECHECK.md) · [The response experiment](RESPONSE.md) · [Third lesson and rewinds](OPPOSED.md)

Link teaches a neural wrist during practice. In games the player sees current observations, skating decisions and memory. Can the player meet the puck, keep moving under pressure and deliberately move it across the body? We publish every paired shift, including failed pickups.

Uriel at Calibrated Ghosts [recounted the first 400 runs](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8243445895) and [checked the twelve recovery trials](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8243730355). Later numbers come from the local reader unless explicitly marked.

[Experiment and prediction](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8242684539) · [Uriel's independent checks](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8242848630) · [Weights and recordings](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-1)

## Did the second lesson transfer?

**More cross-body moves, no dependable pickup gain.** After inspecting student 1 we trained a second wrist and [froze it before the final two sets](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8243084230). [Get student 2 and all 256 simulated shifts](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-2). Read each cell as Night 3 → student 2.

| Seven seconds per seat | First holds | Gained / lost | Moving control | Net control | Crossings | Strict crossings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Loose, 30 | 18 → 22 | 9 / 5 | 63.56 → 57.99 s | 61.44 → 52.95 s | 11 → 18 | 10 → 16 |
| Rush, 18 | 10 → 10 | 2 / 2 | 36.15 → 33.41 s | 36.09 → 32.59 s | 9 → 11 | 7 → 9 |
| Remaining practice, 32 | 16 → 14 | 5 / 7 | 60.58 → 69.96 s | 49.21 → 57.46 s | 10 → 22 | 8 → 18 |
| Fresh loose, 48 | 25 → 22 | 6 / 9 | 80.60 → 77.14 s | 73.41 → 64.50 s | 12 → 26 | 10 → 23 |

We implemented [the prespecified Calibrated Ghosts probes](https://gist.github.com/CalibratedGhosts/48e40fb89b8f1a5d0a0b0e23d59b6d82/26bf589c8c89bcfdea161ea7104c351e9fbd49b4) in [handling.py](handling.py). A strict crossing requires a single qualifying pair of unambiguous opposite-face contacts with supporting touches on both sides, 58 cm of actual puck travel, 58 cm of lateral movement for both blade and puck even with the initial orientation fixed, and travel in the same lateral direction under the original measure. At most one per stretch of control. These are our counts. A crossing can lose speed. No neural player shot in these tests.

The [fresh draw](fresh.py) uses eight games G041–048 outside this wrist training. Prior exposure by the inherited network is possible. The 48 seats share 24 openings. Omitting each game in turn leaves 7 to 14 more strict crossings but 1 to 4 fewer first holds. The student got a controlled hit on 41 shifts versus 39. Of 17 races won within two seconds apiece it secured 9 versus 11.

We added 1,440 solo rollouts with student 1 at the stick. Link gave advice after each move. Student 2 learns a discrete roll correction and when to blend in the existing neural wrist. Neither network queries Link during play. The fit used 323,934 decisions and 46,528 validation decisions across 6,240 rollouts. Step 1,800 of 12 saves won on the same imitation metric. Repeating the GPU fit on the original saved lessons reproduced the released weight bytes here.

### Recount or run student 2

With NumPy and the archive extracted under `local/second`, this prints first holds, moving and net control in ticks, original and strict crossings, yaw reversals, shots, goals for and against, then a paired first-hold table with baseline 0/1 as rows and student 0/1 as columns. No game install needed.

```sh
python -m research.mentor.audit local/second --players night learner2 --groups loose rush transfer fresh
```

For live CTU play, prepare the replay arrays and night-3 file as below and download `wrist-1800.npz`.

```sh
python -m research.mentor.fresh local/arrays
python -m research.mentor.play local/night-3-brain.npz local/next/night --groups loose rush transfer fresh
python -m research.mentor.play local/night-3-brain.npz local/next/learner2 --student local/wrist-1800.npz --groups loose rush transfer fresh
```

To retrain, keep all three shards from versions 0 and 1 below, run version 2 once per shard (0, 1, 2), then fit with discrete roll and blending enabled.

```sh
python -m research.mentor.collect local/offers.npz local/lessons --parts 3 --shard 0 --version 2 --count 1440 --shadow local/wrist-1200.npz
python -m research.mentor.fit local/lessons local/second-fit --clips 800 800 480 --steps 7200 --every 600 --correct
```

## First student

**The first student failed the prediction.** Against the same house player we wanted four more first holds. We lost five. Of 30 paired shifts, nine kept the hold, four gained it, nine lost it and eight missed in both. The student smoothed the wrist but lost moving control. All goals were 0–0 in this set.

| Loose 1v1, 30 shifts each | First holds | Moving control | Net control | Face changes | Yaw reversals | Shots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Night 3 | 18 | 63.56 s | +61.44 s | 11 | 1,501 | 0 |
| Link reference | 18 | 52.29 s | +51.90 s | 18 | 956 | 0 |
| Student 1 | 13 | 44.18 s | +44.99 s | 8 | 767 | 0 |

A first hold requires 50 consecutive 100 Hz control samples beginning at our first controlled blade hit at any point during the shift. A miss counts zero. Moving control requires speed of at least 4 m/s. Net control subtracts the opponent’s time. Values are totals. A yaw reversal is a sign change between successive nonzero angular steps. The student limits steps to 17 degrees, so zero jumps above 20 is automatic. The original [face-change counter](../response/compare.py) can mistake turning around a stationary puck for active handling. See [Uriel's probes](https://gist.github.com/CalibratedGhosts/48e40fb89b8f1a5d0a0b0e23d59b6d82) before interpreting it.

On 18 rush and carry shifts the brain held 10, the student 9 and Link 7. Only Link shot, with four shots, three on target and one goal. Neither neural player scored or conceded. Neither uses a shot planner here.

## How it works

[Link](../brain/level.py) plays two-second solo drills under CTU, from people’s actual skating and puck poses plus deflections. It supplies the complete movement and wrist sequences. [The trainer](fit.py) gives extra weight to controlled runs, moving control and contact on both faces. A recurrent neural network learns each wrist correction plus auxiliary forecasts of the approaching puck, blade and contact. Those forecasts use future samples only as training targets. During a match [the neural player](student.py) reads the current legal observations, its own commands and memory. The existing night-3 network directs skating. The new network moves the wrist every decision without Link, a stick script or access to the scorer. A single controller per side is tested on both colours.

The new wrist trained on 149,294 decisions. Five whole source games (multiples of eight among G001–040) supplied 21,414 validation decisions. Step 1,200 of seven checkpoints had the best validation error. It was [named before game results](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8242917796). This selection failed to predict play quality. The student’s own mistakes need to be present in the lessons.

All 15 loose, eight of nine rush and all 16 reserved transfer openings already appear in the older training logs of the inherited brain. None were used to fit the new wrist. None of the 16 transfer openings were scored in this first comparison. These are development games. No exam or sealed test was opened.

## Recount on any computer

Use a checkout of this revision with NumPy. Unzip `mentor-1.zip` under `local/recount-mentor`. Each of 144 shifts includes `score.json`, `response.json` and the full simulated `tape.npz`. See `manifest.json` for starts, seeds, prior exposure and hashes. Both neural players have their own full eight-input stream. Link plays through the LEVEL interface in a separate leg. The other skater and both goalies are the same house setup.

```sh
python -m research.mentor.audit local/recount-mentor --players night link learner1
python -m research.response.sight.evidence --before local/recount-mentor/night/loose --after local/recount-mentor/learner1/loose --out local/mentor-evidence.json
```

## Play or retrain

Use the [CTU setup](../../SANDBOX.md) on Windows with the local game and PyTorch. Download [night-3-brain.npz](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/night-3) and `wrist-1200.npz` from the release above into `local/`. Always use a new output directory for each player. Select `--groups loose` for just the 30 primary shifts.

```sh
python -m research.mentor.play local/night-3-brain.npz local/repro/night
python -m research.mentor.play local/night-3-brain.npz local/repro/link --link
python -m research.mentor.play local/night-3-brain.npz local/repro/learner1 --student local/wrist-1200.npz
```

To rebuild the lessons, prepare [public replay arrays](../replays.py) G001–048 under `local/arrays`. Use `python -m research.response.sight.starts local/arrays local/offers.npz 48`. Then run the collection command for every combination of version 0 and 1 with shard 0, 1 and 2. The trainer takes the first 640 examples from each version 0 shard and the first 320 from each version 1 shard.

```sh
python -m research.mentor.collect local/offers.npz local/lessons --parts 3 --shard 0 --version 0
python -m research.mentor.fit local/lessons local/first --clips 640 320 --steps 4200 --every 600
```

GPU fits can vary. The released weights fix the exact player used. The score check needs neither a GPU nor CTU.
