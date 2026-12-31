# Does the neural player read the puck?

**The incoming puck changes the first decision.** We tested [student 3](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-3) in 24 solo positions from G041–048. Each was played twice, adding 2 m/s to the puck in opposite lateral directions. We matched body, stick, spin, puck position and random seed. Every first wrist request changed. In 22 of 24 pairs the first yaw request increased on the positive kick.

We then replayed all 60 decisions under the other deflection. To isolate the hands we exchanged just the roll, pitch and yaw between the two recordings while keeping the original skating inputs. To test the feet we exchanged just the first five controls. Every comparison starts a new Puck process. [The reader](exchange.py) checks the actual commands and rejects any difference in the raw samples before commands diverge.

| Two seconds, 48 attempts each | Controlled hits | Half-second first holds | Time in control | Moving control |
| --- | ---: | ---: | ---: | ---: |
| Neural player reacting normally | 47 | 35 | 58.74 s | 49.05 s |
| Wrong wrist, original skating | 34 | 4 | 9.78 s | 6.09 s |
| Wrong skating, original wrist | 40 | 19 | 25.79 s | 22.14 s |
| Both exchanged | 31 | 3 | 7.81 s | 5.41 s |

These are solo starts close to the blade. The original gap is between 0.65 and 1.60 m, with the puck below 16 cm. We sampled three per game with seed 6102 plus game number. Swapping an entire stream prevents later adaptation. This tells us that the correct response matters and that the wrist is specific to the puck's trajectory. It does not tell us how fast the player can correct a surprise halfway through a carry. Different body motion after a hit is possible even with identical skating inputs.

## Check all 192 recordings

Extract `exchanges.zip` from [the response packet](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-4) under `local/probe`. The recount needs NumPy alone. Every sample is from CTU.

```sh
python -m research.mentor.deflect local/probe/reflect3
python -m research.mentor.exchange local/probe/reflect3 local/probe/changes
```

To replay, prepare [offers and Night 3](README.md) and use local Puck with CTU. For parallel work give each command `--parts N --shard i` for all i from 0 through N−1. Finish the first step on all shards before doing the second.

```sh
python -m research.mentor.deflect local/reflect3 --offers local/offers.npz --brain local/night-3-brain.npz --wrist local/wrist-420.npz
python -m research.mentor.exchange local/reflect3 local/changes --offers local/offers.npz
```

## Pickup and carrying against another player

[Student 3's prediction](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8243504888) passed on 40 new starts from G049–058, both colours. The first hold starts on our first controlled blade hit in the shift and requires 50 consecutive samples of control. A miss counts as a failure. Strict crossings use [Calibrated Ghosts' five checks on the same pair of contacts](handling.py), at most one per uninterrupted run. Moving control counts ticks at 4 m/s or faster. Both goalies are active.

| 80 shifts, seven seconds each | Original | Student 3 |
| --- | ---: | ---: |
| Controlled hit | 71 | 74 |
| First hold | 44 | 51 |
| First hold lasting at least one second | 21 | 31 |
| Won a race within two seconds | 35 | 42 |
| Won the race and secured it | 21 | 30 |
| Used both faces during the shift | 44 | 53 |
| Strict crossings | 28 | 40 |
| Moving control | 140.37 s | 157.72 s |
| Control at 6 m/s or faster | 113.14 s | 130.05 s |

There were 19 gains and 12 losses of the first hold. Leaving out one game at a time leaves gains of 5–8 holds, 6–13 crossings and 5.62–21.21 seconds moving. Results varied elsewhere. On G041–048 student 3 lost 18.46 s of moving possession. Across all 208 seats its total moving time was nearly unchanged.

## Two attempts to keep the puck longer

[Student 4](fit.py) learns an extra set of predictions about successive blade contacts and continued possession. We sometimes keep the student's own action when it yields controlled moving contact over two later time windows. Those windows overlap by two samples, so the two periods of activity can be one long touch. Student 4 improved the moving carry at the expense of pickups relative to student 3.

[Student 5](route.py) keeps both recurrent policies frozen. A third network estimates when the pickup has turned into an established carry and blends their neural outputs. Its label requires control on 35 of the most recent 60 samples, including 15 of the last 22, with controlled contact both recently and earlier. These labels are for training alone. At play time it sees the same player observations and command history as the other two networks. Both track the actual decisions. It cannot read the contact counter or call Link.

The selector fit 693,140 decisions from 10,800 sequences. Step 1,800 of ten checkpoints had the best validation loss. At a 0.5 cutoff, precision was 93.3% and recall 93.7% on 86,128 decisions from the five reserved development games. This tests recognition of an established carry. It is not a game result.

| All 208 development shifts | First holds | Strict crossings | Moving time | First clear backhand | Both faces | Hold ≥1 s | Net time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Night 3 | 113 | 63 | 381.26 s | 32 | 101 | 65 | +346.82 s |
| Student 3 | 124 | 106 | 381.39 s | 46 | 129 | 71 | +366.19 s |
| Student 4 | 113 | 109 | 404.03 s | 67 | 129 | 65 | +374.28 s |
| Student 5 | 124 | 110 | 433.63 s | 46 | 132 | 73 | +407.45 s |

A clear backhand requires a backhand impulse without a simultaneous forehand reading on the first controlled hit. “Both faces” requires at least one clear contact each way at any point in that shift. Neither alone establishes a coordinated lateral move. The counts also include an optional stricter hold test requiring a gap under 80 cm and no more than 25 samples since the last controlled impulse for the entire half second. It gives 90, 109, 95 and 110 successes respectively.

Student 5 gained 48.59 seconds on G049–058 and lost 11.65 seconds on the original loose starts. Outcomes on these 208 seats helped guide development. No closed exam was opened. Shots were rare. These experiments do not establish scoring skill. See the [separate comparison plan](REPLICATION.md).

## Reproduce the additional students

Extract each of [packet 3](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-3), [packet 4](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-4) or [packet 5](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-5) to a separate folder. Each contains every original and student shift. Here is the command for the fourth. Substitute `learner3` or `learner5` for the others.

```sh
python -m research.mentor.audit local/four --players night learner4 --groups challenge loose rush transfer fresh
python -m research.mentor.outcomes local/four --players night learner4 --groups challenge loose rush transfer fresh
```

The second script prints additional diagnostics in ticks at 100 Hz. For retraining, first collect all the [solo and opposed training material](OPPOSED.md). The additional opposed series has 360 games with Night in the focal seat. Run the first command for shards 0 and 1. The fourth fit uses 240 of those games, then the selector uses all 360. Keep the training collections separate from any screening runs. For student 4 we selected step 1,200 on the same command error as before. Its fit used 671,800 decisions with 86,128 held out. Rename the resulting `wrist-1200.npz` to `renew-1200.npz` to distinguish it from the first student.

```sh
python -m research.mentor.opposed local/pool local/learn --version 5 --parts 2 --shard 0 --brain local/night-3-brain.npz --count 360
python -m research.mentor.fit local/lessons local/renew --contests local/duels --initial local/wrist-1800.npz --steps 4800 --every 600 --clips 800 800 480 240 320 120 --renewal local/learn
python -m research.mentor.route local/wrist-420.npz local/renew-1200.npz local/route local/lessons local/duels local/learn
```

Student 5's `select-1800.npz` includes both wrists and the learned selection model. Only the Night 3 brain and the normal house files are needed alongside it at inference.
