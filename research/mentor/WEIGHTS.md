# Can we fix a pickup by changing the weights directly?

**The direct change missed the pickup target. The two Link-trained wrists met the development criteria.** We saw the clearest improvement in moving the puck from one side of the body to the other. There is still substantial uncertainty about first pickups and almost no evidence on finishing. No new player is in production.

[Follow-up with human replays and the first-touch viewer](MOTION.md) · [All shifts, all five players and the new weights](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-6) · [Decision fixed before the draw](COMPARISON.md) · [Previous draw](RECHECK.md) · [Repeat this work](#check-the-work)

## A new set of 41 games

Each row covers the same 82 seven-second shifts in Puck with CTU, one new loose puck in each game played on both colours against the house skater with goalies. There were 12 open starts, 12 at the boards, 6 at the front, 6 behind and 5 in corners. All players used the same neural skating network. Its actions can change when the new wrist changes what happens next. All starts were from development games. The house brain may have seen these games. We never used the closed test.

| Player | Controlled hit | Held 0.5 s | Held 1 s | Clear retouch | Strict moves | Moving | Outside sustained contact | Shots / on target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Night 3 | 70 | 43 | 19 | 30 | 23 | 131.14 s | 97.78 s | 1 / 0 |
| Student 3 | 76 | 47 | 25 | 29 | 37 | 139.04 s | 107.33 s | 1 / 0 |
| Localized edit of student 3 | 75 | 44 | 29 | 31 | 39 | 155.15 s | 112.92 s | 0 / 0 |
| Student 6 | 75 | 51 | 34 | 38 | 51 | 162.52 s | 135.84 s | 2 / 1 |
| Student 7 | 76 | 48 | 31 | 39 | 49 | 158.18 s | 124.75 s | 1 / 1 |

No goals for or against in any row. A hold starts at a skater's first controlled hit anywhere in the shift, even if the opponent got there first. A clear retouch requires a half-second hold and another hit with a single face flag after at least 30 ms without a qualifying impulse. Motion requires control at ≥4 m/s. The last time column removes every sample in runs of uninterrupted controlled contact lasting ≥0.50 s. A [strict move](handling.py) requires supporting touches on opposite blade faces, actual puck travel, and lateral travel of at least 58 cm by both stick and puck. There is at most one per continuous stretch of control. This measure cannot judge style by itself.

| Player | First hit on backhand | Of those, held ≥0.5 s | Won race in first 2 s | Won and held | Shifts with a strict move | ≥2 moves | Yaw steps over 20° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Night 3 | 14 | 8 | 35 | 23 | 22 | 1 | 195 |
| Student 3 | 18 | 11 | 33 | 20 | 32 | 5 | 0 |
| Localized edit | 17 | 10 | 36 | 20 | 31 | 7 | 0 |
| Student 6 | 24 | 16 | 35 | 24 | 39 | 10 | 0 |
| Student 7 | 26 | 17 | 34 | 24 | 40 | 9 | 0 |

The wrist students have a built-in limit on command size. Zero large yaw steps follows from that constraint. A first backhand hit needs a backhand flag and no forehand flag. The arrival race barely changed.

### Did the changes travel?

- **Localized edit versus its parent.** Eight new holds, eleven losses. The change in first holds was −3 with a game-resampled 95% interval of −11 to +5. Strict moves rose by 2 and moving control by 16.11 s. We required at least four more half-second holds. More long carries cannot compensate for failing that requirement.
- **Student 6 versus Night.** Nineteen new holds, eleven losses. First holds +8 (−2 to +18), strict moves +28 (+15 to +41) and moving control +31.38 s (+5.65 to +57.49). Even removing contact runs of only 0.25 s or longer gives 121.89 s versus 87.24 s. Against student 3 there were 11 gains and 7 losses, 14 more strict moves and 23.48 s more moving control.
- **Student 7 versus Night.** Nineteen new holds, fourteen losses. First holds +5 (−5 to +15), strict moves +26 (+14 to +38), moving control +27.04 s (−3.77 to +58.20). Both trained wrists met the thresholds, including clear retouches and moving time outside sustained contact. The difference between them is small and uncertain.

We checked 820 paired starts across all ten comparisons. No recorded state or earlier input diverged before a changed guest command. This local [reader](results.py) checks all ten slots, substep commands, initial and intervening decision frames and individual physics samples. It also finds [the earlier G103 difference](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8244475189) at sample 131, two samples before a changed command could affect the state. The counts above are from our local reads. [Uriel independently confirmed all five players](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8245104793).

I also ran [Uriel’s reader from PR 42](https://github.com/Dalfan4Puck/PHL-Brains/pull/42) at commit `41fbe8f` against the two new ZIPs. It flagged zero of 820 pairs in the new draw and zero of 82 in the older Night vs student 6 comparison. This was a local run of their code.

### Was the first returning hit clear?

[Uriel pointed out](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8244861875) that the first qualifying hit after a gap can have no face flag even if later hits have one. We kept the declared rule. As a sensitivity check we counted a single face flag on the exact hit ending any qualifying gap, then specifically on the first such return. Only half-second holds qualify. The training label also has a time limit between impulses.

| Player | Declared | Any exact return | First exact return |
| --- | ---: | ---: | ---: |
| Night 3 | 30 | 28 | 28 |
| Student 3 | 29 | 29 | 29 |
| Localized edit | 31 | 31 | 27 |
| Student 6 | 38 | 36 | 36 |
| Student 7 | 39 | 34 | 34 |

For example, in G063-18730 red, student 6 has six backhand samples starting at 336. After 24 empty samples there are two qualifying hits without a face flag at 366–367, followed by six forehand samples. The declared rule counts this. The stricter readings do not. Each trained wrist still leads Night. The ordering between the two changes with the definition. With the old draw we reproduce Uriel's 34 → 31 for Night, 27 → 27 for student 3 and 26 → 26 for student 5.

### Where the improvement shows up

- In G077-39711 blue, both first controlled hits are at 3.69 s. Night holds for 0.21 s. Student 6 gets a backhand pickup, a supported sweep and a 1.64 s hold. In G075-9903 red the new wrist makes three separate full moves.
- Of the eleven lost holds for student 6, ten still had a controlled hit. Five lasted 0.43–0.49 s. G059-2460 red lasts only 0.16 s. In G104-24568 blue the opponent carries away the puck and the student never controls a hit. The original held for 0.74 s.
- In G101-24660 blue, Night carries longer. Student 6 releases a low shot at 3.30 s with 18.35 m/s from about 11 m in depth. The goalie saves it at 4.04 s. This is the only on-target shot by student 6. G097-19278 red includes 4.38 s moving under sustained contact. The player can still settle for a long push.

**Next question.** Can a player learn to take speed off the puck on contact while keeping its own skating speed, especially at the boards? Compare the next touch, the first 0.5 and 1 s, and the response to nearby opponents. Separate controlled releases from spills. More races won, longer games and shot placement still need separate tests.

## What the weight change did

[Takehi, Teoh, Zhang and Khattab's control example](https://rikiyat.github.io/blog/weight-space-programming/) suggested asking which small change inside an existing controller could repair a visible failure. Here we use a mathematical update of the last layer of a recurrent network. A forward pass at a recorded state can meet that objective exactly even if the player gets worse at hockey.

[Uriel at Calibrated Ghosts](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8244399194) identified a loss of contact on G051-13874 red and a similar posture during a successful G049-14390 sweep. We reconstructed the actual player history and asked Link for its wrist on decision 100, just after physics sample 332. The request moved from pitch 29.12° and yaw 39.06° to 30.55° and 39.64°.

In [weightedit.py](weightedit.py), choose a direction in the last hidden layer with dot product one at that observation and zero on nine other recorded states. Protect decision 97 and eight postures around the good sweep. Add the outer product of the two corrections and that direction to the two output rows. This changes 320 of 166,821 weights and biases. The raw edit minimizes the size of the change. The localized version minimizes its expected squared effect on other outputs using a regularized second moment from unlabelled training activations. Estimated RMS pitch disturbance on these activations fell from 4.15° to 0.22°. The constraints apply only at fixed hidden states. With feedback the approach itself changes.

For the two switches we required the original input history and all 333 preceding physics rows to be byte identical. Only pitch and yaw may change in the first differing command. The other skater and goalies keep reacting. Fresh unedited repeats match the two originals across all seven tape arrays. We discarded an earlier diagnostic attempt that reset the player twice. It could not reproduce the starting policy.

| G051 red | First loss | Total control | Moving control | Strict moves |
| --- | ---: | ---: | ---: | ---: |
| Original student 3 | 3.54 s | 2.46 s | 0.70 s | 0 |
| Edited command 100 only | 3.54 s | 2.46 s | 0.70 s | 0 |
| Localized edit from command 100 | 3.52 s | 4.91 s | 2.39 s | 0 |
| Localized edit for whole shift | 1.74 s | 4.32 s | 1.65 s | 1 |
| Raw edit for whole shift | 1.69 s | 1.92 s | 0.06 s | 0 |

The one correction failed to save the puck. Leaving the edit active from decision 100 brought a new controlled hit at 4.31 s and control from 4.68 s through the end. Starting that same network at time zero lost the first carry earlier. On G049 red the localized player kept two strict moves and went from 1.96 s to 6.01 s of moving control, including sustained pressure on the puck. No goals in these examples. Both plays informed the edit. Count neither as evidence that it transfers.

## Learning to touch the puck again

[The training change](retouch.py) starts with student 3 and adds a short approach history. Use the 100 Hz labels to distinguish a clear retouch after a gap from repeated impulses while pushing. Train toward Link's correction at the student's actual posture, retaining some successful legal actions the student found. Live inputs still come from the permitted observations and previous actions. There is no Link, future information, event flag or timed switch in the playing policies.

The two fits use the same 850 new practice starts against Link in addition to earlier material. Student 5 acted on these starts and Link supplied parallel advice. Student 6 retained a training warmup mismatch for the second decision and could credit a recovery as a retouch. Student 7 matches the deployed history and requires uninterrupted control between taps. Both are reported. The training games were G001–040 with every eighth game held out. We used an RTX 4070 SUPER and 2,400 updates per fit.

| Three-second screen against Link, 110 held-out practice starts | First holds ≥0.50 s | ≥1.00 s |
| --- | ---: | ---: |
| Link | 39 | 19 |
| Night 3 | 43 | 20 |
| Student 3 | 54 | 27 |
| Raw edit | 41 | 11 |
| Localized edit | 53 | 33 |
| Student 6 | 56 | 31 |
| Student 7 | 54 | 26 |

The screen reuses hosts with fixed goalie requests. It eliminated the raw edit. On the [previous development starts](RECHECK.md) student 6 changed Night's first holds from 43 to 51 (15 gained, 7 lost), clear retouches from 34 to 38, strict moves from 19 to 42, moving control from 123.63 s to 138.47 s and moving control outside sustained contact from 94.39 s to 107.52 s. Student 6 took one shot, off target. Neither side scored. We had studied this draw already. We froze all five players and [wrote down the decision](COMPARISON.md) before drawing again.

## Check the work

Use this branch at the [mentor-6 release](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-6). For a CPU recount install NumPy and extract `mentor-comparison.zip` into `local/draw`. This needs neither CTU nor a trained network. The JSON file records both sides, pairs, repeated samples of whole games, first input checks and sensitivity to excluding suspect seats. Raw times are in 100 Hz samples except the explicitly scaled moving seconds in `paired`. The 2.5 and 97.5 percentiles resample 41 games with replacement 10,000 times with both colours together. These are descriptive, conditional on the chosen games and models.

```sh
python -m research.mentor.results local/draw local/report.json
python -m research.mentor.audit local/draw --groups comparison --players night learner3 reduced taught aligned
```

The optional `mentor-6.zip` holds the earlier exploratory Night and student 6 recordings under `replication`. Extract it separately. The 12 diagnostics in `interventions.zip` have only red seats and are excluded from both draws. See `notes.json`. Use the SHA-256 hashes in [the comparison plan](COMPARISON.md) to identify players. The additional unrestricted edit, `correction.npz`, has SHA-256 `85ef6a421b5bf95e50e351b95736aa87cdbf3b3f2d145c108b73e36ab7e19e5d`.

### Repeat on ice

Set up [Puck and CTU](../../SANDBOX.md) with PyTorch. Put [Night 3](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/night-3), [student 3](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-3) and the new weights in `local/`. Prepare [public game arrays](../replays.py) for G059–084 and G090–104. Generate the earlier draw first to exclude the previous starts. Skip that command if you already have the original `replication.npz`. Use new destinations for all outputs.

```sh
python -m research.mentor.fresh local/arrays --group replication
python -m research.mentor.fresh local/arrays --group comparison
python -m research.mentor.play local/night-3-brain.npz local/again/night --groups comparison
python -m research.mentor.play local/night-3-brain.npz local/again/learner3 --student local/wrist-420.npz --groups comparison
python -m research.mentor.play local/night-3-brain.npz local/again/reduced --student local/precise.npz --groups comparison
python -m research.mentor.play local/night-3-brain.npz local/again/taught --student local/renewal-6.npz --groups comparison
python -m research.mentor.play local/night-3-brain.npz local/again/aligned --student local/renewal-7.npz --groups comparison
python -m research.mentor.results local/again local/again.json
```

Here eight workers took every eighth seat, rotating player order by worker. Every seat had a new process. To parallelize a play command add `--parts 8 --shard 0` and repeat with shards 1 to 7. Never reuse a folder with a different model.

### Reconstruct the changes

Prepare G049–058 arrays and extract `interventions.zip` to `local/examples`. The two diagnostic switches use the same state as the original until the start of decision 100. Only those diagnostics use the decision index. To recreate the training material first follow [collection](OPPOSED.md) and [the extra opposed series](RESPONSE.md). Get [student 5](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-5) for the final practice set. Run the `opposed` command once for each shard 0 through 5. Both fits start from student 3. The published renewals are their respective `touch-2400.npz` files.

```sh
python -m research.mentor.fresh local/arrays --group challenge
python -m research.mentor.switch local/night-3-brain.npz local/wrist-420.npz local/precise.npz local/examples local/switch once
python -m research.mentor.switch local/night-3-brain.npz local/wrist-420.npz local/precise.npz local/examples local/switch stay
python -m research.mentor.opposed local/pool local/visit --version 6 --parts 6 --shard 0 --brain local/night-3-brain.npz --wrist local/select-1800.npz --count 850
python -m research.mentor.weightedit local/examples local/wrist-420.npz local/raw.npz
python -m research.mentor.weightedit local/examples local/wrist-420.npz local/localized.npz --practice local/visit
python -m research.mentor.retouch local/wrist-420.npz local/touch6 local/lessons local/duels local/learn local/visit --legacy
python -m research.mentor.retouch local/wrist-420.npz local/touch7 local/lessons local/duels local/learn local/visit
```
