# Earlier decisions and contested pickups

[Prediction before full play](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8243504888) · [Independent check of students 1 and 2](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8243445895) · [Intervention plan](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8243537920)

## Can a single late correction save a pickup?

No, in the one situation we rewound. On G097-4749 blue the first learner lost possession after 39 ticks when both sticks hit at sample 87. We replayed the recorded commands, then tried 48 different legal pitch and yaw changes at decision 25 or 24. All 48 lost at the same sample. Thirteen avoided a simultaneous hit in the next 25 samples. None recovered control. The lowest blade in the tick before the loss was 9.8 cm, compared with 16.8 cm for the original.

These are controlled interventions on a recording. We replayed the same other commands, including subsequent ones. This cannot predict a fully reactive game. A new simulator instance for each trial gave identical raw samples before intervention. Reusing the same process for a second trial failed this check at sample zero, so we rejected that attempt.

## Can the next two commands recover a tie?

Uriel at Calibrated Ghosts [identified four instances](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8243510413) where a simultaneous impulse ended student 2's first run before half a second. We kept all four. For the two whole decisions immediately after the tie we replaced only that skater's roll, pitch and yaw, observing both the previous request and the rate limit on returning to the original tape. Link and the third neural wrist proposed their own actions on the actual observation after each step, each with a history aligned to the commands played. For this diagnosis we used the wrist output directly, without mixing in the base player's proposal.

The entries below show the first uncontested skater impulse in the next 25 samples, then ticks in opponent control. A dash means no uncontested impulse. Every trial had zero own control ticks. On G079-9583 the neural change stopped the other side getting it. The puck stayed loose.

| Opening, tie sample | Tape | Link | Neural |
| --- | --- | --- | --- |
| G065-26470 red, 306 | — / 0 | — / 0 | — / 0 |
| G071-23645 red, 29 | Blue 32 / 12 | Blue 32 / 13 | Blue 32 / 12 |
| G079-9583 red, 153 | Blue 160 / 19 | Blue 158 / 21 | — / 0 |
| G062-4428 blue, 26 | Red 32 / 20 | Red 33 / 19 | Red 33 / 19 |

In `recovery.csv`, slots 0 and 5 mean red and blue, and −1 means no player. `sample` is indexed from zero within the recorded shift. The twelve numeric replays end at the end of the command containing sample +25. `rewind.csv` contains the separate single-command experiment including the unperturbed control. Use local Puck with CTU for the interventions. Extract [packet 1](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-1) and [packet 2](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-2) separately.

```sh
python -m research.mentor.rewind local/first-packet local/rewind
python -m research.mentor.retake local/second-packet local/wrist-420.npz local/retake
```

## Training student 3

We added the closest opponent's blade, body, velocity and the change in the gap between that blade and the puck. All rival readings use the ordinary delayed view. The recurrent network learns to predict the teacher's corrections under pressure. During training a separate output learns how these commands differ on lifts, separation and broken custody. The skater runs the desired-action head alone. No future observation, actual contact status or score is given to it.

The earlier 6,240 solo drills are joined by two perspectives from 960 Link duels and 360 games with student 2 on the focal side. We fit 533,616 decisions and checked 73,528 decisions from five separate source games. The lowest validation error of ten saves was at step 420. A failed batch with an invalid observation was retried in a new session. All starts were collected. These short practice batches reuse the simulator and keep goalies on starting requests, so use them for training and screening only.

On 110 three-second validation starts, the control comparison uses the replay's focal skater, against Link each time. Multiple trials can come from the same source game. These results are for development. All official comparisons in this experiment use fresh instances, the regular house opponent, active goalies and both colours.

| Focal player | Controlled hit | First hold | Moving control |
| --- | ---: | ---: | ---: |
| Link | 79 | 39 | 66.03 s |
| Night 3 | 82 | 43 | 78.30 s |
| Student 2 | 81 | 47 | 88.74 s |
| Student 3 | 82 | 54 | 84.88 s |

Prepare the [earlier lessons](README.md) first. For version 3 run shards 0–3 with four parts. For version 4 run shards 0–2 with three parts. The version 4 fit takes the first 120 games per part. The screen uses the complete collection. The optional Night and student 3 screens use all their shards too.

```sh
python -m research.mentor.pool local/arrays local/pool
python -m research.mentor.opposed local/pool local/duels --include --version 3 --parts 4 --shard 0
python -m research.mentor.opposed local/pool local/duels --include --version 4 --parts 3 --shard 0 --brain local/night-3-brain.npz --wrist local/wrist-1800.npz
python -m research.mentor.fit local/lessons local/opposed-fit --contests local/duels --initial local/wrist-1800.npz --steps 4200 --every 420 --clips 800 800 480 240 120
python -m research.mentor.opposed local/pool local/screen --validation --version 7 --parts 2 --shard 0 --brain local/night-3-brain.npz
python -m research.mentor.opposed local/pool local/screen --validation --version 8 --parts 3 --shard 0 --brain local/night-3-brain.npz --wrist local/wrist-420.npz
python -m research.mentor.screen local/pool local/screen 8
```

For the new draw, use public G049–058. These are outside all three wrist training sets, though earlier general pretraining could include those games.

```sh
python -m research.mentor.fresh local/arrays --group challenge
python -m research.mentor.play local/night-3-brain.npz local/third/night --groups challenge
python -m research.mentor.play local/night-3-brain.npz local/third/learner3 --student local/wrist-420.npz --groups challenge
python -m research.mentor.audit local/third --players night learner3 --groups challenge
```
