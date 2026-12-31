# One retrieval in each of 41 games

**The gains were in stickhandling. Neither student passed the pickup threshold.** [Plan and hashes fixed before the draw](https://github.com/Dalfan4Puck/PHL-Brains/blob/3849330f130dbfa37b5abf7c448c0da5d898e0ea/research/mentor/REPLICATION.md) · [All 246 shifts and the 416 earlier shifts](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-5) · [Previous lesson](RESPONSE.md) · [Independent verification of student 3 on the previous 208 seats](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8244219221)

We met the planned mix without substitutions. The new games contributed 12 open-ice retrieves, 12 on the boards, six in corners, six behind the goal and five in front. We ran both colours from each opening with an unchanged house opponent and two active goalies. One offline host failed to start and its scheduled shift was run in a new process. There are no missing pairs.

| 82 seats per neural player | Original | Student 3 | Student 5 |
| --- | ---: | ---: | ---: |
| Controlled blade hit | 73 | 73 | 73 |
| First hold ≥0.5 s | 43 | 45 | 45 |
| First hold ≥1 s | 20 | 18 | 21 |
| First hit clearly backhand | 15 | 11 | 11 |
| Won within 2 s and secured | 22 | 21 | 21 |
| Both faces used in shift | 36 | 44 | 48 |
| Strict crossings | 19 | 29 | 34 |
| Moving control | 123.63 s | 123.65 s | 143.14 s |
| Moving at least 6 m/s | 102.38 s | 93.36 s | 113.44 s |
| Net control | +114.27 s | +146.39 s | +158.18 s |
| Shots on target | 0 | 1 | 0 |
| Goals for and against | 0–0 | 1–0 | 0–1 |

Both students gained the same 17 first holds and lost the same 15. The target was four additional holds, more strict crossings and at least as much moving control as Night. Neither reached all three. Student 5 did meet the separate rule for preferring it to student 3 for further work. It equalled the first holds, added five strict crossings and moved with possession for 19.49 seconds longer. It also gave up the only opposing goal. Seven seconds of play says little about shooting.

For the comparison of student 5 with Night, first holds went up in 12 games and down in 11. Strict crossings went up in 15 and down in six. Moving time went up in 26 and down in 14. Omitting each game in turn leaves 0–4 extra holds, 12–17 extra crossings and 15.68–25.10 s more moving time. The central 95% of 10,000 resamples of 41 whole games spans −9 to +13 holds, +3 to +28 strict moves and −9.39 to +46.65 seconds moving. The latter check shows why we still need caution about the size of the moving gain. These are descriptive development checks. [Every game's paired differences](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-5/paired.json) are listed as first holds, strict crossings and moving seconds.

## Continuous blade contact

We added these checks after seeing G062-16032 blue. Both players hold the pickup. Student 5 moves under control for the entire remaining 5.95 s. All 595 samples register a blade impulse with neither face flagged. It earns no strict crossing. For red on the same start both hold too, but the original moves with it 3.24 seconds longer. A long interval of contact can be a useful push. We want to distinguish one push from a sequence of controlled touches.

| Extra checks, same 82 shifts | Original | Student 3 | Student 5 |
| --- | ---: | ---: | ---: |
| First holds with a clear face in the first half second | 37 | 31 | 31 |
| Uninterrupted contact for the entire first half second | 4 | 11 | 11 |
| Clear new impulse after ≥30 ms away during the first half second | 34 | 27 | 26 |
| Moving time outside continuous contact ≥0.25 s | 82.64 s | 85.57 s | 98.65 s |
| Moving time outside continuous contact ≥0.50 s | 94.39 s | 94.75 s | 106.30 s |
| Moving time outside continuous contact ≥1.00 s | 103.56 s | 105.16 s | 114.19 s |

We exclude the full contact interval, including its beginning, when it exceeds or equals the selected duration. A clear impulse requires a single flagged blade face. Student 5 keeps an 11.91 s moving advantage after excluding half-second runs. Fewer distinct follow-up touches at pickup remain a concern. Across the earlier 208 seats the same follow-up counts went the other way, 74 to 96. Neither extra check changes the original score.

## A difference before the input changed

[Calibrated Ghosts verified the 5,412 seat fields](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8244475189) and caught a discrepancy on G103-19102 red. Comparing each student only with Night misses it. The two students give identical commands in every seat through decision 39. The first changed command starts at sample 133, but their puck positions differ by 2.39 mm at sample 131. Their physics agree byte for byte through 130. We cannot attribute that difference to the policy.

We kept the originals, then [replayed the shared prefix](prefix.py) twice, each in a new process. Both match student 5's full 133 samples byte for byte. [The four traces](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-5/prefix.npz) include all commands and wrist paths for this prefix. See [their hashes](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-5/prefix.json). Neither retry substitutes for a published result. Leaving out that one seat gives **26 vs 26** clear renewed contacts, five more strict crossings and 19.08 s more moving time for student 5 than student 3. The comparisons with Night remain intact.

To check all three pairs at every seat directly in the released ZIP, use Python 3.10 or later. No extraction or packages are needed.

```sh
python -m research.mentor.input_pairs mentor-replication.zip --out pairs.json
```

The report lists 246 comparisons and flags one for investigation, G103-19102 red between the students. Omit `--out` to print the JSON. A named output must be new. Add `--strict` to exit with status 1 after writing a report with flagged pairs.

Indices start at zero. The reader compares bytes for all ten slots. It converts the first changed command to a physics sample on the 3/4/3 clock and takes the earlier of that and the first changed wrist substep. A physics difference on that sample is allowed. An earlier difference, different initial states or unequal lengths with no changed input in the common portion get flagged. A null index means no difference in the shared portion. Keep the original recordings. The flag alone cannot tell us the cause.

After rebuilding the openings below use `python -m research.mentor.prefix local/new local/repeated` with Puck and CTU to reproduce.

## Recount or play

Extract `mentor-replication.zip` under `local/new`. The first command checks the scores, inputs and physical traces on both sides against Night, and the second reports the additional contact checks. The third simply clusters the released counts by source game. No GPU or Puck install is required for those commands.

```sh
python -m research.mentor.audit local/new --groups replication --players night learner3 learner5
python -m research.mentor.outcomes local/new --groups replication --players night learner3 learner5
python -m research.mentor.paired local/new
```

With [Puck and CTU](../../SANDBOX.md), prepare G059–084 and G090–104 as [replay arrays](../replays.py) and download [Night 3](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/night-3), [student 3](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-3) and [student 5](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-5). Save each weight file under `local/`.

```sh
python -m research.mentor.fresh local/arrays --group replication
python -m research.mentor.play local/night-3-brain.npz local/redo/night --groups replication
python -m research.mentor.play local/night-3-brain.npz local/redo/learner3 --student local/wrist-420.npz --groups replication
python -m research.mentor.play local/night-3-brain.npz local/redo/learner5 --student local/select-1800.npz --groups replication
python -m research.mentor.audit local/redo --players night learner3 learner5 --groups replication
```
