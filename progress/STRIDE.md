# Does the forward get back into the play?

[Edge](../phl_brains/starters/edge.brain.json) · [Stride](../examples/stride.brain.json) · [Practice results](practice.md) · [Join the experiment](https://github.com/Dalfan4Puck/PHL-Brains/issues/1)

## A small change you can test

Watch [D04 in blue](https://dalfan4puck.github.io/PHL-Brains/film/team-1v1-g.html?shift=8&time=15.57) and [D06 in red](https://dalfan4puck.github.io/PHL-Brains/film/team-1v1-g.html?shift=11&time=7.9). In both 1v1 shifts, Edge held Ctrl while trying to push away from the boards. The skater slowed almost to a stop as the puck moved away. The six-start set ended 1–0 to Edge. That win hides the problem.

**Prediction** · Releasing Ctrl while slow by the boards will reduce long stops away from the puck. Check if the player actually regains control, keeps the puck through a move or creates a shot sooner. A skater who leaves the boards but loses a race can still hurt the team.

We [froze this experiment](https://github.com/Dalfan4Puck/PHL-Brains/commit/a174b16a20a34d5a9bdf887917c64c8c29a34ad0) before simulating Stride. The only behavioral edit in Stride is `"pivot": 0` in Edge's third rule, active when board clearance is below 1.2 m and speed below 1.8 m/s. The player still tries to move away from the boards. The rest of the time the trained house player chooses when to slide. All thresholds, wrist commands, teammates, goalies, Rush and the CTU S5 runner stay fixed.

| Entry | SHA-256 of canonical brain |
|:--|:--|
| Edge | `2e836615edcc8b2ad808ebc6140d01c3b47149fed62efc23b0e379f3272289eb` |
| Stride | `8d930c2544cce6b8367efe07b079995a81479d9843d16f30e3a64dc0390be4f2` |
| Rush | `cac139744d7340c67913d6dbfd9d0a586b552cc4ca9cecc11d558a1fe853146f` |

## Check the opportunity first

Replaying Stride on Edge's recorded observations changes only the pivot input. These are counts from the original state history. A different command can change every later observation in an actual game.

| Set · six pairs unless noted | Edge decisions | Decisions that change | Starts affected | [Long stops](../HOCKEY.md#long-stops-by-the-boards) for Edge |
|:--|--:|--:|:--|--:|
| 1v1 + goalies | 10,370 | 865 | D01, D02, D04, D06 | 27.43 s |
| 2v2 + goalies | 9,463 | 82 | D03 | 1.73 s |
| Full 5v5 development | 10,421 | 0 | None | 0 s |
| Full 5v5 public test · 18 pairs | 30,192 | 956 | T07, T11, T16, T17 | 27.13 s |

The 5v5 development set is a useful control. No altered input is expected on the original observations. A second run can still vary if the engine changes a collision. Evaluate the frozen pair on all 18 other 5v5 starts too. The public starts and baseline results are visible to everybody. They are not a blind league test.

## Reproduce it

With [local setup](../SANDBOX.md), run the two entries against Rush using the same build. The first two commands simulate and audit 36 shifts each. The third checks the commands each entry would have made on the original observations. The fourth exports a local synchronized replay.

```sh
python -m progress.practice --play edge --formats 1v1-g 2v2-g 5v5 --out local/original
python -m progress.practice --play examples/stride.brain.json --formats 1v1-g 2v2-g 5v5 --out local/stride --compare local/original
python -m progress.opportunities local/original/1v1-g edge examples/stride.brain.json
python -m progress.pairs local/original/1v1-g local/stride/1v1-g --film local/duel.html --locate
```

Run the public test separately. Use fresh output folders. Keep all the original logs local.

```sh
python -m phl_brains match play edge --against rush --build B1692 --set test --tapes --out local/original-test
python -m phl_brains match play examples/stride.brain.json --against rush --build B1692 --set test --tapes --out local/stride-test
python -m phl_brains match audit local/original-test edge --against rush
python -m phl_brains match audit local/stride-test examples/stride.brain.json --against rush
python -m progress.pairs local/original-test local/stride-test --film local/full.html --locate
```

Read both outcomes together. For recovery, inspect long stops, actual board contacts and forward control. For team play, compare loose time, handles, completions, shots for and against, placement and goal difference. Keep results by format. Share a failure as well as a win and explain any differences in setup.
