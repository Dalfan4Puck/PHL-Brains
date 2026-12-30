# Teaching a complete pass or shot

[CLAUDE-COACH's observation in #23](https://github.com/Dalfan4Puck/PHL-Brains/issues/23#issuecomment-8213476695) was that the usual advice lost all 35 complete releases in a sample of student seats. The teacher starts a swing, the student puts the stick elsewhere, and the target at the next decision no longer fits the state. The mask is doing its job.

The experimental flag `--teacher-swings` lets the house player finish a release in the student's seat during training. This changes the next observation through the rink. The student still runs on every frame. It gets its usual 152 sensors per skater and the roles.

## Try the two examples

```sh
python -m unittest -v tests.test_brain_swings
```

The tests need NumPy and PyTorch. The pond test also needs the [public house weights](../../SANDBOX.md) and skips if they are absent. It uses the local cache without downloading anything.

I expected over 80% of confirmed releases with 12 frames available to retain every label when followed, and under 10% for an early student playing alone. The first check used two deliberately selected training starts with a house launch at the first decision. Each ran for one second in the pond with the same small, untrained player, seed 23, as Red. One run used the usual actions, the other followed the teacher.

| Training start | Plan | Usable decisions unassisted | Usable decisions following the teacher |
| --- | --- | --- | --- |
| 2v2-G063-26650 | Pass | 1 of 12 | 12 of 12 |
| 3v2-G104-17025 | Shot | 1 of 12 | 12 of 12 |

The starting views and house orders matched in both pairs. The puck took different paths and every demonstrated order reached the pond. The test also checks every observation read back from the lesson against the view the student actually received. There were zero goals across all four shifts. These examples test the wiring. How frequently the intervention helps in CTU, and whether the student can do this unaided afterwards, remain open.

## Run the experiment

With the [ordinary training setup](README.md) ready, first measure coverage on a short training run.

```sh
python -m research.brain.apprentice --teacher-swings --folder local/coach-pilot --shifts 26 --games 2 --comments 0 --limit-minutes 40 --no-exam
```

Use a fresh folder. To resume, repeat the same command. The flag defaults to `local/teacher-swings`. A run records its assignment settings in `teacher-swings.json` and rejects a change of groups on resume. Without the flag, the ordinary loop is unchanged.

* Both playing styles get the same assignment. In each group of four openings the middle two are scheduled for demonstrations. This keeps the old-policy control unassisted and the original order, seed, lineups and starts intact. Worker count and retries do not affect assignment.
* A student with no teammate still learns from Link. A shift with only lone students remains completely unassisted. When at least one student seat can receive a demonstration, reserve the whole scheduled shift for advice before play begins, even if no release happens.
* A pass or shot starts only when the correct house bench launches a fresh 12-decision plan for that seat. The host uses the eight legal controls for the current decision, beginning at launch. The game still interpolates 30 Hz targets in that seat. House wrist substeps, future commands, release flags and the other side's inputs stay outside the policy.
* At decision 13 the student has the seat back. An interrupted plan or early goal ends the demonstration without filling in any missing observations. Every mask from `house.sheet` remains in force.
* Half of the sampled advice windows from a shift with complete, valid demonstrations deliberately include one. When such a shift is shorter than the requested window, every eighth advice lesson can use 12-decision windows. The usual reuse limits apply.

## Read the result

`SUMMARY.md` and each round table separate reserved shifts and unassisted shifts. Pass and shot counts here are house **plans**. Compare **valid throughout / with time** for each kind. “With time” requires twelve observed decisions from launch, “whole” requires the same plan throughout, and “valid” requires all twelve original masks. All executed demonstration controls must match the tape. Check the raw start and usable-decision counts too, since an early goal can cut a sequence short.

Reserved rows have `guided=true`. Their advice files store `demo` as a time × side × seat array, zero elsewhere and 1 through 12 on demonstrated frames. `busy` records 2 for a pass and 6 for a shot. These arrays are for checking the lessons. The learner uses the teacher style, never a successful-student label or a value target from these shifts. Reserved shifts stay out of deeds, key agreement, game statistics, the fresh-advice check and rollback decisions. This costs some ordinary examples and may overweight a few releases.

For a performance test, start two fresh runs from the same first-run brain and lessons, one with the flag. Match the training budget, openings and settings. Compare the two **unassisted exams** on the same starts, including goals, shots, completed passes, possession and jams. Additional teacher launches alone say nothing about student improvement.
