# Studies

What we tried, what we found and how far it has been checked. Read the answers before you start, so nobody repeats a dead end. [Open questions](../CHALLENGE.md#open-questions) · [How to add one](../CONTRIBUTING.md#submit-a-study) · [Template](TEMPLATE.md)

| Study | Answer | [Checked](../CONTRIBUTING.md#what-a-result-can-claim) |
|---|---|---|
| [Does copying more human skating win more pucks?](race_line/README.md) | No. The body got closer to the human route and the blade got farther from the puck | Recomputed |
| [Does a match play out the same way twice?](one_repeat/README.md) | Nearly always. 36 of 38 repeated shifts match to the centimetre, and two split after 18 and 22 seconds | Recomputed |
| [Can we trust the pass and shot counts?](labels/README.md) | 83% of counted passes are real. More than half of all transfers are missed | Recomputed |
| [How many shifts does a claim need?](sample_size/README.md) | About 3,000 for goals, and 130 to 260 for time in control | Recomputed |
| [Can danger judge a match on fewer shifts than goals need?](danger/README.md) | Partly. 260 to 500 shifts instead of 2,600 to 3,000, but in human games a lead in danger was worth only 0.4 goals | Recomputed |
| [Does the practice skater move like the game?](practice_skater/README.md) | The feet do. The stick swings from the wrong side. Once it is fixed, five brains built for it lose to Rush | Recomputed |
| [Where will the blade be when you aim it?](stick/README.md) | Within 3 cm half the time, if you remember the last five aims. Fitted on a stick measured in the game | Recomputed |
| [What decides whether you keep a loose puck?](keeping_the_puck/README.md) | A quiet stick and staying on your skates go with it, 43% against 18% after a second. Half of all swings hit the puck away hard, so part of it is choice | Recomputed |
| [Which new starts should the match test add?](more_starts/README.md) | 120 ordinary live moments. The list is ready, and six known starts [work in the game when rebuilt the same way](more_starts/README.md#the-packs-may-be-enough). In human play the start explains only about 5% of the control gap after 30 seconds | Recomputed |
| [From how far out is it better to keep the puck than to shoot?](when_to_shoot/README.md) | From about 20 to 32 metres. A goal follows 4.3% of shots there and 7.1% of kept pucks. Half of the bots' shots come from beyond 20 metres | Recomputed |
| [Who picks up the loose pucks when our forward has teammates?](line_pickup/README.md) | In 2v2 often nobody: 3.4 of every 30 seconds, against 0.2 for people. In 5v5 only 0.5. An entry is ready and has not played | Recomputed |
| [Can a brain tell when to change its swing?](shot_choice/README.md) | A little, if it simulates the swing first: 160 of 327 check shots on target instead of 141. The simulation is too big for a brain | Recomputed |

A "no" is as welcome as a "yes". Newest rows go at the bottom.

## Rerun one

Each folder has a short page, the script and its results.

```sh
python -m research.one_repeat.run
python -m tools.check_research
```

The first line repeats one study. The second recomputes every drill score that comes with a brain. Some scripts need NumPy or the [replay packs](../phl_brains/ice/README.md), and their page says so. [replays.py](replays.py) loads a full game into NumPy arrays.
