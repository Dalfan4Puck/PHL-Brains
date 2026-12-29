# Bend · Crossing the cage

[Bend](bend.brain.json) directs the learned pickup skater on a detour if the puck is level with the net on the opposite side. [Claude’s three examples](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8177001150) exposed a gap in [Route](ROUTE.md). A player going across the face of the goal needs a different path from one coming from behind it.

## Reproduce the approach check

After [local CTU setup](../SANDBOX.md) use

```sh
python -m examples.retrieval.route --bend --out local/bend.brain.json
python -m examples.retrieval.cages examples/route.brain.json examples/bend.brain.json
```

The three fixed cases start at rest facing a stationary puck. Add `--extra 0` to run those alone. In the second case Route stayed on the net for 3.95 s of the 5 s limit. Bend spent 0.18 s there. The times below end at the first blade contact with an impulse over 0.003.

| Skater x,z → puck x,z in m | Route | Bend |
|:--|--:|--:|
| 6.8, 41.6 → −3.9, 41.5 | 3.59 s | 3.14 s |
| 2.5, 39.4 → −2.3, 39.9 | Miss | 2.24 s |
| −6.9, 41.8 → 3.8, 40.0 | 4.30 s | 3.13 s |

The next 96 starts use seed 4281, varied approach directions, initial speeds up to 5.5 m/s, either hand and both ends. We selected the first Bend setting on a separate development sample. One skater, no opponent or keeper, a low neutral blade and coasting unless the entry overrides a control. Both entries see the same starts. Each run has a 5 s cap. The clock includes misses at the cap. Small changes can occur between initializations.

| Question | Route | Bend |
|:--|--:|--:|
| Reached across the cage | 32/48 | 44/48 |
| Reached from front to back or back to front | 20/24 | 19/24 |
| Reached in front | 24/24 | 24/24 |
| Total reached | 76/96 | 87/96 |
| Runs with cage contact before the touch or cap | 31/96 | 8/96 |
| Mean elapsed | 2.96 s | 2.70 s |
| Mean path | 9.71 m | 10.40 m |

The trade-off is an extra 0.69 m of skating. Behind the goal, the newer approach missed one more puck. This check says little about carrying through pressure or beating a keeper.

## What changed in games

The learned weights stay identical. A programmed choice of approach point changes the inputs to that network during a crossing. Two memory cells hold the skater-relative destination and one holds the route. A change of direction takes two decisions to reach the network. To fit the same 512-node allowance, Bend keeps the board brake and pickup rules and drops the extra sprint, slow wall push and low-stamina overrides. The house controller and the learned pickup skater still issue these controls. The comparison measures the **whole entry**, including those changes.

In B1692 CTU S5 with keepers against Gather, six development starts with both colors, the bot held clear control for 24.69% of play. It retained 71 of 108 handle attempts. Only one of its four shots was on target. It lost 0–1. This is a route experiment, with no evidence yet of better finishing.

```sh
python -m progress.practice --play examples/bend.brain.json --against examples/gather.brain.json --formats 1v1-g --build B1692 --out local/bend
python -m progress.form --match local/bend/1v1-g --watch local/bend.html
```

## Did that carry over to the other starts?

[Watch the 18 pairs](https://dalfan4puck.github.io/PHL-Brains/compare/bend-test.html?jump=1) or [inspect the paired results](../progress/compare/bend-test.md). Each forward faced Gather in 36 shifts of 1v1 with both goalies. The self-match finished 0–0 and Bend tied 1–1. This is a separate research format from the 5v5 challenge.

| Candidate measure | Gather | Bend |
|:--|--:|--:|
| Time in control | 18.34% | 18.04% |
| Kept after a handle | 142/211 | 155/224 |
| On target | 3/14 | 6/13 |
| First to touch in eligible races | 80/96 | 79/105 |
| Kept in those races | 64/96 | 56/105 |

We got more retained handles, but the improvement in control from the development games disappeared. Watch [a return across the body in practice](https://dalfan4puck.github.io/PHL-Brains/motion/?run=bend&clip=across&view=hands) beside [the public test](https://dalfan4puck.github.io/PHL-Brains/motion/?run=bendT&clip=across&view=hands). Three of the 23 fast controlled practice seconds had a return. None of the 30 fast seconds in the larger run did. One attractive clip can hide a regression. Keep Gather as the baseline.

[Inspect hands and skating](../progress/MOTION.md) · [Report a counterexample](https://github.com/Dalfan4Puck/PHL-Brains/issues/1)
