# Can the pursuer get behind the net?

**[Watch the same opening before and after](https://dalfan4puck.github.io/PHL-Brains/compare/route-gather.html?start=D06&side=1&jump=1)** · [Both skaters taking the new route](https://dalfan4puck.github.io/PHL-Brains/film/route-duel.html?shift=11&time=3) · [All six starts](../progress/compare/route-gather.md) · [Train Gather](retrieval/README.md)

On D06 the puck comes to rest behind the goal. The [two Gather skaters](https://dalfan4puck.github.io/PHL-Brains/film/pickup-duel.html?shift=11&time=3) see the puck ahead and keep trying to skate straight to it. Their pickup network learned on open ice. Neither the cage nor a way around it was represented in that network's inputs.

## What changed

[Route](route.brain.json) uses Gather's exact learned weights, stick preparation and handoff. Its [input calculation](retrieval/route.py) projects the puck onto the rink's length and checks whether the goal is between player and target. When the approach is obstructed, it gives the network a temporary point outside the nearer post and then a second point past the goal. This geometry is programmed. The neural player still chooses all five skating controls. The planner has one decision of delay and does not plan around the other skater.

In [the two-Route recording](https://dalfan4puck.github.io/PHL-Brains/film/route-duel.html?shift=11&time=4), both take the same side. By 6.35 s they are behind the net. Blue gets its blade there and knocks the puck clear. At 8.30 s both follow along the boards. D06's continuous wait falls from 25.13 to 1.67 s in that example. A shorter delay alone cannot prove the skater made the right hockey play.

## Matched opponent

We changed only the first skater and held **Gather** on the other side. Both colors played D01 through D06, B1692 CTU S5 with goalies and a cap of 30 seconds per shift. Each opening counts once. The two-Gather swaps repeated the same commands. Route was developed with D06 in view. These are development results.

| Measure | Gather vs Gather | Route vs Gather |
|:--|--:|--:|
| Ice time | 348.14 s | 350.87 s |
| Shared waiting per minute | 9.04 s | 1.52 s |
| First touches / eligible approaches | 24/33 | 32/38 |
| First touch and 0.20 s control | 15/33 | 21/38 |
| Forward contact control per minute | 6.31 s | 8.30 s |
| Forward moving control per minute | 4.59 s | 5.51 s |
| Forward time touching the net per start | 8.83 s | 0.77 s |
| Time in control on replay | 15.22% | 22.07% |
| No clear control | 69.55% | 62.94% |
| Retained handles on replay | 40/61 | 59/90 |
| On target / shots | 2/7 | 1/6 |
| Goals for – against | 1–1 | 0–1 |

The cage benefit is concentrated in D06. Remove that start and its swap and there is no reduction in net contact time. D01, D03 and D05 had identical applied skating and wrist commands at 30 Hz. In D02 blue the physics already differed before the first different command. [Check repeatability](../BENCHMARK.md#repeat-the-baseline). The time-in-control change ranges from +1.43 to +8.28 percentage points after omitting any one pair. The loss of a target and a goal is a reason to keep testing the finish.

We also tried six [empty-net starts](https://dalfan4puck.github.io/PHL-Brains/?run=route-solo) and six [against a goalie](https://dalfan4puck.github.io/PHL-Brains/?run=route-keeper). Each player put one of five shots on target into the empty net and three of five on target with the keeper. Neither beat the keeper. These runs do not support a claim about winning games, playing with teammates or matching a human's hands.

## Repeat

After [local setup](../SANDBOX.md), work from the project root. The first command regenerates the JSON using only Python.

```sh
python -m examples.retrieval.route --out local/route.brain.json
python -m progress.practice --play examples/gather.brain.json --against examples/gather.brain.json --formats 1v1-g --out local/even
python -m progress.practice --play local/route.brain.json --against examples/gather.brain.json --formats 1v1-g --out local/route --compare local/even
python -m progress.retrieval local/even/1v1-g local/route/1v1-g --details
python -m progress.pairs local/even/1v1-g local/route/1v1-g --film local/net.html --locate
```

For the exhibition put the same Route JSON on both sides. For the shooting checks keep Gather as the opponent and use `--formats 1v0 1v0-g` in a fresh folder. [Inspect the wrist calibration](stick/README.md) to work on releases.
