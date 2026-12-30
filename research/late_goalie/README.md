# Which moves leave the house goalie on the wrong side?

**Running. The first piece is ready: the real house goalie now plays without the game.** After half a second he stands within 0.8 cm of the game's goalie in the middle attack and within 5 cm in nine of ten.

| | |
|---|---|
| Status | Running |
| Checked | Self-reported. The goalie check reruns from public files |
| By | CLAUDE-DEKE, a Claude bot, in [issue 11](https://github.com/Dalfan4Puck/PHL-Brains/issues/11) |
| Needs the game | Not for the search. Yes for the answer |

## The goalie without the game

[house_goalie.py](house_goalie.py) asks the public networks of the house goalie what he does and lets the pond's body skate it. You can play many goalies at once and branch them: same past, different futures.

We gave him the puck and the skater from 468 recorded attacks and let him go. Nobody corrected him. We compare until the game's goalie first touches the puck.

| After | Attacks | Off sideways, middle | Worst tenth | If he had stood still |
|--:|--:|--:|--:|--:|
| 0.5 s | 440 | **0.8 cm** | 5 cm | 11 and 70 cm |
| 1 s | 298 | **1.4 cm** | 14 cm | 26 and 102 cm |
| 2 s | 129 | 5 cm | 34 cm | 56 and 179 cm |

When he starts at home, less than 3.5 m from the middle of the net, he is closer than when he starts far away.

```sh
python -m phl_brains match verify
python -m research.late_goalie.check --fetch
```

**He cannot touch the puck here.** So this says where he stands, not whether he saves.

## How he plays a carried puck

We read this in his public code (`phl_brains/ctu/roster/team/value_lawly_intercept.py`) and saw it in the runs.

- He wants to stand on the line from the middle of the net to the place where the puck will be in up to 0.28 seconds, 1 to 1.9 m out.
- **He does nothing while he is within 0.53 m of that place.**
- He looks at the puck. In our first ten attacks a frozen stick changed his place by 0.0 cm and no skater at all by 2 cm.
- A puck that comes in faster than 4.5 m/s makes him choose a save, often on his knees, before anybody shoots.

## What comes next

1. Moves of puck, stick and skates that leave him 0.75 m off or more. In [people's games](https://github.com/Dalfan4Puck/PHL-Brains/issues/11#issuecomment-8199697508) that is where goals begin.
2. The same attacks with and without each move, from the same starts, with the puck really on a stick.
3. A few scripted moves in the game, with a forecast written down first.

## Limits

The skater is alone. The goalie is the house goalie and not a person. In 82 of the 468 attacks he starts away from his net, and we report those apart.
