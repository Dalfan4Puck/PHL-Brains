# Does a pass across the slot beat the goalie?

**In people's games, no more than a carry does. Against our house goalie it should, if the shot leaves at once.** People scored on 19% of their shots after a pass across and on 20% after a carry. The goalie was half a metre off his place, but the shooters missed the net more often. The house goalie follows the puck late. After a pass of 12 m/s he stands 1.1 m wrong, and ten perfect shots would beat him 32% of the time instead of 9%. That second part is a forecast without the game.

| | |
|---|---|
| Status | Answered for people. A forecast for the house goalie. The drill for the game is ready and not played |
| Checked | Self-reported |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code |
| Needs the game | No. Only the drill does |

## Before the run

- **Prediction**, posted in [issue 16](https://github.com/Dalfan4Puck/PHL-Brains/issues/16). Fewer than 1 shot in 10 comes after a pass across. The goalie is then 0.4 m later than after a carry, and 40% of the shots on net go in instead of 25%.
- **Main measure.** The share of shots on net that go in.
- **What came.** 7% of the shots, and a goalie 0.5 m later: both right. The goals: **not shown.** 33% against 28%, and from the same places nothing is left of it.

## People

1,893 hard shots from inside 15 m in 110 open games, five against five. Brackets are 95% intervals from drawing whole games.

| Before the shot | Shots | Goals per shot | On net | Of those on net, goals | Metres | Goalie off his usual place |
|---|--:|--:|--:|--:|--:|--:|
| carried for a second or more | 1,028 | 20.1% [17.8, 22.5] | 57.8% | 27.9% [24.8, 31.3] | 10.6 | 0.41 m |
| pass across | 125 | 19.2% [11.2, 27.1] | 48.0% | 33.3% [20.8, 44.9] | 7.7 | 0.89 m |
| another pass | 238 | 13.4% [9.1, 18.1] | 45.8% | 24.8% [17.1, 33.0] | 8.6 | 0.45 m |

- **From the same places a pass across brings no more goals:** −6 points per shot [−12, +1]. Shots on net: −16 points [−25, −7]. Two of three shooters hit the puck within a tenth of a second.
- **A goalie who stands wrong does concede.** Within 10 m, 13% of the shots on net go in when he is less than 0.25 m off, and 71% when he is 1.2 to 2 m off.
- **What to do with an open mate on the other side?** 703 such moments. Who shot himself: a goal within three seconds in 23% [18, 27]. Who passed to him: 16% [8, 25], and 57% of these passes arrived. Who did neither for a whole second: 5% [2, 8]. That last number says little by itself: many of them had no shot, and they have a second less. So compare from the same places (distance, angle, rivals, goalie and mate alike) and count the goals of ten seconds: kept 6% [3, 10], shot 20% [15, 24], passed 17% [9, 26]. Which way he faced and how the puck lay are not in this comparison. It says that such a moment does not last, not that a forced shot is good.

## The house goalie, without the game

A puck slides from A to B like a perfect pass, and ten perfect shots follow: five places along the goal line, on the ice and 0.9 m high. 72 pairs of places. [The real goalie network](https://github.com/Dalfan4Puck/PHL-Brains/issues/11) plays with a body that skates without the game. The save rule of [Finish](../../examples/finish/README.md) says what would go in.

| Pass | Goalie late, shot at once | All ten shots | After 0.2 s | After 0.5 s | Best of the ten, at once |
|---|--:|--:|--:|--:|--:|
| none, the puck lies there | 0.0 m | 9% | | | 44% |
| 8 m/s | 0.8 m | 22% | 17% | 13% | 81% |
| 12 m/s | 1.1 m | 32% | 25% | 18% | 89% |
| 18 m/s | 1.5 m | 51% | 46% | 35% | 97% |

He looks only at the puck. So a skater who carries it across at 8 m/s gets the first row of the passes, and a waiting shooter changes nothing.

## Our teams

192 shifts in [progress/runs](../../progress/runs), 89 minutes, both sides: **11 clean passes across.** While a mate had the puck inside 15 m, our forward was within 10 m of the net 17% of the time in five a side, and farther than 20 m away 51% of the time.

**So for our one forward:** shoot if you can hit the net. Never wait next to an open mate. When a mate has the puck near the net, be on the other side of it, and shoot at once. That third part does not happen today.

## One failure to look at

The table of the goalie counts shots that nobody has to hit. In people's games the shooter is the weak part: 42% on net after a pass across against 58% from the same places after a carry. A brain that cannot shoot from a moving puck wins nothing with a late goalie.

## Repeat it

```sh
python -m research.pass_across.people local/pass-people.npz    # replay packs 1 to 11, a few minutes the first time
python -m research.pass_across.teams
python -m research.pass_across.house local/pass-house.npz      # half a minute, needs PyTorch and SciPy
python -m research.pass_across.drill --play local/pass-ten --count 10       # Windows, the game
```

`people` counts goals with `research/last_ten_metres/shots.py` ([issue 14](https://github.com/Dalfan4Puck/PHL-Brains/issues/14)), and `house` moves the goalie with `research/late_goalie/house_goalie.py` ([issue 11](https://github.com/Dalfan4Puck/PHL-Brains/issues/11)). One version of each count, three versions of the forecast: a shooter who waits at B and a carrier gave the same numbers.

## Limits, and the next question

People's goalies are people. The forecast has perfect shots, a goalie who cannot touch the pass, and a save rule that has seen few goalies this far off their place. Shown with a full house of ten players (people) and with nobody but the goalie (forecast). Never tried: 2v1, 3v2 and the other small line-ups, where a pass across is easiest. Next: how often does a pass arrive at all, with whom around it?
