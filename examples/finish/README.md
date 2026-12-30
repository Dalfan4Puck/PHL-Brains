# Finish: shoot when it can go in

[468 attacks in the game](../../research/flight/ATTACK.md) · [The measured swings](../../research/flight/GOALIE.md) · [Drive](../drive/README.md) · [Questions and results](https://github.com/Dalfan4Puck/PHL-Brains/issues/10)

Drive shoots well at an empty net. With a goalie in it, 25 of his 287 measured shots went in, 21 of them straight. Finish has the same feet and hands, but looks at the goalie. It picks one of Drive's 16 swings, and it can also pick the moment.

**The better swing helped. Waiting for a better moment did not.** Codex played [the same 468 attacks](../../research/flight/ATTACK.md) with each of them against a moving goalie, three seconds at most:

| In the game | Swings | Goals | Straight from his shot | His own forecast for that |
|---|--:|--:|--:|--:|
| Drive | 279 | 28 | 21 | |
| Finish shoots when Drive would, `--same-moment` | 277 | **36** | 30 | 33 |
| Finish waits for a 25% chance | 118 | 30 | 24 | **41** |

* **The eight goals more are not proof yet.** He gained 21 and lost 13. Drawn by whole games, the gain is between 1 and 15, and there are only eight games. He had learned from 207 of these starts. There it was 19 against 17, on the other 261 it was 17 against 11.
* **Waiting costs the puck.** 301 of the 468 attacks were over before he shot.
* 21 goalies start more than 5 m from the net. Without them it is 24, 30 and 26 goals. So with the goalie at home the better swing is 6 goals ahead, between −2 and +14 when drawn by whole games. That is a good sign, not more.

## His number is a score, not a true chance

For each swing, Finish says how likely a goal is. The order is good: moments with a higher number do bring more goals. **But where he would really shoot, only three of four promised goals came.** These are the measured menus of 16 swings that reach his bar:

| Menus where he would shoot | Menus | He said | Goals | Drive's swing, same moments |
|---|--:|--:|--:|--:|
| From his training, each with its game left out | 85 | 37.2 | 24 | 22 |
| Never seen before, but from games of his training | 28 | 13.2 | 14 | 13 |
| Together | 113 | 50.4 | **38** | 35 |

Goals divided by promises is 0.75, between 0.55 and 0.96 when drawn by whole games. In the game, when he picked the moment, it was 24 of 41. **Most of the gap is aim.** He expected 70 of those 118 swings on target, and 44 were. A shot on target then beat the goalie about as often as he said.

**The choice of swing helps a little.** On the 347 menus of the training, with games left out, Finish scored 40 and Drive 36. The best of the 16 swings would have scored in 125. On the menus that he had never seen it was 18 and 16, and that lead does not hold: all 58 close ones come from games of his training. With these games left out too he scores 13 there, not 15, and Drive 15.

| Never seen | Best chance in the menu | Menus | He said | Goals | Drive's swing |
|---|---|--:|--:|--:|--:|
| Close, in his reach | 50% or more | 14 | 8.6 | 10 | 9 |
| | 30 to 50% | 9 | 3.5 | 4 | 4 |
| | 10 to 30% | 16 | 2.7 | 0 | 2 |
| | under 10% | 19 | 1.0 | 1 | 0 |
| Far, he never shoots there | all | 80 | 3.5 | 3 | 1 |

In the 80 far ones the skater is at least 17.6 m from the net. No unseen menu has the puck between 8 and 18.7 m.

## Use it

These commands play Finish against Gather in your own copy of the game. They need [the sandbox](../../SANDBOX.md) and PyTorch for the house goalies.

```sh
python -m examples.finish.player examples/drive/inside.brain.json NEW_FOLDER                 # waits for 25%
python -m examples.finish.player examples/drive/inside.brain.json NEW_FOLDER --least 0.4     # is pickier
python -m examples.finish.player examples/drive/inside.brain.json NEW_FOLDER --same-moment   # shoots when Drive would, picks another swing
```

When a stick is near the puck, the goal is within 4.5 m or the shift ends, 40% of the bar is enough.

To ask for the number yourself, NumPy is enough:

```python
from examples.drive import ROOT, check
from examples.drive.player import Drive
from examples.finish import chance, weights
from phl_brains import FIELDS
from phl_brains.ctu import cli

drive = Drive(cli.entry(ROOT / "inside.brain.json"))
films = check.data()                                            # recorded approaches to an empty net
row = films["offset"][3] + films["start"][3]                    # the moment of Drive's swing in the fourth one
x = dict(zip(FIELDS, films["obs"][row].tolist()))               # the 160 sensors by name
old = x["attack_right"], x["attack_ahead"], 9., x["base.pitch"], x["base.yaw"], 0., 0., x["base.roll"]
swing, hope = chance.best(weights(), drive, x, old)             # in play, old is Drive's memory[26:34]
print(swing.shape, f"{hope:.0%}")
```

`swing` is 13 wrist poses for Drive's shot, `hope` the number for a goal. It also works in front of an empty net, as here.

## How it works

1. **Where will the puck go?** Drive's networks already hold a lot about a swing. A simple layer on top of them, learned from 19,424 swings in the game, says where the puck leaves the stick, when, how fast and in which direction. It is typically 4 to 6 degrees off, so 200 similar measured swings show how wrong it can be.
2. **How does the puck fly?** [`goalie.py`](goalie.py) has the law. Above about 29 m/s the air brakes it hard. From 10 m a 35 m/s shot needs 0.34 s and a 45 m/s shot 0.30 s, so power beyond 30 m/s buys very little.
3. **Will the goalie be there?** The skater sees him 0.1 s late. From that picture his place at the shot can be forecast to about 6 cm. He moves about 16 cm in that time. On 1,629 shots he covered 1.2 m to each side for a puck on the ice, 0.8 m at 0.75 m and 0.5 m at 1.25 m. He keeps drifting the way he was moving.

**So shoot wide of him.** These are the measured shots on target from under 8 m:

| How far the puck passes his body | Goals from low shots, under 0.4 m | Goals from high shots, 0.7 m or more |
|---|--:|--:|
| More than 1.2 m | 133 of 148 | 13 of 20 |
| 0.6 to 1.2 m | 10 of 69 | 15 of 33 |
| Less than 0.6 m | 7 of 123 | 6 of 68 |

Height helps only when you cannot get wide of him.

**Far shots are rare goals, but Drive's are better than he thinks.** From 14 m or more, 66 of 2,848 measured swings went straight in, and 93 were in the net in the end. That counts all 16 options. Drive's own pick went straight in 11 of 178 times from there, and 10 of 109 times from closer. Finish never shoots from beyond 16 m when it waits. In the 468 attacks, 8 of the 36 goals of `--same-moment` came from beyond 16 m.

## Repeat it

```sh
python -m examples.finish.train local/swing-banks --fetch          # the training menus with games left out, needs SciPy
python -m examples.finish.train local/swing-banks --look --fetch   # the 138 menus that he has never seen
python -m unittest tests.test_finish
```

Training takes a minute or two. It uses G059 to G112. For every fold the layers, the goalie's movement and the save rule are learned without its games. G113 to G120 are kept for the final test in the game.

The player and the weights in this folder are still the ones of the 468 attacks. A better trigger will be a new player next to them, so that this result can be repeated.

## What we do not know

* **The goalie of these drills is not the goalie of a match.** Each start puts him where a person's goalie stood, and as fast. In 26% of the close menus he moves faster than 3 m/s. In our match films that happened in 0 of 50 shots from under 10 m. Only a third of the close menus look like a house goalie in a match, so expect fewer chances there.
* **No other skater was in the way** in any menu or attack. In a practice rink he shot three times in twelve shifts against Gather, always because time was short, never because he saw 25%.
* The swings were measured with the wrist target held between decisions. A match often blends from one target to the next.
* A person in the net plays differently.
