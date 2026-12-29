# Finish: shoot when it can go in

[The measured swings](../../research/flight/GOALIE.md) · [Drive](../drive/README.md) · [Report a result](https://github.com/Dalfan4Puck/PHL-Brains/issues/1)

Drive shoots well at an empty net. With a goalie in it, 21 of his 287 shots went in. Finish has the same feet and hands, but looks at the goalie and answers two questions: **which swing, and is now the moment?**

**The moment matters most.** For each of Drive's 16 swings, Finish says how likely a goal is. This is what happened on 138 menus of swings that it had never seen. The weights were fixed before the files were opened:

| Its best chance in the menu | Menus | Goals it expected | Goals |
|---|--:|--:|--:|
| 50% or more | 17 | 10.4 | **12** |
| 30 to 50% | 9 | 3.5 | **4** |
| 10 to 30% | 20 | 3.4 | 0 |
| under 10% | 92 | 2.0 | 2 |

**The choice of swing helps little.** On the same 138 menus Finish scored 18 and Drive 16. On the 347 menus of its training, each judged with its game left out, it was 42 and 36. The best of the 16 swings would have scored in 32 and 125.

No match has been played with it yet. That is the next step, and it needs the game.

## Use it

```sh
python -m examples.finish.player FEET.brain.json NEW_FOLDER                 # waits for a 25% chance
python -m examples.finish.player FEET.brain.json NEW_FOLDER --least 0.4     # is pickier
python -m examples.finish.player FEET.brain.json NEW_FOLDER --same-moment   # shoots when Drive would, picks another swing
```

`FEET.brain.json` is the same local skating file that Drive needs. Three players separate the two questions: Drive, `--same-moment`, and waiting. When a stick is near the puck, the goal is within 4.5 m or the shift ends, 40% of the chance is enough.

To ask for the number yourself:

```python
from examples.finish import weights, chance
w = weights()
swing, hope = chance.best(w, drive, x, old)     # x: the 160 sensors, old: Drive's memory[26:34]
```

`swing` is 13 wrist poses for Drive's shot, `hope` the chance of a goal. It also works in front of an empty net.

## How it works

1. **Where will the puck go?** Drive's networks already hold a lot about a swing. A simple layer on top of them, learned from 19,698 swings in the game, says where the puck leaves the stick, when, how fast and in which direction. It is typically 4 to 6 degrees off, so 200 similar measured swings show how wrong it can be.
2. **How does the puck fly?** [`goalie.py`](goalie.py) has the law. Above about 29 m/s the air brakes it hard. From 10 m a 35 m/s shot needs 0.34 s and a 45 m/s shot 0.30 s, so power beyond 30 m/s buys very little.
3. **Will the goalie be there?** The skater sees him 0.1 s late. From that picture his place at the shot can be forecast to about 3 cm. On 1,629 shots he covered 1.2 m to each side for a puck on the ice, 0.8 m at 0.75 m and 0.5 m at 1.25 m. He keeps drifting the way he was moving.

**So the easy goals are high, beside him, against his movement and from close enough.** From 14 m or more, 66 of 2,848 swings went in.

## Repeat it

```sh
python -m examples.finish.train local/swing-banks --fetch     # the tables above with games left out, needs SciPy
python -m examples.finish.train local/swing-banks --look      # the 138 menus
python -m unittest tests.test_finish
```

Training takes under a minute. It uses G059 to G112. G113 to G120 are kept for the final test in the game.

## What we do not know

* The 26 good menus come from places where a person carried the puck. Whether Drive's feet and hands get there is open.
* The swings were measured with the wrist target held between decisions. A match often blends from one target to the next.
* There was no other skater in the way.
* The goalie is the house goalie. A person plays differently.
