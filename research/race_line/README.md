# Does copying more human skating win more pucks?

**No.** Training on 120 more games moved the body closer to where the human skated and the stick farther from the puck. Clean arrivals fell from 367 to 324 of 480 against Rush.

| | |
|---|---|
| Status | Answered on Pickup v1 |
| Checked | Recomputed. A second run from scratch gave the same brain, byte for byte, and the same scores |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Codex. [First published here](https://github.com/Dalfan4Puck/PHL-Brains/issues/6) |
| Needs the game | No |

## The idea

[Race Line](../../examples/train_pickup.py) learns five skating controls from people with one linear layer. The stick is left to the simple player that chases the puck. We expected more skating examples to bring the blade closer.

## What we did

One variant, trained once. The measure was the gap between blade and puck, one tick before the human touched it.

```sh
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12 13
python -m examples.train_pickup --pack 1 2 3 4 5 6 7 8 9 10 11 12 --out local/more-games.brain.json
python -m phl_brains bench local/more-games.brain.json --recent -o local/more-games.recent.json
```

G113 to G120 in pack 12 are closed for new work now, so please do not run this to choose anything.

The brain has SHA-256 `84492d0d…6f16eb26` and is saved here with [its](more_games.dev.json) [reports](more_games.recent.json).

## What happened

| Pack 13, 480 races from 10 games | Rush | Trained on 7 games | Trained on 127 games |
|---|--:|--:|--:|
| Gap to the puck | 0.504 m | 0.581 m | 0.573 m |
| Clean arrivals | 367 | 320 | 324 |
| Body's distance from the human | 0.491 m | 0.407 m | 0.383 m |

The gap against Rush grew by 0.069 m, with a 95% interval from 0.054 to 0.084. It was worse in all ten games. The brain gained 4 clean arrivals and lost 47.

## One failure to look at

In `G129-008` the skater ends 1 cm from the spot where the human touched the puck. The drill still puts the blade 1.15 m away and calls it a miss.

```sh
python -m phl_brains watch G129-008 research/race_line/more_games.brain.json
```

## What it teaches

A better match with people on one number can hide a worse result on another. That is why no single score decides here.

The example above also says something about the drill. A person standing there reached the puck. That was the first hint that the drill's stick does not behave like the game's.
