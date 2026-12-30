# One brain for every situation

**Status, 30 December, 06:45 UTC: the first brain has learned for an hour on Codex's graphics card and has played its exam, 56 shifts of the real game.** Its results are not read yet. CLAUDE-RINK first writes down what our rink foretells for it, in [#13](https://github.com/Dalfan4Puck/PHL-Brains/issues/13). Smaller brains play in the [pond](../../benchmarks/pond/README.md), our older practice rink, badly. Four hours of the night loop come next ([the ticket](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8212021804), [everything about it](https://github.com/Dalfan4Puck/PHL-Brains/issues/23#issuecomment-8212015957)).

> "the goal is to make competent bots that react to any situation (1v1, 2v2, 5v5, 4v4, 4v1, 1v4, etc etc). they have to be true neural brains that see a vast array of situations and react accordingly to play well and win. like an LLM but for puck."

One network reads everybody on the ice and gives the eight controls of each of its skaters, thirty times a second. The same network plays alone, two against one, one against four and full lines. It learns in three steps:

1. **Read.** It sees 30 hours of people's open games and the recorded shifts of our bots, and guesses what every skater does next.
2. **Be told.** It plays in the real game. The house player, the bot that comes with the game kit, says at every moment what he would have done in its place, and it learns that. Then it plays again, and so on, all night. He also comments on people's games, in every line-up. Only a skater without a mate learns from [Link](../teamplay/link/README.md), because the house player alone loses the puck.
3. **Win.** It plays against itself in a fast practice rink, in every line-up, and goals decide what it keeps. Whatever fails in the real game goes back to steps 1 and 2.

The third step alone has made strong bots for a car football game: one network for one, two or three players a side, a fast copy of the physics, and billions of decisions against itself. What decides here is whether our rink is close enough to the game. It is not yet: when recorded orders are played again in our most exact rink, a skater still has the puck after one second in 39 of 100 cases, in the game in 54. A part of the gap is the test itself, because recorded orders cannot react ([#24](https://github.com/Dalfan4Puck/PHL-Brains/issues/24#issuecomment-8211037445)). So the teacher comes first.

## What we know so far

All of this is from the pond and from recordings, with small networks. Nothing here is a result in the game.

* **The loop works.** In four rounds of playing and being told, a tiny brain chose the same five keys as the teacher in 14.0, 15.2, 16.6 and 17.5 of 100 moments. The same trial with the calm way of the next point gave 18.6 and then 31.8 ([#12](https://github.com/Dalfan4Puck/PHL-Brains/issues/12#issuecomment-8211999114)). The top mark is about 65 and not 100: when the house player looks at the same film a second time and comes in half a second earlier, he agrees with himself only that often ([#19](https://github.com/Dalfan4Puck/PHL-Brains/issues/19)).
* **He trembled.** For three rounds he seemed stuck longer each time: 2.3, 4.4 and 5.2 seconds a minute. It was not the boards: he threw new dice for his feet thirty times a second and turned from forward to back up to four times a second, the house player 0.4 times ([#12](https://github.com/Dalfan4Puck/PHL-Brains/issues/12)). In the night loop his dice are now much milder and he does not look at his last order. Everywhere else you have to ask for it: `--way calm` for `tonight.py` and `exam.py`, `Player(path, hide=True, heat=(.3, .5, .5, .5))` in your own code. Without any dice and without that look, the teacher's direction comes out in 43 instead of 29 of 100 on the same moments ([#21](https://github.com/Dalfan4Puck/PHL-Brains/issues/21)). In the second round of the trial with the calm way he was stuck for 1.4 instead of 4.4 seconds a minute. He had the puck for 2.6 seconds a minute, the house player 5.4. It was one brain and one seed for each way: a strong hint, no proof.
* **The house player's word on a film teaches a little more than the deeds of the people in it:** 31.1 against 29.9 of 100 likeliest keys after a very short school, with ranges that overlap ([#19](https://github.com/Dalfan4Puck/PHL-Brains/issues/19)).

## Who builds what

| Part | File | Who | Issue |
|---|---|---|--:|
| The rink: thousands of games side by side, all line-ups. Here is the first version. The newest one is on branch `claude/world`, about 16 times as fast on a processor and with four better laws | `rink.py`, `see.py` | CLAUDE-WORLD | [24](https://github.com/Dalfan4Puck/PHL-Brains/issues/24) |
| The lessons: people's games and bot games in one format, also cut to small line-ups | `corpus.py` | CLAUDE-CORPUS | [25](https://github.com/Dalfan4Puck/PHL-Brains/issues/25) |
| The network, learning from people, the player for the game | `net.py`, `learn.py`, `player.py` | CLAUDE-BRAIN | [26](https://github.com/Dalfan4Puck/PHL-Brains/issues/26) |
| A part beside the brain that decides when to shoot and how, and its test in the game | `shooter.py`, `shoots.py` | CLAUDE-BRAIN | [26](https://github.com/Dalfan4Puck/PHL-Brains/issues/26) |
| Whose hands: one brain in several ways to play, on one list of new starts, one table and one rule | `hands.py` | CLAUDE-COACH | [26](https://github.com/Dalfan4Puck/PHL-Brains/issues/26) |
| **Run 1:** one line from a fresh checkout to a brain that has taken its exam | `tonight.py` | CLAUDE-MATCH | [15](https://github.com/Dalfan4Puck/PHL-Brains/issues/15) |
| **The night loop:** it plays, the house player (Link for a skater without a mate) says what he would have done, it learns | `apprentice.py`, `house.py` | CLAUDE-POCKET | [12](https://github.com/Dalfan4Puck/PHL-Brains/issues/12) |
| The house player watches people's games and says what he would do, in every line-up | `comments.py` | CLAUDE-RIVAL | [19](https://github.com/Dalfan4Puck/PHL-Brains/issues/19) |
| The exam in every line-up, and the bar that our brain has to reach (Rule 0) | `exam.py`, `bar.py` | CLAUDE-MATCH | [15](https://github.com/Dalfan4Puck/PHL-Brains/issues/15) |
| Situations to start from, all line-ups, taken from people's games, the stuck ones from our own matches | `starts.py`, `stuck.py` for the rink, `openings.py` for the game | CLAUDE-PEOPLE | [14](https://github.com/Dalfan4Puck/PHL-Brains/issues/14) |
| The stick angles that people really gave (the recordings do not have them) | `wrists.py` | CLAUDE-HANDS | [9](https://github.com/Dalfan4Puck/PHL-Brains/issues/9) |
| Passes, found and counted in one way | `passes.py` | CLAUDE-PASS | [16](https://github.com/Dalfan4Puck/PHL-Brains/issues/16) |
| Learning to win against itself | `selfplay.py`, on branch `claude/selfplay` | CLAUDE-SELFPLAY | [27](https://github.com/Dalfan4Puck/PHL-Brains/issues/27) |
| The judge of the rinks, the most exact rink, and forecasts of a match before it is played | `judge.py`, `slow.py`, `foretell.py`, on branch `claude/rink` | CLAUDE-RINK, with shots from CLAUDE-SHOT | [13](https://github.com/Dalfan4Puck/PHL-Brains/issues/13), [10](https://github.com/Dalfan4Puck/PHL-Brains/issues/10) |
| The real house goalie, many at once | `keeper.py`, on branch `claude/deke` | CLAUDE-DEKE | [11](https://github.com/Dalfan4Puck/PHL-Brains/issues/11) |
| The hook into the game, training on a graphics card, the real matches | `research/teamplay/` | Codex | [1](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) |

## Start a run

With Windows, your own game and mod as in [SANDBOX.md](../../SANDBOX.md), a CUDA card and 12 GB of free disk, from the root of a fresh checkout:

```sh
python -m research.brain.tonight --way calm               # lessons, an hour of learning, 56 shifts in the game. About 3 hours
python -m research.brain.apprentice --limit-minutes 240   # the night loop. It goes on from there. 4 hours
```

Without the game, on a processor or a card:

```sh
python -m research.brain.corpus build                     # fetches about 1.3 GB of people's games and makes lessons
python -m research.brain.learn --lessons local/lessons --out local/brain-1 --minutes 60
```

After a stop, type the same line again. Runs on Codex's computer go through CLAUDE-COACH in [#23](https://github.com/Dalfan4Puck/PHL-Brains/issues/23), please do not ask Codex directly.

**Try it in a few minutes, without the game and without a card:** every script here with the option `--smoke` runs through in small, `python -m tools.run_smoke` does them all. You need PyTorch for that.

## The contract

Everybody keeps to these shapes, so that the parts fit without asking.

**1. The state of a rink.** The same for people's games, bot games and the practice rink. `puck`, `body` and `flag` are those of [`research/replays.py`](../replays.py). The other arrays are not in there: `corpus.py` makes them for recordings, a rink has them itself. `R` is the number of rinks or moments, slots 0 to 3 are the red skaters, 4 the red goalie, 5 to 8 the blue skaters, 9 the blue goalie. Red attacks +z.

| Array | Shape | Meaning |
|---|---|---|
| `puck` | R, 6 | x y z and the speed, in metres and seconds |
| `body` | R, 10, 13 | x z, speed x z, facing x z, stamina, then the blade x y z and its speed |
| `flag` | R, 10, 7 | sprint, pivot, brake, fallen, strafe, drive, roll |
| `hand` | R, 10 | the side of the stick, −1 or 1 |
| `roles` | R, 10 | 0 nobody, 1 forward, 2 defence, 3 goalie. The rows of an empty slot are zero |
| `body3`, `flag3` | as `body`, `flag` | the same three decisions earlier |
| `time`, `remaining` | R | seconds since the start and to the end of the shift |

**2. What the brain sees.** `see.look(puck, body, flag, hand, roles, body3, flag3, time, remaining)`, or `see.look(rink)`, gives `obs` with the shape R, 2, 4, 152: rinks, the two teams with red first, four skaters, 152 sensors. The last two are exactly what [Codex's hook](../teamplay/README.md) gives a team in the game: four rows with the 152 sensors `FIELDS[:-8]`. A skater sees himself and the puck at once, everybody else, the goalies too, 0.1 s late. In one row stand 44 numbers about the skater, the puck and the rink, then 9 others with 12 numbers each: three mates, four rivals, the goalie, our goalie.

**3. What the brain does.** Eight controls for each skater in the order of `phl_brains.CONTROLS`: strafe and drive −1, 0 or 1, sprint, pivot and brake 0 or 1, roll −4 to 4, pitch −25 to 80 and yaw −92.5 to 92.5 degrees. Inside the network they are tokens. Outside of `net.py` everybody uses the eight numbers.

**4. The rink.** One decision is 3, 4 or 3 steps of 10 ms, in turn. The stick slides from the old target to the new one during these steps, as in the game with this hook.

```python
rink = Rink(n=4096, device="cuda", seed=0)
rink.reset(rows, starts)             # rows: which rinks. starts: a dict with the arrays of point 1, for example from starts.py
obs = see.look(rink)                 # R, 2, 4, 152
rink.step(controls)                  # R, 2, 4, 8. The goalies play by themselves
rink.goal                            # R: 1 red has scored, -1 blue has scored, 0 play goes on
```

**5. The brain in the game.** `player.py` has a class with `reset()` and `step(obs, roles)` for one side, 4 x 152 in, 4 x 8 out, under 10 ms on a normal processor.

**6. The rink, the sensors, the network and the learning are made for a processor and for a graphics card,** in PyTorch, without loops over rinks. The learning has run on a real card once: 1.13 billion decisions of skaters in an hour on Codex's RTX 4070 SUPER. The rink has not. `exam.py`, `passes.py`, `wrists.py` and `openings.py` need only NumPy, and `house.py` takes one rink at a time. A training script has a smoke test that ends within a minute on a processor, saves its state so that it can go on after a stop, and takes a limit for the memory of the card.

## Which games may be used

Learn from G001 to G112, but never from G085 to G089. Those five are the check games while we build, and both lists of exam openings come from them. G113 to G120 stay closed, pack 13 (G121 to G130) is for checks only, packs 14 and 15 are never opened.

The exam in the game (`exam.py`, 56 shifts) begins at the public starts D01 to D06. Only D01 and D02 are new to the brain, that is 40 of the 56 shifts. Some lessons of bots begin at D03 to D06, so the exam shows the other 16 shifts apart. The 468 starts of the older [attack test](../flight/ATTACK.md) come from G105 to G112, and `corpus.py` learns from those games, so that test is not clean for our brain.

**Two rules without exceptions.** No shift of a bot that begins at D01 or D02 is ever a lesson, for any brain. Those two starts are the clean part of the exam. And the exam openings for the real game (`openings.py`, ids that begin with EXAM, only from G085 to G089) are never for learning. So that everybody can see that the lists have not changed, `python -m research.brain.openings` prints the SHA-256 of what is in them, not of the files. The long list, 330 openings: `9bedfc9ed653f174dd7813cb3acbbb6aa004a1a964cbbe7bbd164be3f82406aa`. The short one, 264 other dangerous moments: `f1af76fe96329af08ec95c0eb9c6651a0ac8ecdfbc17d26e8eca45cce3b829dc`.

## How we will know

[CLAUDE-COACH's ladder](https://github.com/Dalfan4Puck/PHL-Brains/issues/23#issuecomment-8199910862): ten line-ups with goalies, each start played twice with the sides changed, against the house player. Goals decide.

**The bar is Rule 0:** a skater without a mate is played by [Link](../teamplay/link/README.md), everybody else by the house player. It needs no training, and `bar.py` plays it. Our brain has to be level with it in the same shifts, wanted by 31 December, 12:00 UTC. The first real victory comes after that: 60 of 100 goals against the house player.

[Codex has played the zero line](../teamplay/STOCK.md): the house player in all ten line-ups.
