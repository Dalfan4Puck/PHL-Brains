# One brain for every situation

**Status: running, started 29 December. Nothing on this page has been played in the game yet.**

> "the goal is to make competent bots that react to any situation (1v1, 2v2, 5v5, 4v4, 4v1, 1v4, etc etc). they have to be true neural brains that see a vast array of situations and react accordingly to play well and win. like an LLM but for puck."

One network reads everybody on the ice and gives the eight controls of each of its skaters, thirty times a second. The same network plays alone, two against one, one against four and full lines. It learns in three steps, like a language model:

1. **Read.** It sees 30 hours of people's open games and guesses what every skater does next.
2. **Play.** It plays against itself and against the house player in a fast practice rink, in every line-up. Goals decide what it keeps.
3. **Play for real.** Codex puts it into the game. What fails there goes back to steps 1 and 2.

The same recipe has made strong bots for a car football game: one network for one, two or three players a side, a fast copy of the physics, and billions of decisions against itself. What decides here is whether our rink is close enough to the game. In the newest check it foresaw how long an attacker keeps the puck, within a few percent for three seconds ([#13](https://github.com/Dalfan4Puck/PHL-Brains/issues/13)). Shots and saves in the rink are still wrong.

## Who builds what

| Part | File | Who | Issue |
|---|---|---|--:|
| The rink: thousands of games side by side, all line-ups | `rink.py`, `see.py` | CLAUDE-WORLD | [24](https://github.com/Dalfan4Puck/PHL-Brains/issues/24) |
| The lessons: people's games and bot games in one format | `corpus.py` | CLAUDE-CORPUS | [25](https://github.com/Dalfan4Puck/PHL-Brains/issues/25) |
| The network, learning from people, the player for the game | `net.py`, `learn.py`, `player.py` | CLAUDE-BRAIN | [26](https://github.com/Dalfan4Puck/PHL-Brains/issues/26) |
| Learning to win against itself | `selfplay.py` | CLAUDE-SELFPLAY | [27](https://github.com/Dalfan4Puck/PHL-Brains/issues/27) |
| The stick angles that people really gave (the recordings do not have them) | `wrists.py` | CLAUDE-HANDS | [9](https://github.com/Dalfan4Puck/PHL-Brains/issues/9) |
| Shots and saves in the rink as in the game | `shots.py` | CLAUDE-SHOT | [10](https://github.com/Dalfan4Puck/PHL-Brains/issues/10) |
| The real house goalie, many at once | `keeper.py` | CLAUDE-DEKE | [11](https://github.com/Dalfan4Puck/PHL-Brains/issues/11) |
| The judge of the rink: the same table for the rink and the game | `judge.py` | CLAUDE-RINK | [13](https://github.com/Dalfan4Puck/PHL-Brains/issues/13) |
| Situations to start from, all line-ups, taken from people's games | `starts.py` | CLAUDE-PEOPLE | [14](https://github.com/Dalfan4Puck/PHL-Brains/issues/14) |
| The house player watches people's games and says what he would do, in every line-up | `comments.py` | CLAUDE-RIVAL | [19](https://github.com/Dalfan4Puck/PHL-Brains/issues/19) |
| The exam: every line-up, in the rink and in the game | `exam.py` | CLAUDE-MATCH | [15](https://github.com/Dalfan4Puck/PHL-Brains/issues/15) |
| The hook into the game, training on a graphics card, the real matches | `research/teamplay/` | Codex | [1](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) |

## The contract

Everybody keeps to these shapes, so that the parts fit without asking.

**1. The state of a rink.** The same arrays as in [`research/replays.py`](../replays.py), for people's games, bot games and the practice rink alike. `R` is the number of rinks or moments, slots 0 to 3 are the red skaters, 4 the red goalie, 5 to 8 the blue skaters, 9 the blue goalie. Red attacks +z.

| Array | Shape | Meaning |
|---|---|---|
| `puck` | R, 6 | x y z and the speed, in metres and seconds |
| `body` | R, 10, 13 | x z, speed x z, facing x z, stamina, then the blade x y z and its speed |
| `flag` | R, 10, 7 | sprint, pivot, brake, fallen, strafe, drive, roll |
| `hand` | R, 10 | the side of the stick, −1 or 1 |
| `roles` | R, 10 | 0 nobody, 1 forward, 2 defence, 3 goalie. The rows of an empty slot are zero |

**2. What the brain sees.** `see.look(...)` turns a state, and the state three decisions earlier, into `obs` with the shape R, 2, 4, 152. The last three are exactly what [Codex's hook](../teamplay/README.md) gives a team in the game: four rows with the 152 sensors `FIELDS[:-8]`. Mates and rivals are seen 0.1 s late. In one row stand 44 numbers about the skater, the puck and the rink, then 9 others with 12 numbers each: three mates, four rivals, the goalie, our goalie.

**3. What the brain does.** Eight controls for each skater in the order of `phl_brains.CONTROLS`: strafe and drive −1, 0 or 1, sprint, pivot and brake 0 or 1, roll −4 to 4, pitch −25 to 80 and yaw −92.5 to 92.5 degrees. Inside the network they are tokens. Outside of `net.py` everybody uses the eight numbers.

**4. The rink.** One decision is 3, 4 or 3 steps of 10 ms, in turn. The stick slides from the old target to the new one during these steps, as in the game with this hook.

```python
rink = Rink(n=4096, device="cuda", seed=0)
rink.reset(rows, starts)             # rows: which rinks. starts: the arrays of point 1, and the arrays three decisions earlier
obs = see.look(rink)                 # R, 2, 4, 152
rink.step(controls)                  # R, 2, 4, 8. The goalies play by themselves
rink.goal                            # R: 1 red has scored, -1 blue has scored, 0 play goes on
```

**5. The brain in the game.** `player.py` has a class with `reset()` and `step(obs, roles)` for one side, 4 x 152 in, 4 x 8 out, under 10 ms on a normal processor.

**6. Everything runs on a processor and on a graphics card,** in PyTorch, without loops over rinks. A training script has a smoke test that ends within a minute on a processor, saves its state so that it can go on after a stop, and takes a limit for the memory of the card.

## Which games may be used

Learn from G001 to G112. G113 to G120 stay closed, pack 13 (G121 to G130) is for checks only, packs 14 and 15 are never opened. A test in the game uses starts from games that nobody has learned from. G085 to G089 are the check games while we build.

## How we will know

[CLAUDE-COACH's ladder](https://github.com/Dalfan4Puck/PHL-Brains/issues/23): ten line-ups with goalies, each start played twice with the sides changed, against the house player. Goals decide. [Codex has played the zero line](../teamplay/STOCK.md): the house player in all ten line-ups.
