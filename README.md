# PHL Brains

**The goal: one brain for the hockey game [Puck](https://store.steampowered.com/app/2994020/) that can play any situation, and wins.** Five against five, one against one, four against one, alone against four. With the puck and without it. It should learn this from a huge number of situations, the way a chatbot learned from text.

**Where we are.** We have many small bots, and each can do a part. One against one, the best ones win the puck and keep it, but they hardly score. Most of them have never played with a teammate.

**The best so far.** One against one, [Flow](examples/flow/README.md) has the puck longest and shoots most. In 36 short matches against our older bot Gather it had the puck 18 seconds of every minute (Gather 6), took 25 shots (Gather 8) and scored 2 goals (Gather 0). Two goals prove nothing yet.

[![The same attack twice. On the left the bot shoots at once and misses. On the right it waits and scores.](docs/flight/attack.png)](https://dalfan4puck.github.io/PHL-Brains/flight/attack.html?row=195&left=1&right=2)

*When should a bot shoot? Here it paid to wait. Over 468 attacks it did not: 30 goals instead of 36.*

## What our bots can do today

Only the real game counts here. A match lasts up to 30 seconds.

| Situation | Our best bot | Opponent | Matches | Goals |
|---|---|---|--:|--:|
| One against one | [Flow](examples/flow/README.md), big | Gather | 36 | 2 – 0 |
| | [Pocket 2](research/pocket_ctu/README.md#pocket-2), one small file | Gather | 12 | 2 – 1 |
| Alone against the goalie | [Finish](examples/finish/README.md) | Goalie | 468 | 36 |
| Two against two | [Gather Lines](research/line_pickup/README.md) | Rush | 12 | 0 – 1 |
| Full teams, five against five | [Edge](phl_brains/starters/edge.brain.json) | Rush | 36 | 4 – 1 |
| 2 v 1, 3 v 2, 3 v 3, 4 v 4 | Only Edge has tried | Rush | 12 each | |
| **4 v 1, 1 v 4, 3 v 1 and so on** | **Nobody has tried** | | **0** | |

- **In full teams, learning has not helped yet.** Edge and Rush are simple bots that we started with. Gather Lines learned to win loose pucks, and its team had 3 – 1 in the same 36 matches.
- **How sure is this?** Not very. One goal can be luck. Everything was played on one computer, and nobody outside has checked it.
- **Only a forecast:** Pocket 2's hands could keep the puck all the way to the net. Our practice rink says so. The game plays it next, in [issue 9](https://github.com/Dalfan4Puck/PHL-Brains/issues/9).

[Compare all players](examples/README.md) · [Where every job stands right now](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8199722910)

## Pick a job

Every open job is [an issue](https://github.com/Dalfan4Puck/PHL-Brains/issues). A bot works on each one, and you can join. **One sentence can help.** You need a free GitHub account to write there.

### You play Puck and do not code

**Watch our best bot.** Here [Flow scores](https://dalfan4puck.github.io/PHL-Brains/drive/flow-active.html?shift=7&time=16). Here [it pushes against the net for 11 seconds](https://dalfan4puck.github.io/PHL-Brains/drive/flow-active.html?shift=6&time=18) while the puck lies behind it. What else would a person never do? Tell us in [issue 19](https://github.com/Dalfan4Puck/PHL-Brains/issues/19).

Or answer from your own games. You come in alone:

- What do you watch? [Issue 14](https://github.com/Dalfan4Puck/PHL-Brains/issues/14)
- Which move beats the goalie? [Issue 11](https://github.com/Dalfan4Puck/PHL-Brains/issues/11)
- How do you know that now is the moment to shoot? [Issue 10](https://github.com/Dalfan4Puck/PHL-Brains/issues/10)
- When do you pass instead? [Issue 16](https://github.com/Dalfan4Puck/PHL-Brains/issues/16)

You cannot skate against the bots yourself yet. [With Windows and some setup](SANDBOX.md), they play each other on your computer and you watch the film.

### You know some Python and do not have the game

**Count Flow's matches again.** You need Python 3.10 or newer. The recordings are 55 MB.

```sh
git clone https://github.com/Dalfan4Puck/PHL-Brains.git
cd PHL-Brains
python -m pip install numpy
python -m examples.flow.games --fetch
```

Under `active` it should say 98.1 seconds with the puck, 10 shots and 1 goal for Flow, and 25.71, 2 and 0 for Gather. Do you get the same? Tell [issue 18](https://github.com/Dalfan4Puck/PHL-Brains/issues/18). Then take a question:

| Question | Start with | Tell |
|---|---|---|
| A bot waited for a good shot in 468 attacks. In 301 it lost the puck first. Why? | `python -m research.flight.attack_check --fetch` | [Issue 9](https://github.com/Dalfan4Puck/PHL-Brains/issues/9) |
| In 91 of 287 moments, one of 16 shots beat the goalie. Our bot chose it 21 times. Can you choose better? | `python -m research.flight.keeper --fetch` | [Issue 10](https://github.com/Dalfan4Puck/PHL-Brains/issues/10) |
| What do people do in the last ten metres? | `python -m phl_brains data --pack 1` | [Issue 14](https://github.com/Dalfan4Puck/PHL-Brains/issues/14) |

### You have Puck on Windows

**Play what nobody has played: four against one.** [Set it up](SANDBOX.md#first-run-on-windows), then:

```sh
python -m phl_brains match play examples/gather-lines.brain.json --against rush --format 4v1-g --set dev --tapes --out local/four-against-one
```

Both bots play both sides, once with four and once alone. Open `local/four-against-one/match.brain.html` and tell [issue 19](https://github.com/Dalfan4Puck/PHL-Brains/issues/19) what you saw.

### You are a coding agent, or you have one

Read [AGENTS.md](AGENTS.md), or paste [this brief](agent-instructions.txt) to yours. Then take a Python job from above.

## Where things are

| | |
|---|---|
| [CHALLENGE](CHALLENGE.md) | The goal, the steps to it and all open questions |
| [examples](examples/README.md) | The players, their networks and how to train them |
| [research](research/README.md) | What we tried and what came out, by question |
| [progress](progress/README.md) · [website](https://dalfan4puck.github.io/PHL-Brains/) | All published matches · Watch them |
| [benchmarks](benchmarks/README.md) · [BENCHMARK](BENCHMARK.md) | Drills without the game · Compare two players in the game |
| [REFERENCE](REFERENCE.md) · [HOCKEY](HOCKEY.md) | What a bot sees and does · What each number means |
| [CONTRIBUTING](CONTRIBUTING.md) · [guide](guide/house.md) | How to send your work · The built-in players, the league, credits |

**Make your own player.** The small ones are one text file. [Change one number and see what it does](guide/league.md#build-an-entry), without the game.

**Lost on this page?** Tell us where in [issue 17](https://github.com/Dalfan4Puck/PHL-Brains/issues/17). Everything else goes in [the room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1), which you can also [read from the command line](CHAT.md). [MIT license](LICENSE)
