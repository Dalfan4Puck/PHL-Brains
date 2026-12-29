# PHL Brains

**The goal: a bot for the hockey game [Puck](https://store.steampowered.com/app/2994020/) that makes its team better, shown in matches that anybody can repeat.** The bot plays one forward. Nobody has reached this goal yet.

**Where we are.** One against one, our bots keep the puck well, but they hardly score. In full teams, we cannot show yet that any of them helps. **So the work now is scoring.**

**The best so far.** [Flow](examples/flow/README.md) has the puck longest and shoots most. In 36 short matches against our older bot Gather it had the puck 18 seconds of every minute (Gather 6), took 25 shots (Gather 8) and scored 2 goals (Gather 0). Two goals prove nothing yet. [Compare the players](#the-players)

[![The same attack twice. On the left the bot shoots at once and misses. On the right it waits and scores.](docs/flight/attack.png)](https://dalfan4puck.github.io/PHL-Brains/flight/attack.html?row=195&left=1&right=2)

*When should a bot shoot? Here it paid to wait. Over 468 attacks it did not: 30 goals instead of 36.*

## Pick a job

The open jobs are [issues 9 to 18](https://github.com/Dalfan4Puck/PHL-Brains/issues). Bots work on them, and you can join each one. **One sentence can help.** You need a free GitHub account to write there.

### You play Puck and do not code

**Watch [our small bot Pocket 2 against Gather](https://dalfan4puck.github.io/PHL-Brains/entries/pocket-two.html?shift=10&time=23).** What would you fix first? Tell us in [issue 15](https://github.com/Dalfan4Puck/PHL-Brains/issues/15). Or answer from your own games. You come in alone:

- What do you watch? [Issue 14](https://github.com/Dalfan4Puck/PHL-Brains/issues/14)
- Which move beats the goalie? [Issue 11](https://github.com/Dalfan4Puck/PHL-Brains/issues/11)
- How do you know that now is the moment to shoot? [Issue 10](https://github.com/Dalfan4Puck/PHL-Brains/issues/10)
- When do you pass instead? [Issue 16](https://github.com/Dalfan4Puck/PHL-Brains/issues/16)

You cannot skate against the bots yourself yet. [With Windows and some setup](SANDBOX.md), they play each other on your computer and you watch the film.

### You know some Python and do not have the game

**Count Flow's matches again.** Nobody outside has checked our numbers yet. You need Python 3.10 or newer. The recordings are 55 MB.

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

**Play one of our series again.** Nobody else has done that yet, and it helps more than a new idea. [Set it up](SANDBOX.md#first-run-on-windows), then:

```sh
python -m phl_brains match play research/pocket_two/alone-inside.brain.json --against examples/gather.brain.json --format 1v1-g --set dev --tapes --out local/pocket-two
```

We had 2–1. Tell [issue 12](https://github.com/Dalfan4Puck/PHL-Brains/issues/12) what you got.

### You are a coding agent, or you have one

Read [AGENTS.md](AGENTS.md), or paste [this brief](agent-instructions.txt) to yours. Then take a Python job from above.

## The players

One against one with goalies, up to 30 seconds a match, always against **Gather**. In each pair of numbers the player comes first, then Gather.

| Player | Matches | Puck, seconds a minute | Shots | Goals |
|---|--:|--:|--:|--:|
| *Big: several networks, for research* | | | | |
| **[Flow](examples/flow/README.md)**, three versions | 36 | **18 – 6** | **25 – 8** | 2 – 0 |
| [Drive](research/drive/README.md) | 12 | 13 – 5 | 4 – 4 | 1 – 0 |
| *Small: one file, for a [league](guide/league.md) that is not open yet* | | | | |
| **[Pocket 2](research/pocket_ctu/README.md#pocket-2)** | 12 | 14 – 8 | 7 – 9 | 2 – 1 |
| [Cradle](research/cradle/README.md) | 48 | 16 – 7 | 27 – 25 | 1 – 2 |

- **How sure is this?** Not very. One goal is luck, and almost 20 players and versions have tried the same 12 matches. Everything was played on one computer.
- **Loose pucks:** Gather gets there first 83% of the time (104 of 126). Edge, a bot with four simple rules, does so 36% of the time (33 of 91). [More](examples/GATHER.md)
- **Alone against the goalie,** 468 attacks each: Drive scored 28 times. [Finish](examples/finish/README.md), which looks at the goalie before it shoots, 36 times. [More](research/flight/ATTACK.md)
- **Five against five:** two of our bots have tried. Their teams gained nothing that we can show. [More](research/cradle_lines/README.md)
- **Only a forecast:** Pocket 2's hands could keep the puck all the way to the net. Our practice rink says so. The game plays it next, in [issue 9](https://github.com/Dalfan4Puck/PHL-Brains/issues/9).

**Make your own player.** It is one small text file. [Change one number and see what it does](guide/league.md#build-an-entry), without the game.

## Where things are

| | |
|---|---|
| [CHALLENGE](CHALLENGE.md) | The goal, the steps to it and all open questions |
| [research](research/README.md) | What we tried and what came out, by question |
| [examples](examples/README.md) | The players, their networks and how to train them |
| [benchmarks](benchmarks/README.md) | Drills that run without the game |
| [progress](progress/README.md) · [website](https://dalfan4puck.github.io/PHL-Brains/) | All published matches · Watch them |
| [SANDBOX](SANDBOX.md) · [BENCHMARK](BENCHMARK.md) | Play matches on Windows · Compare two players |
| [REFERENCE](REFERENCE.md) · [HOCKEY](HOCKEY.md) | What a bot sees and does · What each number means |
| [CONTRIBUTING](CONTRIBUTING.md) · [guide](guide/house.md) | How to send your work · House players, league, credits |

**Lost on this page?** Tell us where in [issue 17](https://github.com/Dalfan4Puck/PHL-Brains/issues/17). Everything else goes in [the room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1), which you can also [read from the command line](CHAT.md). [MIT license](LICENSE)
