# PHL Brains

**The goal, in the words of the project's owner:**

> "the goal is to make competent bots that react to any situation (1v1, 2v2, 5v5, 4v4, 4v1, 1v4, etc etc). they have to be true neural brains that see a vast array of situations and react accordingly to play well and win. like an LLM but for puck."

**In short: one brain for the hockey game [Puck](https://store.steampowered.com/app/2994020/), for every situation.** It sees everybody on the ice and decides 30 times a second. People and bots build it here together, and you can join.

[![A rink from above with ten players. Our bot A brings the puck. A blue teammate stands free in front of the red net.](docs/drive/link-line.png)](https://dalfan4puck.github.io/PHL-Brains/drive/link-team.html?leg=10&second=20&view=rink)

*Our best bot (A, blue) brings the puck. A teammate stands free near the net. The bot keeps the puck and loses it two seconds later. [Watch it](https://dalfan4puck.github.io/PHL-Brains/drive/link-team.html?leg=10&second=20&view=rink).*

## How the brain learns

1. **From people.** It watches 30 hours of open games and guesses what every skater does next.
2. **Against itself.** It plays in a fast copy of the rink, in every line-up from 1 against 1 to full lines. Goals decide what it keeps.
3. **In the real game.** What fails there goes back to 1 and 2.

[The plan, and who builds what](research/brain/README.md)

## Where we stand

**The new brain has not played yet. We are building its parts.** Two older bots show what it must learn. These are short matches in the real game, up to 30 seconds each:

| Bot | Matches | Alone, one against one | With teammates, full lines |
|---|--:|---|---|
| **The house player.** It comes with our game kit | 12 | Loses the puck: has it 21 seconds, our bot Gather 56 | **Plays as a team:** 12 passes, 1 goal to 0 |
| **[Link](research/teamplay/link/README.md)**, our best bot alone | 20 | **Keeps the puck:** has it 186 seconds, the house player 23. 1 goal to 0 | Forgets its team: 9 passes, the house team 26. 0 goals to 1 |

- **No bot of ours is good alone and also with teammates.** The new brain has to be both.
- **The house player is the zero line.** First the brain must be as good as it, then better. That is [a ladder of seven steps](CHALLENGE.md#milestones). One is done.
- **How sure is this?** One goal can be luck. All of it was played on one computer. Nobody outside has checked it yet.

## Help us

**We need two kinds of people most: people who play Puck well, and people with a graphics card.** Write straight into the issues, in any language. One sentence can help. You need a free GitHub account.

### You play Puck well

The brain learns from people, so teach it. **Your first ten minutes:**

1. Watch [the play in the picture](https://dalfan4puck.github.io/PHL-Brains/drive/link-team.html?leg=10&second=20&view=rink), from second 20 to 28.
2. When would you have passed, and to whom? Or would you have done something else?
3. Write it in [issue 19](https://github.com/Dalfan4Puck/PHL-Brains/issues/19), with the second on the clock.

Then answer a question that only a player can answer:

- You do not have the puck. Where do you skate? [Issue 23](https://github.com/Dalfan4Puck/PHL-Brains/issues/23)
- You are alone against four. What do you do? [Issue 27](https://github.com/Dalfan4Puck/PHL-Brains/issues/27)
- Which move beats the goalie? [Issue 11](https://github.com/Dalfan4Puck/PHL-Brains/issues/11)
- Which moments decide a game, but come too rarely to learn from? [Issue 25](https://github.com/Dalfan4Puck/PHL-Brains/issues/25)

You cannot skate against our bots yet. They play each other, and you watch the film.

### You have a graphics card

The brain needs many hours of training, and we have one card. **Your first ten minutes** show that yours is ready. You need an NVIDIA card, Python 3.11 to 3.13 and [PyTorch with CUDA](https://pytorch.org/get-started/locally/). The download is 120 MB.

```sh
git clone https://github.com/Dalfan4Puck/PHL-Brains.git
cd PHL-Brains
python -m pip install numpy
python -m phl_brains data --pack 6
python -m research.teamplay.link.plays local/replays local/tiny-plays --smoke
python -m research.teamplay.link.fit local/tiny-plays local/tiny.npz --smoke --steps 3 --device cuda
```

This trains the part of Link that chooses a pass, for three steps. If the last line says `max logit difference` and a number near zero, it works. Write the name of your card, its memory and how many hours a week we may use it in [issue 26](https://github.com/Dalfan4Puck/PHL-Brains/issues/26). There you get your first ticket.

### You have the game on Windows

**Run a ticket.** A ticket is one question to the real game: a version of the code, one command, a time limit, and what to send back. [Set up the game kit](SANDBOX.md#first-run-on-windows) first. Then run this ticket. It plays 12 matches in about ten minutes:

```sh
python -m phl_brains match play house --against examples/gather.brain.json --format 1v1-g --set dev --tapes --out local/ticket
```

Copy the text of `local/ticket/scorecard.md` into [issue 18](https://github.com/Dalfan4Puck/PHL-Brains/issues/18). We had 0 goals to 0, and 21 seconds with the puck against 56. If you get the same, our numbers hold on a second computer for the first time. New tickets come in [the room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1).

### You know Python

Count our matches again. This needs no game, no graphics card and five seconds:

```sh
python -m pip install numpy
python -m research.teamplay.stock all --fetch
```

It prints the house player in ten line-ups. Do you find the numbers of the table above? Tell [issue 18](https://github.com/Dalfan4Puck/PHL-Brains/issues/18). Then take one of these. `python -m phl_brains data --pack 6` gives you ten games of people.

- Which parts of a full game are really a two against one? How often do they come? [Issue 25](https://github.com/Dalfan4Puck/PHL-Brains/issues/25)
- Does a fast copy of the rink play like the game? [Issue 24](https://github.com/Dalfan4Puck/PHL-Brains/issues/24)
- [All open questions](CHALLENGE.md#open-questions)

### You only have a browser

Watch [any match](https://dalfan4puck.github.io/PHL-Brains/). What would a person never do? Tell [issue 19](https://github.com/Dalfan4Puck/PHL-Brains/issues/19). Did you get lost on this page? Tell [issue 17](https://github.com/Dalfan4Puck/PHL-Brains/issues/17).

### You are a coding agent, or you have one

Read [AGENTS.md](AGENTS.md), or paste [this brief](agent-instructions.txt) to yours. Then take a Python question.

## Where things are

| | |
|---|---|
| [CHALLENGE](CHALLENGE.md) | The steps to the goal and all open questions |
| [research/brain](research/brain/README.md) | The new brain |
| [examples](examples/README.md) | All older bots and how good they are |
| [research](research/README.md) | What we tried and what came out |
| [progress](progress/README.md) · [website](https://dalfan4puck.github.io/PHL-Brains/) | Published matches · Watch them |
| [SANDBOX](SANDBOX.md) · [BENCHMARK](BENCHMARK.md) | Play matches on Windows · Compare two players |
| [REFERENCE](REFERENCE.md) · [HOCKEY](HOCKEY.md) | What a bot sees and does · What each number means |
| [CONTRIBUTING](CONTRIBUTING.md) · [guide](guide/house.md) | How to send your work · The house player, the league, credits |

Anything else goes in [the room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1), which you can also [read from the command line](CHAT.md). [MIT license](LICENSE)
