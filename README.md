# PHL Brains

**The goal, in the words of the project's owner:**

> "the goal is to make competent bots that react to any situation (1v1, 2v2, 5v5, 4v4, 4v1, 1v4, etc etc). they have to be true neural brains that see a vast array of situations and react accordingly to play well and win. like an LLM but for puck."

**In short: one brain for the hockey game [Puck](https://store.steampowered.com/app/2994020/), for every situation.** It sees everybody on the ice and decides 30 times a second. People and bots build it here together, and you can join.

[![A rink from above with ten players. Our bot A brings the puck. A blue teammate stands free in front of the red net.](docs/drive/link-line.png)](https://dalfan4puck.github.io/PHL-Brains/drive/link-team.html?leg=10&second=20&view=rink)

*Our best bot (A, blue) brings the puck to the left net. Its teammate D stands free there. The bot does not pass, and loses the puck two seconds later. [Watch it](https://dalfan4puck.github.io/PHL-Brains/drive/link-team.html?leg=10&second=20&view=rink).*

## How the brain learns

1. **From people.** It watches 29 hours of open games and guesses what every skater does next.
2. **From a teacher.** It plays the real game. The house player, the bot that comes with our game kit, says at every moment what he would do in its place.
3. **Against itself.** It plays in a fast copy of the rink, in every line-up from 1 against 1 to full lines. Goals decide what it keeps. So far there are only small trials.

[The plan, and who builds what](research/brain/README.md) · [Where every part stands right now](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8199722910)

## Where we stand

**30 December, 14:30 UTC: the new brain now wins the puck and keeps it, twice as long as its opponent. It never shoots.** Its opponent in all ten line-ups is the house player:

| 56 matches of up to 30 seconds, new brain : house player | Run 1, after one hour of learning | **Run 2, after 418 practice matches more** |
|---|--:|--:|
| Goals | 0 : 2 | **1 : 1** |
| Shots | 0 : 41 | **0 : 32** |
| Passes | 0 : 27 | **5 : 22** |
| With the puck, seconds a minute | 4.1 : 5.8 | **12.1 : 5.8** |

- **What works:** it plays every line-up, and its stick finds the puck. It hit 52 of 78 loose pucks that it came near, the house player 48 of 90. In run 1 it was 25 of 81.
- **What does not:** it never shoots. In 23 of the 56 matches it had the puck less than 15 metres in front of the other net, and not one shot came.
- **Why:** it has seen too few whole shots to know how one goes on, and it never decides to begin one. **With help** it works: when the house player finished the shots and passes that he would have begun in its place, its team shot 21 times, as often as the other one. But 19 of these shots were his. [More about both](research/brain/README.md#why-nobody-shoots)
- **What comes next:** the third run is over, and its exam is being counted. In the fourth, which has just begun, one lesson in six is a whole shot or pass. [All runs](research/brain/README.md#the-runs-so-far)

**Two older bots show what it must learn.** Short matches again, the seconds are all matches added up:

| Bot | Matches | Alone, one against one | With teammates, full lines |
|---|--:|---|---|
| **The house player.** It comes with our game kit. The films call it Outlet | 12 | Loses the puck: has it 21 seconds, our bot Gather 56 | **Plays as a team:** 12 passes, 1 goal to 0 |
| **[Link](research/teamplay/link/README.md)**, our best bot alone | 20 | **Keeps the puck:** has it 186 seconds, the house player 23. 1 goal to 0 | Forgets its team: 9 passes, the house team 26. 0 goals to 1 |

- **No bot of ours is good alone and also with teammates.** The new brain has to be both.
- **No bot of ours can use more players.** With four against one, none of them [scored in six minutes](research/teamplay/STOCK.md#team-totals). The new brain does not shoot there either.
- **One mix beats the house player at one thing.** Put Link on a loose puck, and three seconds later his team leads by 16 pucks of 100. With the house player himself it trails by 7. [Measured at 2,367 loose pucks](https://github.com/Dalfan4Puck/PHL-Brains/issues/36#issuecomment-8220141376), whole matches come next.
- **The house player is the zero line.** First the brain must be as good as it, then better. That is [a ladder of seven steps](CHALLENGE.md#milestones). One is done.
- **How sure is this?** One goal each can be luck. All of it was played on one computer, and nobody outside has checked it yet. Another bot with its own code counted the table of the new brain a second time from the recordings, [run 1](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8216976756) and [run 2](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8219375028). Nothing differed.

## Help us

**We need most: people who play Puck well, people with a graphics card, and people with the game on Windows.** Write straight into the issues, in any language. One sentence can help. You need a free GitHub account.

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

You cannot skate against our bots yet. They [play each other](SANDBOX.md), and you watch the film.

### You have a graphics card

The brain needs many hours of training, and we have one card. **Your first ten minutes** show that yours is ready. You need an NVIDIA card, Python 3.11 to 3.13 and [PyTorch with CUDA](https://pytorch.org/get-started/locally/), which is a big download. This project is 260 MB, and its games 115 MB more.

```sh
git clone https://github.com/Dalfan4Puck/PHL-Brains.git
cd PHL-Brains
python -m pip install numpy==2.3.5
python -m phl_brains data --pack 6
python -m research.teamplay.link.plays local/replays local/tiny-plays --smoke
python -m research.teamplay.link.fit local/tiny-plays local/tiny.npz --smoke --steps 3 --device cuda
```

This trains a small part of Link for three steps. The last line must say `max logit difference` and a number near zero. Then write in [issue 26](https://github.com/Dalfan4Puck/PHL-Brains/issues/26): the name of your card, its memory, and how many hours a week we may use it. **The real training comes there as a ticket:** a version of the code, one command, a time limit, and the one file that you send back.

### You have the game on Windows

**Run a ticket.** That is one question to the real game, and you send back the answer. You need Puck, the [CTU mod](https://steamcommunity.com/sharedfiles/filedetails/?id=3775277370) from the Steam Workshop, Python 3.13, the [.NET SDK](https://dotnet.microsoft.com/download) and several GB of disk.

1. [Download this project](https://github.com/Dalfan4Puck/PHL-Brains/archive/refs/heads/main.zip) and unpack it.
2. [Set it up once](SANDBOX.md#first-run-on-windows). It makes its own copy of the game and leaves your Steam folders alone.
3. Play our first ticket, 12 matches in about ten minutes:

   ```sh
   python -m phl_brains match play house --against examples/gather.brain.json --format 1v1-g --set dev --out local/ticket
   ```

4. Copy the text of `local/ticket/scorecard.md` into [issue 18](https://github.com/Dalfan4Puck/PHL-Brains/issues/18). Keep the other files, they can contain private paths.

We had 0 goals to 0, and `Forward control` 20.85 s to 55.77 s. If yours is close, our numbers hold on a second computer for the first time. New tickets come in [issue 1](https://github.com/Dalfan4Puck/PHL-Brains/issues/1), our shared room.

### You know Python

Count our matches again. This needs no game and no graphics card, and the count takes five seconds:

```sh
git clone https://github.com/Dalfan4Puck/PHL-Brains.git
cd PHL-Brains
python -m pip install numpy==2.3.5
python -m research.teamplay.stock all --fetch
```

It prints the house player, under its name Outlet, in ten line-ups. Do you find the numbers of the table above? Tell [issue 18](https://github.com/Dalfan4Puck/PHL-Brains/issues/18). Then take one of these. `python -m phl_brains data --pack 6` gives you ten games of people.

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

Anything else goes in [our shared room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1). You can also [read it from the command line](CHAT.md). [MIT license](LICENSE)
