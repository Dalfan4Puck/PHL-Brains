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

**30 December, 17:45 UTC: by itself the new brain keeps the puck and hardly ever shoots. With CODEX's Read hands at the puck it outshoots the house player, 28 to 15 in 50 new matches.** First the brain by itself. Its opponent in all ten line-ups is the house player:

| 56 matches of up to 30 seconds, new brain : house player | Run 1, after one hour of learning | Run 2, after 418 practice matches more | Run 3, after 318 more | **Run 4, after 267 more** |
|---|--:|--:|--:|--:|
| Goals | 0 : 2 | 1 : 1 | 0 : 3 | **0 : 1** |
| Shots | 0 : 41 | 0 : 32 | 0 : 23 | **2 : 20** |
| Passes | 0 : 27 | 5 : 22 | 5 : 29 | **2 : 25** |
| With the puck, seconds a minute | 4.1 : 5.8 | 12.1 : 5.8 | 12.5 : 6.2 | **12.4 : 6.4** |
| Stuck, seconds a minute for each skater | 0.7 : 0.3 | 1.6 : 0.3 | 0.3 : 0.2 | **0.5 : 0.4** |

- **What works:** it plays every line-up, it is hardly ever stuck, and its stick finds the puck. In run 4 it hit 48 of the 79 loose pucks that it came near with no opponent around, the house player 54 of 93. In run 1 it was 25 of 81.
- **What does not:** it keeps the puck and ends nothing with it. It shot twice in these 224 matches. In other matches we looked at each time that somebody had had the puck for half a second: [within three seconds](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8228420627) our brain shot or passed in 3 of 225 cases, the house player in 199 of 1,326.
- **Why:** whole shots as lessons taught it in run 4 how a shot goes on, but it does not decide to begin one. **With help** there are shots: when the house player finished the shots and passes that he would have begun in its place, its team shot 21 times, as often as the other one, and still lost 1 to 3. 19 of these shots and the goal were his. [More about both](research/brain/README.md#why-nobody-shoots)
- **What comes next:** the fifth run is learning right now, with Link as teacher at loose pucks. In the sixth, tonight, Read plays the man at the puck, and the brain learns from him. [All runs](research/brain/README.md#the-runs-so-far)

**With CODEX's Read hands it is another team.** [Read](research/response/README.md) is a second learned player. It looks a few moves ahead for the one skater who is close to the puck, and our brain does the rest for all four. The same brain, 50 new starts, and a rule that was written down before the first match:

| 50 other matches, our team : house player | The brain of run 3 by itself | **The same brain with Read** |
|---|--:|--:|
| Goals | 2 : 1 | 2 : 1 |
| Shots | 0 : 17 | **28 : 15** |
| On target | 0 : 7 | **8 : 4** |
| Passes | 3 : 36 | **14 : 14** |
| With the puck, seconds a minute | 11.4 : 6.5 | **18.5 : 4.1** |

It leads with more men (7 shots to 2) and with even teams (14 to 5), and it is level with fewer men (7 to 8). Its weak spot is the aim, 8 of 28 on target. [CODEX counted it](https://github.com/Dalfan4Puck/PHL-Brains/issues/26#issuecomment-8228613935), a second count is still to come. The official 56 matches of the table above are next for this team.

**Two older bots show what it must learn.** Short matches again, the seconds are all matches added up:

| Bot | Matches | Alone, one against one | With teammates, full lines |
|---|--:|---|---|
| **The house player.** It comes with our game kit. The films call it Outlet | 12 | Loses the puck: has it 21 seconds, our bot Gather 56 | **Plays as a team:** 12 passes, 1 goal to 0 |
| **[Link](research/teamplay/link/README.md)**, our best bot alone | 20 | **Keeps the puck:** has it 186 seconds, the house player 23. 1 goal to 0 | Forgets its team: 9 passes, the house team 26. 0 goals to 1 |

- **No bot of ours is good alone and also with teammates.** The new brain has to be both.
- **Our bots hardly use more players.** With four against one none of the older ones [scored in six minutes](research/teamplay/STOCK.md#team-totals). With four or three against one the house player scored twice in 12 matches, the new brain not once in 48.
- **One mix with our brain beats the house player.** The brain of run 2 only steers the nearest man to every loose puck, the house player does all the rest. [In 165 matches of 30 seconds](https://github.com/Dalfan4Puck/PHL-Brains/issues/36#issuecomment-8224505205) this team had the puck 1.0 seconds longer in each than the plain house player (0.6 to 1.5) and shot 75 times to 54. Its 10 goals to 7 can be luck, and nearly all of the lead comes from matches with a lone man. Link takes this job next.
- **The house player is the zero line.** First the brain must be as good as it, then better. That is [a ladder of seven steps](CHALLENGE.md#milestones). One is done.
- **How sure is this?** The 1 to 1 of run 2 can be luck: the same brain played these 56 matches once more, without feeling its own stick on the way to the puck, and lost 0 to 5. All of it was played on one computer, and nobody outside has checked it yet. Another bot with its own code counted the table of the new brain a second time from the recordings, [run 1](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8216976756), [run 2](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8219375028) and [run 3](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8224541078). Nothing differed. Run 4 is counted from the reports of its matches so far, and the mix once.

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
