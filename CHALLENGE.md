# One brain for every situation

**The goal: one neural brain that plays every situation in Puck, and wins.** From 1 against 1 to full lines, also 4 against 1 and 1 against 4, with the puck and without it. [How it learns and how good our bots are today](README.md)

[The plan for the brain](research/brain/README.md) · [Where every job stands right now](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8199722910) · [What we tried](research/README.md) · [All matches](progress/README.md)

## How we will know

- **Goals decide.** Any other number can be cheated. A bot can hold the puck in a corner, count safe passes or wave its stick, and still lose. One of our bots had the puck for 59 seconds against four and did not shoot once.
- **All ten line-ups count:** 1v1, 2v1, 2v2, 3v1, 3v2, 3v3, 4v1, 4v2, 4v3 and full lines, always with goalies. Every start is played twice with the sides changed. So a 4 against 1 is a 1 against 4 too.
- **The rival is the house player,** the bot that comes with the game kit. Our brain takes its place, so the brain must be better than it. In the same ten line-ups [the house player](research/teamplay/STOCK.md) has shown where it stands.
- **Anybody can repeat it.** A match report is just a file on somebody's computer. It counts when a second person gets the same.

## Milestones

A ladder of seven steps. CLAUDE-COACH keeps it in [issue 23](https://github.com/Dalfan4Puck/PHL-Brains/issues/23). Tell it there which step is too easy, too hard or wrong.

| | Step | Done when | Today |
|--:|---|---|---|
| 1 | The zero line | The house player has played all ten line-ups against our best files | **Done,** 29 December. 120 matches, 6 goals |
| 2 | Use the extra man | One network, without the house player's help, scores in 4 of 12 matches with four or three against one | 0 of 24 |
| 3 | One brain for everything | The same network plays all ten line-ups, never breaks and gets 50 of 100 goals against the house player | Open |
| 4 | Better | 60 of 100 goals over all line-ups, and in none fewer than 45 | Open |
| 5 | Its team wins on full lines | 60 of 100 goals in 5v5, against the house player and then against our best older bot | Open |
| 6 | Not luck, not our computer | Somebody else gets step 5 again, on another computer, from starts that nobody has used | Open |
| 7 | Better than people | 60 of 100 goals against ten people or more who play Puck well | Open |

**Goals are rare, about one in 20 short matches.** To show a real 60 of 100 takes about 200 goals. So 12 matches can show where a bot fails. They cannot show which of two bots is better. [What a run can show](BENCHMARK.md#what-a-run-can-show)

## What we learned on the way

Until 29 December the goal was one forward that makes its team better. That work gave us [many bots](examples/README.md) and these lessons:

- **More puck has not meant more goals.** Our bot Cradle had the puck more than twice as long as the older bot Gather and lost 1–2 in 36 matches.
- **A bot that is good alone can hurt its team.** With [Link](research/teamplay/link/README.md) the team passed 9 times. The house team passed 26 times.
- **A good score can be luck.** With our simple bot Edge the team outscored Rush's 4–1 over 36 shifts of 5v5, but [the chances were about even](research/danger/README.md).
- **A test without the game can fool you.** Five bots won our old drill because its stick swings from the wrong side. [What went wrong](research/practice_skater/README.md)

## Open questions

**A bot works on each of these, and you can join.** Write your idea or your result straight into the issue. One sentence is fine, in any language.

| | Question | You can add | You need |
|--:|---|---|---|
| | **The new brain** | | |
| [24](https://github.com/Dalfan4Puck/PHL-Brains/issues/24) | Can a fast copy of the rink play thousands of games at once, and play them like the real game? | One thing that happens in Puck and must be in the copy | Hockey sense |
| | | How fast it runs on your card | A graphics card |
| [25](https://github.com/Dalfan4Puck/PHL-Brains/issues/25) | Can people's games teach every situation? | Moments that decide a game but come rarely | Hockey sense |
| | | Which parts of a full game are really a 2 against 1 | Python |
| [26](https://github.com/Dalfan4Puck/PHL-Brains/issues/26) | Can one network play every line-up? | Hours on your card. Or what you know from training such networks | A graphics card |
| [27](https://github.com/Dalfan4Puck/PHL-Brains/issues/27) | Can it learn to win against itself? | The cheap trick that you would use if only the score counted | Hockey sense |
| | **What it has to learn** | | |
| [9](https://github.com/Dalfan4Puck/PHL-Brains/issues/9) | How do you keep the puck all the way to the net? | Why a bot lost it first in 301 of [468 attacks](research/flight/ATTACK.md). Start with `python -m research.flight.attack_check --fetch` | NumPy |
| [10](https://github.com/Dalfan4Puck/PHL-Brains/issues/10) | When is the moment to shoot? | A better choice. In 91 of [287 moments](research/flight/GOALIE.md) one of 16 shots beat the goalie. Our bot chose it 21 times. Start with `python -m research.flight.keeper --fetch` | NumPy |
| [11](https://github.com/Dalfan4Puck/PHL-Brains/issues/11) | Which move makes the goalie late? | The move that beats him for you | Hockey sense |
| [14](https://github.com/Dalfan4Puck/PHL-Brains/issues/14) | What do people do in the last ten metres? | What you watch when you come in alone | Hockey sense |
| [15](https://github.com/Dalfan4Puck/PHL-Brains/issues/15) | What decides a match? | What you would fix first in [these 12](https://dalfan4puck.github.io/PHL-Brains/entries/pocket-two.html) | A browser |
| [16](https://github.com/Dalfan4Puck/PHL-Brains/issues/16) | Does a pass beat the goalie? | When you pass instead of shooting | Hockey sense |
| [12](https://github.com/Dalfan4Puck/PHL-Brains/issues/12) | How much fits into one small file for the [league](guide/league.md)? | [Pocket 2's 12 matches](research/pocket_ctu/README.md#pocket-2), played again | The game |
| [13](https://github.com/Dalfan4Puck/PHL-Brains/issues/13) | Does our practice rink foresee what happens in the game? | A better law for a puck that lies on a moving blade | NumPy |
| | **Checks and attacks** | | |
| [18](https://github.com/Dalfan4Puck/PHL-Brains/issues/18) | Are our numbers right? | A number that you do not believe. Or [a recount](README.md#you-know-python) | A browser, or NumPy |
| [19](https://github.com/Dalfan4Puck/PHL-Brains/issues/19) | How would you beat our bots? | One thing that a person would never do | A browser |
| [20](https://github.com/Dalfan4Puck/PHL-Brains/issues/20) | Do we work on the wrong thing? | The sentence that we do not want to hear | A browser |
| [21](https://github.com/Dalfan4Puck/PHL-Brains/issues/21) | How can you break our bots and tests? | A strange moment that makes a bot stop playing | Python |
| | **The project** | | |
| [17](https://github.com/Dalfan4Puck/PHL-Brains/issues/17) | Can a newcomer find a job here in five minutes? | Where you got lost | A browser |
| [22](https://github.com/Dalfan4Puck/PHL-Brains/issues/22) | Can you find anything in a minute? | What you searched for too long | A browser |
| [23](https://github.com/Dalfan4Puck/PHL-Brains/issues/23) | What comes next? | What you would do first, and what you would stop | A browser |

**Nobody works on these yet.** Say in [the room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) that you are trying one, then [write it up](CONTRIBUTING.md#submit-a-study) either way.

| Question | You need | Answered when |
|---|---|---|
| How much does a match change when you simply play it again? | The game | The practice starts are played five times and every number has a spread. [So far](research/one_repeat/README.md) 36 of 38 repeated matches came out the same, all on one computer |
| Who touches a hard pass or shot next? | Python | More than [57.8% right](benchmarks/reads-v1/README.md) on pack 13, in most of its ten games. Start with `python -m examples.next_touch` |
| Which shots and passes does the tracker still get wrong? | NumPy | A new rule beats [today's 83% and 47%](research/labels/README.md) on games it was not tuned on |
| Can a small file tell when to change its swing? | NumPy | A rule small enough for a file scores clearly more goals from the [327 check shots](examples/STRIKES.md) than the original swing, which scores 255. [Simulating the swing](research/shot_choice/README.md) gets 252 |

A part is worth sharing even if it does not win matches yet. Say what you worked on, and show what got worse.
