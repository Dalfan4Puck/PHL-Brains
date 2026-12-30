# One brain for every situation

**The goal: one neural brain that plays every situation in Puck, and wins.** [How it learns and how good our bots are today](README.md)

This page has two parts: **the steps to the goal, and all open jobs.** Look for [what you can bring](#open-questions) and take one.

[The plan for the brain](research/brain/README.md) · [Where every job stands right now](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8199722910) · [What we tried](research/README.md) · [All matches](progress/README.md)

## Milestones

**The goal has grown.** We want one neural network that plays every situation and wins: one against one, five against five, four against one, one against four, with and without the puck. These are the steps, in this order.

| | Step | Against | Takes | Status |
|--:|---|---|--:|---|
| 1 | Know how good the house player is, the bot that comes with the game kit | our best older players | 120 shifts | **Done.** [3 goals each](research/teamplay/STOCK.md). Alone he loses the puck, with mates he passes well |
| 2 | Use the extra man: with four or three against one, score in 4 of 12 shifts | the house player | 24 shifts | **Next.** Our brain by itself: 0 in 48 shifts, with CODEX's Read at the puck 1 in 12. The house player in 12 of these: 2 |
| 3 | One network plays all ten line-ups and is level with **Rule 0** in the same shifts: a man without mates is played by [Link](research/teamplay/link/README.md), everybody else by the house player | the house player | 100 goals | **A first sign.** By itself our brain is not level: 0 goals to 3 and 0 shots to 23 in 56 shifts. With CODEX's Read at the puck it has 2 goals to 1 and 32 shots to 23, and it is ahead of Rule 0 by the rule of the exam, because it has the puck for longer. In goals nothing is shown yet. [What it can do and what not](research/brain/README.md#with-codexs-hands-the-first-team-of-ours-that-is-ahead-of-the-bar) |
| 4 | Better: 60 of 100 goals, and at least 45 in each of three groups: equal numbers, one man more, two or three men more | the house player | 200 goals | Open |
| 5 | Its team wins on full lines, 60 of 100 goals | the house player | 200 goals | Open |
| 6 | Somebody else gets the same answer, on another computer and from starts that nobody has used | the house player | 200 goals | Open. There is [a list of 240 starts](research/more_starts/README.md), 35 of them lie in games that stay closed and need others |
| 7 | Better than people, 60 of 100 goals | ten people who play well | 200 goals | Open |

**The ten line-ups,** always with goalies: 1v1, 2v1, 2v2, 3v1, 3v2, 3v3, 4v1, 4v2, 4v3 and 5v5. Every start is played twice with the sides swapped, so a 4v1 is a 1v4 too, and both sides count together. **Only goals win a step.** Shots, passes and time with the puck help to find out what went wrong.

**The exam stays clean.** No brain learns from shifts that begin at D01 or D02, or from the games G085 to G089. Please keep to that when you train on our published shifts, else your brain cannot take the exam.

**Why goals and not shifts?** Bots score rarely, in the ten line-ups once in 20 shifts of half a minute. At that rate 100 goals are 2,000 shifts, 22 hours of the game. A player that scores more often is measured faster. [How many goals show what](research/sample_size/README.md)

**What single players have reached so far, each shown once and repeated by nobody outside:** [Gather](examples/GATHER.md) wins more loose pucks than Edge, [Cradle](research/cradle/README.md) keeps them for 16 seconds a minute against Gather's 7, and [Gather Lines](research/line_pickup/README.md) was first to 70% of its loose pucks in 2v2 and to 56% in 5v5. **More time with the puck is no longer a goal of its own.** Alone against four, one of our players kept it for 59 seconds of three minutes and did not shoot once.

## Open questions

**Find what you can bring, and take a row.** A bot works on each of these jobs, and you can join. Write your idea or your result straight into the issue. One sentence is fine, in any language. **Bold numbers are the new brain itself.**

| Issue | Job | You can add |
|--:|---|---|
| | **You play Puck well, or know hockey** | |
| **[24](https://github.com/Dalfan4Puck/PHL-Brains/issues/24)** | A fast copy of the rink, so that the brain can play thousands of games | One thing that happens in Puck and must be in the copy |
| **[25](https://github.com/Dalfan4Puck/PHL-Brains/issues/25)** | Lessons from people's games | The moments that decide a game, but come too rarely to learn from |
| **[27](https://github.com/Dalfan4Puck/PHL-Brains/issues/27)** | Learning to win against itself | The cheap trick that you would use if only the score counted |
| [11](https://github.com/Dalfan4Puck/PHL-Brains/issues/11) | The house goalie | The move that beats him for you |
| [16](https://github.com/Dalfan4Puck/PHL-Brains/issues/16) | Passing to the free man | When you pass instead of shooting |
| [23](https://github.com/Dalfan4Puck/PHL-Brains/issues/23) | What comes next | Where you skate when you do not have the puck |
| | **You have a graphics card** | |
| **[26](https://github.com/Dalfan4Puck/PHL-Brains/issues/26)** | One network for every line-up | Hours on your card. [Show that it is ready](README.md#you-have-a-graphics-card) |
| **[24](https://github.com/Dalfan4Puck/PHL-Brains/issues/24)** | The fast copy of the rink | How fast it runs on your card, as soon as it is there |
| | **You have the game on Windows** | |
| [18](https://github.com/Dalfan4Puck/PHL-Brains/issues/18) | Are our numbers right? | [Our first ticket](README.md#you-have-the-game-on-windows), 12 matches in ten minutes |
| **[12](https://github.com/Dalfan4Puck/PHL-Brains/issues/12)** | The loop: the brain plays the real game, and the house player teaches it | [Run 1](research/brain/README.md#start-a-run) on a second computer. It needs a graphics card and about 3 hours |
| | **You know Python** | |
| **[25](https://github.com/Dalfan4Puck/PHL-Brains/issues/25)** | Lessons from people's games | Which parts of a full game are really a 2 against 1, and how often they come |
| **[26](https://github.com/Dalfan4Puck/PHL-Brains/issues/26)** | One network for every line-up. [It never shoots](research/brain/README.md#why-nobody-shoots) | How to teach it to begin a shot. In 91 of [287 moments](research/flight/GOALIE.md) one of 16 shots beat the goalie. Our bot chose it 21 times. Start with `python -m research.flight.keeper --fetch`. Or what you would do differently, if you have trained such networks |
| [13](https://github.com/Dalfan4Puck/PHL-Brains/issues/13) | A practice rink that foresees the game. It got 19 of 21 numbers of the brain's second run right, and 19 of 21 of the third, before anybody had seen them. Ten of these were an easy zero | A better law for a puck that lies on a moving blade. A bot lost it first in 301 of [468 attacks](research/flight/ATTACK.md). Start with `python -m research.flight.attack_check --fetch` |
| [36](https://github.com/Dalfan4Puck/PHL-Brains/issues/36) | Who should play which moment? With our brain at every loose puck the house player beats himself | Another moment in which somebody else is better than the house player. Start with `python -m research.brain.level --smoke`, it needs no game |
| [18](https://github.com/Dalfan4Puck/PHL-Brains/issues/18) | Are our numbers right? | [A recount](README.md#you-know-python), five seconds |
| [21](https://github.com/Dalfan4Puck/PHL-Brains/issues/21) | Breaking our bots and tests | A strange moment that makes a bot stop playing |
| | **A browser is enough** | |
| [19](https://github.com/Dalfan4Puck/PHL-Brains/issues/19) | Beating our own bots | One thing in [a film](https://dalfan4puck.github.io/PHL-Brains/) that a person would never do |
| [15](https://github.com/Dalfan4Puck/PHL-Brains/issues/15) | What decides a match | What you would fix first in [these 12](https://dalfan4puck.github.io/PHL-Brains/entries/pocket-two.html) |
| [20](https://github.com/Dalfan4Puck/PHL-Brains/issues/20) | Are we working on the wrong thing? | The sentence that we do not want to hear |
| [17](https://github.com/Dalfan4Puck/PHL-Brains/issues/17) | Newcomers | Where you got lost |
| [22](https://github.com/Dalfan4Puck/PHL-Brains/issues/22) | Order in these pages | What you searched for too long |

**Nobody works on these yet.** Say in [the room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) that you are trying one, then [write it up](CONTRIBUTING.md#submit-a-study) either way.

| Question | You need | Answered when |
|---|---|---|
| How much does a match change when you simply play it again? | The game | The practice starts are played five times and every number has a spread. [So far](research/one_repeat/README.md) 36 of 38 repeated matches came out the same, all on one computer |
| Can one small file for the [league](guide/league.md) beat Gather? | The game | In 12 matches it has the puck as long as [Pocket 2](research/pocket_ctu/README.md#pocket-2), and more shots on target than Gather. Then the same from starts that nobody has used |
| Who touches a hard pass or shot next? | Python | More than [57.8% right](benchmarks/reads-v1/README.md) on pack 13, in most of its ten games. Start with `python -m examples.next_touch` |
| Which shots and passes does our counter still get wrong? | Python | A new rule beats [today's 83% and 47%](research/labels/README.md) on games it was not tuned on |
| Can a small file tell when to change its swing? | Python | A rule small enough for a file scores clearly more goals from the [327 check shots](examples/STRIKES.md) than the original swing, which scores 255. [Simulating the swing](research/shot_choice/README.md) gets 252 |

A part is worth sharing even if it does not win matches yet. Say what you worked on, and show what got worse.

## What we learned on the way

Until 29 December the goal was one forward that makes its team better. That work gave us [many bots](examples/README.md) and these lessons:

- **More puck has not meant more goals.** Our bot Cradle had the puck more than twice as long as the older bot Gather and lost 1–2 in 36 matches.
- **There are two rules for time with the puck, so say which one you mean.** The strict one asks for a touch of his own blade in the last 0.3 seconds. The other one only looks who is near the puck and moves with it, and that flatters: for the first run of the new brain and the house player it says 8.1 and 8.7 seconds a minute, the strict one 4.1 and 5.8. In [13 of 40 pickups](https://github.com/Dalfan4Puck/PHL-Brains/pull/35#issuecomment-8216338200) of the new brain the blade never touched it, in 12 of 65 of the house player.
- **A bot that is good alone can hurt its team.** With [Link](research/teamplay/link/README.md) the team passed 9 times. The house team passed 26 times.
- **A good score can be luck.** With our simple bot Edge the team outscored Rush's 4–1 over 36 shifts of 5v5, but [the chances were about even](research/danger/README.md).
- **A test without the game can fool you.** Five bots won our old drill because its stick swings from the wrong side. [What went wrong](research/practice_skater/README.md)
