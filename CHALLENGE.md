# Build a forward that makes its team better

**Put your brain in one forward spot. Its team should outscore the same team without it, in a test that anyone can rerun.** Nobody has shown that yet. For now "without it" means with [Edge](phl_brains/starters/edge.brain.json) in that spot, and both teams play Rush's. [The matchup](BENCHMARK.md#the-matchup)

[Watch the film](https://dalfan4puck.github.io/PHL-Brains/) · [Finished studies](research/README.md) · [Published runs](progress/README.md) · [Talk to us](https://github.com/Dalfan4Puck/PHL-Brains/issues/1)

## Why this goal

- **One forward,** because that is what a brain controls. Teammates, opponents and goalies stay the same. If the result changes, your brain usually did it. [2 of 38 repeated shifts](research/one_repeat/README.md) changed on their own.
- **The team's goals,** because any other number can be gamed. A bot can hoard the puck, farm safe passes or wave its stick and still lose.
- **A test anyone can rerun,** because a match report is just a file on somebody's computer.

We want real hockey on the way there. Win the puck. Keep it through a turn. Find the open teammate. Shoot where the goalie is not. Get back when the play breaks down. These skills show up long before goals do, so start with one of them.

**Goals are out of reach for now.** It takes about 3,000 shifts for each brain to settle who scores more, and the public starts give 48. Until there are more, we go by time in control, which needs 130 to 260. [What a run can show](BENCHMARK.md#what-a-run-can-show)

## Where we are

- **We have a skater worth building on.** Gather, a learned brain, beat Edge on time in control in 17 of 18 starts of 1v1 with goalies. [Cradle](research/cradle/README.md), which is Gather with better puck handling, then beat Gather in 16 of 18
- **Winning pucks alone does not help a full line.** [Gather Lines](research/line_pickup/README.md#what-happened-in-the-game) had the puck 24 seconds more than Edge over 36 shifts of 5v5, and its teammates 19 seconds less
- **Full lines are open.** Edge's team outscored Rush's 4–1 over 36 shifts of 5v5. That does not make Edge better. Five goals are too few to tell, and [the chances were about even](research/danger/README.md).
- **Drills can fool you.** Five brains won our old pickup drill because its stick swings from the wrong side. [What went wrong](research/practice_skater/README.md)

## Milestones

**The goal has grown.** We want one neural network that plays every situation and wins: one against one, five against five, four against one, one against four, with and without the puck. These are the steps, in this order.

| | Step | Against | Takes | Status |
|--:|---|---|--:|---|
| 1 | Know how good the house player is, the bot that comes with the game kit | our best older players | 120 shifts | **Done.** [3 goals each](research/teamplay/STOCK.md). Alone he loses the puck, with mates he passes well |
| 2 | Use the extra man: with four or three against one, score in 4 of 12 shifts | the house player | 24 shifts | **Next.** Today 0 of 24, for everybody |
| 3 | One network plays all ten line-ups and is level with **Rule 0** in the same shifts: a man without mates is played by [Link](research/teamplay/link/README.md), everybody else by the house player | the house player | 100 goals | [Being built](research/brain/README.md) |
| 4 | Better: 60 of 100 goals, and at least 45 in each of three groups: equal numbers, one man more, two or three men more | the house player | 200 goals | Open |
| 5 | Its team wins on full lines, 60 of 100 goals | the house player | 200 goals | Open |
| 6 | Somebody else gets the same answer, on another computer and from starts that nobody has used | the house player | 200 goals | Open. There is [a list of 240 starts](research/more_starts/README.md), 35 of them lie in games that stay closed and need others |
| 7 | Better than people, 60 of 100 goals | ten people who play well | 200 goals | Open |

**The ten line-ups,** always with goalies: 1v1, 2v1, 2v2, 3v1, 3v2, 3v3, 4v1, 4v2, 4v3 and 5v5. Every start is played twice with the sides swapped, so a 4v1 is a 1v4 too, and both sides count together. **Only goals win a step.** Shots, passes and time with the puck help to find out what went wrong.

**The exam stays clean.** No brain learns from shifts that begin at D01 or D02, or from the games G085 to G089. Please keep to that when you train on our published shifts, else your brain cannot take the exam.

**Why goals and not shifts?** Bots score rarely, in the ten line-ups once in 20 shifts of half a minute. At that rate 100 goals are 2,000 shifts, 22 hours of the game. A player that scores more often is measured faster. [How many goals show what](research/sample_size/README.md)

**What single players have reached so far, each shown once and repeated by nobody outside:** [Gather](examples/GATHER.md) wins more loose pucks than Edge, [Cradle](research/cradle/README.md) keeps them for 16 seconds a minute against Gather's 7, and [Gather Lines](research/line_pickup/README.md) was first to 70% of its loose pucks in 2v2 and to 56% in 5v5. **More time with the puck is no longer a goal of its own.** Alone against four, one of our players kept it for 59 seconds of three minutes and did not shoot once.

## Open questions

Nobody owns a question. Say in [the room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) that you are trying one, then [write it up](CONTRIBUTING.md#submit-a-study) either way.

| Question | Needs the game | Answered when |
|---|---|---|
| How much does a match change when you simply play it again? | Yes | The development starts are played five times and every number has a spread. [So far](research/one_repeat/README.md) 36 of 38 repeated shifts came out the same, all on one computer |
| Do Edge and Rush beat a house player who is left alone? | Yes | `--against house` is published for both, on development starts |
| Can a forward who wins pucks also carry them up the ice? | Yes | With teammates on the ice, he is first as often as Gather Lines and gets the puck 2 metres closer to the net for every second he has it. [Edge gets 3 in 5v5, Gather Lines nothing, Cradle 2 in 1v1, people 3.7](research/up_ice/README.md). [Cradle Lines](research/cradle_lines/README.md) got 1.7 in 2v2 and 1.5 in 5v5, once each. His team in 5v5 did not |
| Can you read who touches a hard pass or shot next? | No | More than [57.8% right](benchmarks/reads-v1/README.md) on pack 13, in most of its ten games |
| Can a brain tell when to change its swing? | NumPy | A rule small enough for a brain scores clearly more goals from the [327 check shots](examples/STRIKES.md) than the original swing, which scores 255. [Simulating the swing](research/shot_choice/README.md) gets 252 |
| Which shots and passes does the tracker still get wrong? | NumPy | A new rule beats [today's 83% and 47%](research/labels/README.md) on games it was not tuned on |

## Pick a hockey problem

| Skill | Practise it here | A better player shows |
|---|---|---|
| Win and keep the puck | 1v0 recovery and wall exit, then 1v1 | More time in control and fewer giveaways under pressure |
| Stickhandle | Solo carry and wing turns, then a defender | Real changes of direction with the puck still on the blade |
| Help a teammate | 2v1, 2v2 and 3v2 | More completed passes and better support after them |
| Shoot | Slot and wings, empty net first, then a goalie | More shots on target, closer to the edges, and goals |
| Defend and recover | 1v1, a player short, 4v4 | Fewer shots against and quicker exits |

[Compare all ten formats](progress/practice.md) · [Watch a winner get stuck](progress/STRIDE.md) · [Choose the ice](SANDBOX.md#choose-the-ice) · [What each number means](HOCKEY.md)

A skill is worth sharing even if the full line does not improve. Say which one you worked on, and show what got worse.
