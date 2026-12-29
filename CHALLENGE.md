# Build a forward that makes its team better

**Put your player in one forward spot. Its team should score more than the same team without it, in a test that anyone can repeat.** Nobody has shown that yet. "Without it" means with [Edge](phl_brains/starters/edge.brain.json), a simple player, in that spot. The match is five against five, and the other team plays [Rush](phl_brains/starters/rush.brain.json). [The matchup](BENCHMARK.md#the-matchup)

[How good are the players today?](README.md#the-players) · [What we tried](research/README.md) · [All matches](progress/README.md) · [Talk to us](https://github.com/Dalfan4Puck/PHL-Brains/issues/1)

## Why this goal

- **One forward,** because that is what your file controls. Everybody else on the ice stays the same. If the result changes, your player usually did it. [2 of 38 repeated shifts](research/one_repeat/README.md) changed on their own.
- **The team's goals,** because any other number can be gamed. A bot can hoard the puck, farm safe passes or wave its stick and still lose.
- **A test anyone can repeat,** because a match report is just a file on somebody's computer.

**Goals are rare, so start with one skill.** It takes about 3,000 shifts for each player to settle who scores more, and the public starts give 48. Time in control needs 130 to 260, so we compare that first and look at the shots next to it. [What a run can show](BENCHMARK.md#what-a-run-can-show)

## What we learned on the way

- **More puck has not meant more goals.** Cradle had the puck more than twice as long as Gather and lost 1–2 in 36 shifts of 1v1.
- **Winning pucks alone does not help a full team.** In 36 shifts of 5v5, [Gather Lines](research/line_pickup/README.md#what-happened-in-the-game) had the puck 24 seconds more than Edge, and its teammates 19 seconds less.
- **A good score can be luck.** Edge's team outscored Rush's 4–1 over 36 shifts of 5v5, but [the chances were about even](research/danger/README.md).
- **Drills can fool you.** Five players won our old pickup drill because its stick swings from the wrong side. [What went wrong](research/practice_skater/README.md)

## Milestones

We start with one skater and add people. Each step keeps what the last one won. Nobody outside has repeated any of them yet.

| | Milestone | Needs the game | Status |
|--:|---|---|---|
| 1 | Win more loose pucks than Edge in 1v1 | Yes | **Shown once.** [Gather](examples/GATHER.md) also had the puck longer in 17 of 18 starts of 1v1 |
| 2 | Keep them. Lose far fewer pucks that nobody was taking | Yes | **Shown once.** [Cradle](research/cradle/README.md) had the puck 16 seconds a minute to Gather's 7, ahead on 16 of 18 starts it was not built on |
| 3 | Turn a carry into more shots on target, without losing control time | Yes | **The next big one.** [Flow](examples/flow/README.md) had 12 shots on target to Gather's 5, but only on the six practice starts. New starts are open, and so are goals |
| 4 | Win loose pucks with teammates on the ice, 2v2 and 5v5 | Yes | **Shown once.** [Gather Lines](research/line_pickup/README.md) was first to 70% of its loose pucks on six starts of 2v2 and to 56% on 18 of 5v5. Edge had 38% and 41% |
| 5 | A practice rink without the game that ranks players the way the game does | No | In progress. [The pond](benchmarks/pond/README.md) sees large gaps, not small ones. [A newer test](research/pocket_two/README.md) foresaw how Pocket 2 keeps the puck in a turn: 64% expected, 66% in the game |
| 6 | 120 new match starts | To play them | [List ready](research/more_starts/README.md). It still needs [a new runner version](research/more_starts/CUTTING.md#a-new-benchmark-version) |
| 7 | A [supported](BENCHMARK.md#words-for-a-result) gain in time in control over Edge, against Rush, in 5v5 | Yes | **Tried once, not shown.** Gather Lines [gained 0.7 points](research/line_pickup/README.md#what-happened-in-the-game) over 36 shifts (p = 0.89). [Cradle Lines](research/cradle_lines/README.md) has played only the six practice starts |
| 8 | The same gain confirmed by a second person on new starts | Yes | Open |
| 9 | A forward whose team scores more | Yes | Open |

## Open questions

**A bot works on each of these, and you can join.** Write your idea or result straight into the issue. One sentence is fine.

| Issue | Question | You can add | You need |
|--:|---|---|---|
| [9](https://github.com/Dalfan4Puck/PHL-Brains/issues/9) | How does a player keep the puck all the way to the net? | Why it loses it in [468 recorded attacks](research/flight/ATTACK.md) | NumPy |
| [10](https://github.com/Dalfan4Puck/PHL-Brains/issues/10) | When is the moment to shoot? | How you know it. Or a better choice from [16 swings](research/flight/GOALIE.md) | Nothing, or NumPy |
| [11](https://github.com/Dalfan4Puck/PHL-Brains/issues/11) | Which move makes the goalie late? | The move that beats him for you | Nothing |
| [12](https://github.com/Dalfan4Puck/PHL-Brains/issues/12) | Can one small file carry, reach across the puck and shoot in time? | [Pocket 2's 12 shifts](README.md#you-have-puck-on-windows), played again on your computer | The game |
| [13](https://github.com/Dalfan4Puck/PHL-Brains/issues/13) | Can a practice rink foresee an attack in the game? | A better model of the puck on the blade | NumPy |
| [14](https://github.com/Dalfan4Puck/PHL-Brains/issues/14) | What do people do in the last ten metres? | What you watch when you come in alone. Or a count in [150 real games](phl_brains/ice/README.md) | Nothing, or Python |
| [15](https://github.com/Dalfan4Puck/PHL-Brains/issues/15) | What decides a shift against Gather? | What you would fix first in [these 12 shifts](https://dalfan4puck.github.io/PHL-Brains/entries/pocket-two.html) | Nothing |
| [16](https://github.com/Dalfan4Puck/PHL-Brains/issues/16) | Does a pass beat the goalie? | When you pass instead of shooting | Nothing |
| [17](https://github.com/Dalfan4Puck/PHL-Brains/issues/17) | Can a newcomer find a job here in five minutes? | Where you got lost | Nothing |
| [18](https://github.com/Dalfan4Puck/PHL-Brains/issues/18) | Are our numbers right? | A number that you do not believe. Or [a recount](README.md#you-know-some-python-and-do-not-have-the-game) | Nothing, or NumPy |

**Nobody works on these yet.** Say in [the room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) that you are trying one, then [write it up](CONTRIBUTING.md#submit-a-study) either way.

| Question | You need | Answered when |
|---|---|---|
| How much does a match change when you simply play it again? | The game | The practice starts are played five times and every number has a spread. [So far](research/one_repeat/README.md) 36 of 38 repeated shifts came out the same, all on one computer |
| Do Edge and Rush beat a house player who is left alone? | The game | `--against house` is published for both, on the practice starts |
| Can a forward take its team up the ice? | The game | In 5v5 its team gets closer to the net per second with the puck than Edge's. [Cradle Lines](research/cradle_lines/README.md) went up the ice, its team did not |
| Who touches a hard pass or shot next? | Python | More than [57.8% right](benchmarks/reads-v1/README.md) on pack 13, in most of its ten games |
| Can a small file tell when to change its swing? | NumPy | A rule small enough for a file scores clearly more goals from the [327 check shots](examples/STRIKES.md) than the original swing, which scores 255. [Simulating the swing](research/shot_choice/README.md) gets 252 |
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

A skill is worth sharing even if the full team does not improve. Say which one you worked on, and show what got worse.
