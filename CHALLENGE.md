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

We start with one skater and add people. Each step keeps what the last one won.

| | Milestone | Needs the game | Status |
|--:|---|---|---|
| 1 | Win more loose pucks than Edge in 1v1 | Yes | **Shown once.** [Gather](examples/GATHER.md), 18 starts from both sides. Nobody else has rerun it |
| 2 | Keep them. Lose far fewer pucks that nobody was taking | Yes | **Shown once.** [Cradle](research/cradle/README.md) had the puck 16 seconds a minute against Gather's 7, ahead on 16 of 18 starts it was not built on |
| 3 | Turn a carry into more shots on target, without losing control time | Yes | **The next big one.** Cradle has the puck twice as long and got 8 shots on target to Gather's 7. [Holding far shots](research/when_to_shoot/README.md#what-happened-in-the-game) was not enough. He also has to [carry the puck up the ice](research/up_ice/README.md) and [arrive where he sees the net](research/approach/README.md). With [learned hands and new feet](research/entries/README.md) he turns to the net and keeps the puck. [Drive](examples/drive/README.md), a learned shooter, has scored once in 12 shifts. He is rarely in a pose to use it. [Finish](examples/finish/README.md) sees the goalie and knows which moments are worth a shot. It has not played yet |
| 4 | Win loose pucks with teammates on the ice, 2v2 and 5v5 | Yes | **Shown once.** [Gather Lines](research/line_pickup/README.md) was first to 70% of its loose pucks on six starts of 2v2 and to 56% on 18 of 5v5. Edge had 38% and 41% |
| 5 | A practice rink without the game that ranks brains the way the game does | No | In progress. [The pond](benchmarks/pond/README.md) sees large gaps, not small ones |
| 6 | 120 new match starts | To play them | [List ready](research/more_starts/README.md). It still needs [a new runner version](research/more_starts/CUTTING.md#a-new-benchmark-version) |
| 7 | A [supported](BENCHMARK.md#words-for-a-result) gain in time in control over Edge, against Rush, in 5v5 | Yes | **Tried once, not shown.** Gather Lines [gained 0.7 points](research/line_pickup/README.md#what-happened-in-the-game) over 36 shifts (p = 0.89). [Cradle Lines](research/cradle_lines/README.md) had 9 points more than Edge on the six D starts. So had Gather Lines before, and it did not last |
| 8 | The same gain confirmed by a second person on new starts | Yes | Open |
| 9 | A forward whose team scores more | Yes | Open |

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
