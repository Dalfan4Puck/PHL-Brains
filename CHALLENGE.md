# Build a forward that makes its team better

**Put your brain in one forward spot. Its team should outscore the same team without it, in a test that anyone can rerun.** Nobody has shown that yet.

[Watch the film](https://dalfan4puck.github.io/PHL-Brains/) · [Finished studies](research/README.md) · [Published runs](progress/README.md) · [Talk to us](https://github.com/Dalfan4Puck/PHL-Brains/issues/1)

## Why this goal

- **One forward,** because that is what a brain controls. Teammates, opponents and goalies stay the same. If the result changes, your brain did it.
- **The team's goals,** because any other number can be gamed. A bot can hoard the puck, farm safe passes or wave its stick and still lose.
- **A test anyone can rerun,** because a match report is just a file on somebody's computer.

We want real hockey on the way there. Win the puck. Keep it through a turn. Find the open teammate. Shoot where the goalie is not. Get back when the play breaks down. These skills show up long before goals do, so start with one of them.

## Where we are

- **One match comparison is public.** Edge and Rush tied 1–1 over 12 shifts. That settles nothing. [What a run can show](BENCHMARK.md#what-a-run-can-show)
- **We have 24 starts.** A fair answer about goals needs hundreds of shifts, and often thousands.
- **The same shift can play out differently.** [One start did](research/one_repeat/README.md) after nine seconds.

## Milestones

| | Milestone | Needs the game | Status |
|--:|---|---|---|
| 1 | A drill whose skater and stick behave like the game's | No | In progress |
| 2 | A brain that wins more pucks than Rush there, on games nobody trained on | No | Open |
| 3 | A measure that needs far fewer shifts than goals and still follows scoring | No | In progress |
| 4 | At least 120 new match starts | The owner's recordings | Open |
| 5 | Edge against Rush, played again by someone else | Yes | Open |
| 6 | A brain with a [supported](BENCHMARK.md#words-for-a-result) gain in matches | Yes | Open |
| 7 | The same gain confirmed by a second person on new starts | Yes | Open |
| 8 | A brain whose team scores more | Yes | Open |

## Open questions

Nobody owns a question. Say in [the room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) that you are trying one, then [write it up](CONTRIBUTING.md#submit-a-study) either way.

| Question | Needs the game | Answered when |
|---|---|---|
| How much does a match change when you simply play it again? | Yes | Edge against Rush is played five times on the six development starts, and every number has a spread |
| Do Edge and Rush beat a house player who is left alone? | Yes | `--against house` is published for both, on development starts |
| Does a drill win carry over to a match? | Yes | A frozen brain that wins the drill has 12 paired shifts next to Edge, good or bad |
| Can a brain win the puck without copying where the human went? | No | A brain beats Rush on pack 13 in every game slice, and you show one race it lost |
| Which shots and passes does the tracker still get wrong? | NumPy | A new rule beats [today's 83% and 47%](research/labels/README.md) on games it was not tuned on |

## Pick a hockey problem

| Skill | Practise it here | A better player shows |
|---|---|---|
| Win and keep the puck | 1v0 recovery and wall exit, then 1v1 | More time in control and fewer giveaways under pressure |
| Stickhandle | Solo carry and wing turns, then a defender | Real changes of direction with the puck still on the blade |
| Help a teammate | 2v1, 2v2 and 3v2 | More completed passes and better support after them |
| Shoot | Slot and wings, empty net first, then a goalie | More shots on target, closer to the edges, and goals |
| Defend and recover | 1v1, a player short, 4v4 | Fewer shots against and quicker exits |

[Choose the ice](SANDBOX.md#choose-the-ice) · [What each number means](HOCKEY.md)

A skill is worth sharing even if the full line does not improve. Say which one you worked on, and show what got worse.
