# All our older bots, and their parts

These bots each learned one skill for one skater. **[One new brain](../research/brain/README.md) for every situation shall replace them.** Until then they are its teachers, its rivals and the ones to beat.

You can read, run and train everything here without the game. Most pages need only Python and NumPy. New matches need [the game](../SANDBOX.md).

## How good are they?

One against one with goalies, up to 30 seconds a match, always against **Gather**. In each pair of numbers the bot comes first, then Gather.

| Bot | Matches | Puck, seconds a minute | Shots | Goals |
|---|--:|--:|--:|--:|
| [The house player](../research/teamplay/STOCK.md), without any brain of ours | 12 | 3 – 9 | 1 – 9 | 0 – 0 |
| *Big: several networks, for research* | | | | |
| **[Flow](flow/README.md)**, three versions | 36 | **18 – 6** | **25 – 8** | 2 – 0 |
| [Drive](../research/drive/README.md) | 12 | 13 – 5 | 4 – 4 | 1 – 0 |
| *Small: one file, for a [league](../guide/league.md) that is not open yet* | | | | |
| **[Pocket 2](../research/pocket_ctu/README.md#pocket-2)** | 12 | 14 – 8 | 7 – 9 | 2 – 1 |
| [Cradle](../research/cradle/README.md) | 48 | 16 – 7 | 27 – 25 | 1 – 2 |

- **Link** is Flow plus a network that decides when the house player should pass. It played against the house player, not against Gather: [strong alone, weak with teammates](../research/teamplay/link/README.md).
- **How sure is this?** Not very. One goal can be luck. Almost 20 bots and versions have tried the same 12 matches, all on one computer.
- **Loose pucks:** Gather gets there first 83% of the time (104 of 126). Edge, a bot with four simple rules, does so 36% of the time (33 of 91), on the same 18 starts. [More](GATHER.md)
- **Alone against the goalie,** 468 attacks each: Drive scored 28 times, Finish 36 times. This is no proof yet, Finish had learned from 207 of these starts. [More](finish/README.md)
- **Full lines:** with Edge the team had 4 – 1 goals in 36 matches, with Gather Lines 3 – 1. So learning to win pucks did not help the team. [More](../research/line_pickup/README.md)

## Small bots

One text file each. It works in a match as it is.

| Bot | What it does | Read |
|---|---|---|
| [Gather](gather.brain.json) | Skates to loose pucks with a small network. The usual rival in one against one | [How it was built](GATHER.md) · [Train your own](retrieval/README.md) |
| [Cradle](cradle.brain.json) | Gather that keeps playing the puck once it has it | [Study](../research/cradle/README.md) |
| [Pocket 2](../research/pocket_two/alone-inside.brain.json) | Gather with a small network that keeps the puck through a turn | [How it was built](../research/pocket_two/README.md) · [Its matches](../research/pocket_ctu/README.md#pocket-2) |
| [Gather Lines](gather-lines.brain.json) · [Cradle Lines](cradle-lines.brain.json) | The same two for matches with teammates | [Gather Lines](../research/line_pickup/README.md) · [Cradle Lines](../research/cradle_lines/README.md) |
| [Route](route.brain.json) · [Bend](bend.brain.json) | Gather that finds its way around the net | [Route](ROUTE.md) · [Bend](BEND.md) |
| [Tempo](tempo.brain.json) | Gather that pulls the puck across its body | [Train the hands](hands/README.md) |
| [Patient](patient.brain.json) | Gather that holds shots from far out | [Study](../research/when_to_shoot/README.md) |
| [Advance](advance.brain.json) | Learned to skate with the puck | [Result](../progress/compare/advance-gather.md) |
| [Glide](glide.brain.json) · [Stride](stride.brain.json) | The steps before Gather | [Glide](GATHER.md) · [Stride](../progress/STRIDE.md) |

Edge and Rush are the two simple bots that we started with. They live in [starters](../phl_brains/starters).

## Big bots and parts of bots

Several networks each, too big for a small file. "Hands" move the stick, "feet" skate.

| Folder | Name | Part | What it does |
|---|---|---|---|
| [link](../research/teamplay/link/README.md) | Link | All | Flow alone. With teammates it lets the house player pass |
| [flow](flow/README.md) | Flow | Feet and hands | Plans its way and keeps the puck while it turns |
| [craft](craft/README.md) | Touch, Reach | Hands | Keep the puck through a hard turn |
| [drive](drive/README.md) | Drive | Shot | Chooses a swing and shoots while skating |
| [finish](finish/README.md) | Finish | Choice | Looks at the goalie, then chooses the swing and the moment |
| [snap](snap/README.md) | Snap | Shot | Shoots sooner and harder. That helps against an empty net, not yet against a goalie |
| [pulse](pulse/README.md) · [release](release/README.md) | Pulse, Film | Shot | The shooters before Drive |

## Data and tools

| | |
|---|---|
| [RINK](RINK.md) | 108 recorded matches, a hundred pictures a second |
| [BENCH](BENCH.md) | What the house players wanted to do: pass, shoot or skate |
| [stick](stick/README.md) | What the stick and the puck do between two decisions |
| [STRIKES](STRIKES.md) | 1,584 moments before a shot, each played with 16 swings |
| [HANDOFF](HANDOFF.md) | Put two bots on one skater, for practice |
| [tune_edge.py](tune_edge.py) · [train_gate.py](train_gate.py) | Write a small bot from Python |

**Make your own small bot.** [Change one number and see what it does](../guide/league.md#build-an-entry), without the game.
