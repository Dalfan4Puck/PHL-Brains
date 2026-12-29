# The players and their parts

[Who is best at what?](../README.md#the-players) · [What we tried and what came out](../research/README.md) · [What a player sees and does](../REFERENCE.md)

You can read, run and retrain everything here without the game. Most pages need only Python and NumPy. New matches need [the game](../SANDBOX.md).

## Small players

One text file each. It works in a match as it is.

| Player | What it does | Read |
|---|---|---|
| [Gather](gather.brain.json) | Skates to loose pucks with a small network. The usual opponent in one against one | [How it was built](GATHER.md) · [Train your own](retrieval/README.md) |
| [Cradle](cradle.brain.json) | Gather that keeps playing the puck once it has it | [Study](../research/cradle/README.md) |
| [Pocket 2](../research/pocket_two/alone-inside.brain.json) | Gather with a small network that keeps the puck through a turn | [How it was built](../research/pocket_two/README.md) · [Its matches](../research/pocket_ctu/README.md#pocket-2) |
| [Gather Lines](gather-lines.brain.json) · [Cradle Lines](cradle-lines.brain.json) | The same two for matches with teammates | [Gather Lines](../research/line_pickup/README.md) · [Cradle Lines](../research/cradle_lines/README.md) |
| [Route](route.brain.json) · [Bend](bend.brain.json) | Gather that finds its way around the net | [Route](ROUTE.md) · [Bend](BEND.md) |
| [Tempo](tempo.brain.json) | Gather that pulls the puck across its body | [Train the hands](hands/README.md) |
| [Patient](patient.brain.json) | Gather that holds shots from far out | [Study](../research/when_to_shoot/README.md) |
| [Advance](advance.brain.json) | Learned to skate with the puck | [Result](../progress/compare/advance-gather.md) |
| [Glide](glide.brain.json) · [Stride](stride.brain.json) | The steps before Gather | [Glide](GATHER.md) · [Stride](../progress/STRIDE.md) |

## Big players and parts of players

Several networks each, too big for a small file. "Hands" move the stick, "feet" skate.

| Folder | Name | Part | What it does |
|---|---|---|---|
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
| [stick](stick/README.md) | What the stick and the puck do between two decisions |
| [STRIKES](STRIKES.md) | 1,584 moments before a shot, each played with 16 swings |
| [HANDOFF](HANDOFF.md) | Put two players on one skater, for practice |
| [tune_edge.py](tune_edge.py) · [train_gate.py](train_gate.py) | Write a player from Python |
