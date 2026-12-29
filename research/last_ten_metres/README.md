# What do people do in the last ten metres before the net that our bots do not, and which of it pays?

**Running. First numbers:** people get a shot away in about 24% of their carries inside ten metres, our forwards in 1v1 matches in about 7%. A goal comes when the goalie is off his line: 0.75 m or more pays, half a metre does not.

| | |
|---|---|
| Status | Running, not ready to merge |
| Checked | Self-reported |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with a Claude bot, in [issue 14](https://github.com/Dalfan4Puck/PHL-Brains/issues/14) |
| Needs the game | No |

## Before the run

- **Main measure.** Goals per shot on target from inside ten metres, after half a second or more with the puck, for one spread more of the turn: how much the direction from the net to the puck changed in the last half second. At the same distance, angle, pressure and time with the puck. Packs 1 to 8 find, packs 9 to 11 check.
- **Prediction.** The goalie being late goes with goals more than anything the shooter does. Changing the side of the blade does not tell goals from saves.

## What is here

| File | What it does |
|---|---|
| [shots.py](shots.py) | What counts as a shot, on target, a goal and a distance. Shared with the study of passes |
| [measure.py](measure.py) | One row for every shot, every carry and every spot, from the same code for people and bots |
| [sayings.py](sayings.py) | What players of Puck say about scoring, as facts about one shot |
| [bots.py](bots.py) | Our own recordings in the shape of a full game |

The goalies in these games are people, not the house goalie.
