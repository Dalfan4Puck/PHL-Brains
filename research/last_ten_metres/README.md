# What do people do in the last ten metres before the net that our bots do not, and which of it pays?

**They get there faster and shoot: 24% of their carries end in a shot, against 8% for our forwards in 1v1. The puck goes in when the goalie is off his line. From 0.75 metres on, 46% of the shots on target score, below that 16%.** People also move the blade from one side of the puck to the other three times as often as our bots. That goes neither with goals nor with keeping the puck.

| | |
|---|---|
| Status | Answered for people's games. No brain has learned from it yet |
| Checked | Self-reported |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with a Claude bot, in [issue 14](https://github.com/Dalfan4Puck/PHL-Brains/issues/14) |
| Needs the game | No |

![The way of the puck in the last second before 136 goals and before 136 saves, seen from above](goals.svg)

## Before the run

- **Main measure.** Goals per shot on target from inside ten metres, after half a second or more with the puck, for one spread more of the turn: how much the direction from the net to the puck changed in the last half second. At the same distance, angle, pressure and time with the puck. Packs 1 to 8 find, packs 9 to 11 check.
- **Prediction.** The goalie being late goes with goals more than anything the shooter does. Changing the side of the blade does not tell goals from saves.

**The main measure is not settled.** One spread more of turn went with +6.2 points [2.1, 10.3] in packs 1 to 8, but +2.6 [−2.4, 7.5] in packs 9 to 11. The prediction held.

## What we did

The same code reads people's games and our own recordings. It looks at every carry: somebody has the puck within ten metres of the net that he attacks. There are 2,343 of them in 110 human games. Our forwards have 191 in 22 series of 1v1 matches against the house, and 412 in the attack drills of G105 to G112, where no rival is on the ice.

"At the same place" means: compared with shots at the same distance, angle, distance of the rival and time with the puck. The intervals draw whole games for people and whole shifts for our matches.

```sh
python -m research.last_ten_metres.bots --fetch     # our own recordings, 530 MB
python -m research.last_ten_metres.run              # about six minutes
```

## Getting to a shot

| Within ten metres, with the puck | People | Our 1v1 matches | Flow in 1v1 | Our drills, no rival |
|---|--:|--:|--:|--:|
| Carries | 2,343 | 191 | 58 | 412 |
| End in a shot | **24%** [22, 26] | **8%** [4, 12] | 10% [3, 18] | 32% [30, 36] |
| A rival takes the puck | 18% [17, 20] | 37% [30, 43] | 38% [26, 50] | |
| Speed, m/s | 7.3 | 4.6 | 4.9 | 7.6 |
| Toward the net, m/s | 2.8 | 0.7 | 1.2 | 5.2 |
| The blade changes sides, times a second | 1.1 | 0.3 | 0.5 | 0.6 |

With a rival within three metres people still shoot in 17% of the carries [14, 20].

**Speed keeps the puck, a busy blade does not.** We compared 766 carries at the moment when the skater was 10, 8 or 6 metres out. Those who skated one spread faster (0.9 m/s) lost the puck less often, −5.1 points [−8.3, −2.0], and scored more often, +3.2 [1.0, 5.5]. More changes of the blade in the second before: −0.7 [−4.5, 3.0] for losses, −0.3 [−3.2, 2.6] for goals.

## What scores

Draw a line from the puck to the middle of the net. How far is the goalie from it when the puck leaves the stick?

| Goalie to that line | People's goalies | The house goalie in our drills |
|---|--:|--:|
| under 0.5 m | 64 of 415, 15% | 8 of 68, 12% |
| 0.5 to 0.75 m | 26 of 151, 17% | 7 of 28, 25% |
| 0.75 to 1 m | 34 of 105, 32% | 4 of 18, 22% |
| 1 to 1.5 m | 43 of 114, 38% | 15 of 28, 54% |
| 1.5 m or more | 80 of 121, 66% | 14 of 16, 88% |

Close shots have him off his line more often, but the step is there from both sides of 5.5 metres: 16% to 79% from closer, 15% to 46% from farther.

**What a shot is worth.** Take one goal and one save. How often does a small rule give the goal the higher chance? The rule never saw the game that it foresees, and 50% is guessing.

| The rule knows | People's goalies, 906 shots | House goalie, 158 shots |
|---|--:|--:|
| Distance and angle | 65% | 64% |
| and how far the goalie is off his line | 74% | 75% |
| and the speed of the shot | 77% | 82% |
| and where it goes | 81% | 86% |

**The puck gets him off his line when it crosses in front of the shooter.** Here is the puck across his body in the last half second.

| The puck | Shots | Goalie 0.75 m off | Goals per shot on target |
|---|--:|--:|--:|
| stays on its side | 164 | 13% | 16 of 103, 16% |
| goes one way | 370 | 31% | 67 of 273, 25% |
| goes there and back | 193 | 46% | 53 of 131, 40% |

At the same place there and back is worth +26 points for the goalie being off [17, 35] and +16 for goals [6, 27]. In packs 9 to 11 alone the goals are +4 [−9, 18], so the goals need more games.

## What players of Puck say

Players give advice in the [comments on Steam](https://steamcommunity.com/app/2994020/discussions/0/594012261956210530/), in the public [training mod](https://github.com/Derpedyea/puck-academy) and around the [league mod](https://github.com/PoncePuck/CompetitiveAdjustments). We wrote 15 pieces of it as rules about one shot, fixed the limits and only then counted. Points are goals per shot on target, at the same place.

| Before he scores he | Goals | Saves | Points | |
|---|--:|--:|--:|---|
| shoots high and past the goalie | 33% | 8% | +37 [29, 46] | holds |
| shoots 0.75 m or more past the goalie | 79% | 39% | +29 [24, 35] | holds |
| shoots high, 0.8 m or more | 43% | 27% | +17 [10, 24] | holds |
| shoots within half a second after the puck crossed the middle | 40% | 22% | +15 [8, 23] | holds |
| shoots low at the goalie | 3% | 10% | −25 [−30, −20] | bad idea |
| has a goalie with less than half a tank | 22% | 13% | +10 [3, 18] | leans |
| comes from behind the net | 11% | 17% | −11 [−19, −3] | leans |
| slides in the last second | 57% | 46% | +5 [−1, 11] | nothing |
| makes the goalie push twice | 45% | 36% | +5 [−1, 10] | nothing |
| turns the puck round twice | 27% | 24% | +2 [−5, 8] | nothing |
| has the puck in front, not beside him | 31% | 34% | −2 [−8, 5] | nothing |
| shoots at the far post | 40% | 44% | −2 [−7, 4] | nothing |
| shoots without a wind-up | 45% | 47% | −2 [−8, 4] | nothing |
| keeps the stick quiet | 57% | 62% | −2 [−8, 3] | nothing |
| pulls it to the middle from a sharp angle | 77% | 68% | −10 [−24, 4] | nothing |

"Holds" means that packs 1 to 8 and packs 9 to 11 both show it. I had guessed that the tank does not matter and that the pull to the middle does. Both guesses were wrong.

## For the one brain

- **Pay it for what happens, not for a busy stick.** A reward for changes of the blade would teach a habit that wins nothing.
- **The thing to see is how far the goalie is from the line between the puck and the net.** Shoot when it is 0.75 metres or more, high and past him. Move the puck across to get there. The house goalie falls for it too.
- **Arrive with speed.** Our forwards come slowly and hardly toward the net.

## One failure to look at

G075, shift 1, at 131 seconds. He is 4.5 metres out, the goalie lies 1.6 metres off his line after his fourth push, and the puck leaves with 30 m/s and passes 1.2 metres from the goalie's middle. It is a save. Even from 1.5 metres on, one shot in three is saved.

## Limits, and the next question

- **People chose when to do what.** Good players do these things more often and shoot better anyway. Nothing here says what happens to a bot that does the same.
- People's games are 5v5 and our matches 1v1. We have too few 2v2 and 5v5 shifts of our own with somebody near the net.
- Our 1v1 matches gave only 16 shots on target from here. What the house goalie does comes from 158 shots in the drills.
- We looked at 45 habits of the last second besides the 15 sayings. Five hold for goals per shot on target, and luck alone gives 0.03: the turn in the last 0.3 seconds, the speed of the shot, how far it goes past the goalie, how far he is off his line, and how late he is.
- 46 of the 293 goals from here were not on their way into the net when they left the stick. Somebody touched them. They are not in the shares.

**Next:** does a brain get the goalie off his line more often when it learns from goals alone, or does it need a reward for it on the way?

## What is here

| File | What it does |
|---|---|
| [shots.py](shots.py) | What counts as a shot, on target, a goal and a distance. Shared with the study of passes |
| [measure.py](measure.py) | One row for every shot, every carry and every spot, from the same code for people and bots |
| [sayings.py](sayings.py) | What players of Puck say about scoring, as facts about one shot |
| [worth.py](worth.py) | A small rule that foresees goals |
| [bots.py](bots.py) | Our own recordings in the shape of a full game |
| [draw.py](draw.py) | The picture |
