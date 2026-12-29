# What gets past the goalie?

**Shots from close, right after the puck has moved across. Hard shots from farther out hardly ever do.** In our matches the house goalie let in 12 of 22 shots on target from less than 7 m, and 4 of 106 from farther. People score with 35% from less than 7 m, and with 3% from 16 m or more.

| | |
|---|---|
| Status | Answered for the house goalie and for people. How to use it is open |
| Checked | Self-reported, with one command to repeat it |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code. The drill with the goalie is from Codex |
| Needs the game | No |

## The house goalie in our matches

42 series with 1,011 films of a house goalie. Every shot on target, the same shot only once:

| Distance | Shots on target | Goals |
|---|--:|--:|
| under 7 m | 22 | 12 |
| 7 to 16 m | 30 | 2 |
| 16 m or more | 76 | 2 |

**Power did not help.** From 7 to 16 m, seven shots had 30 m/s or more. None went in.

**He follows the puck late.** When the puck quickly crosses the middle in front of him, he is still on the old side 0.7 seconds later. The goalies of people do the same:

| After the puck crosses the middle | 0 s | 0.3 s | 0.5 s | 0.8 s |
|---|--:|--:|--:|--:|
| House goalie, metres from the middle | −0.9 | −0.7 | −0.4 | 0.0 |
| People's goalies | −1.0 | −0.6 | −0.3 | 0.2 |

Minus is the side that the puck came from.

**Our bots almost never use this.** The films have 82 such crossings. A shot within the next second came after two of them, and both went in.

## People do use it

317 of 1,533 shots on target went in, in 120 human games. The table shows how the share of goals grows with the turn, that is how much the direction from the net to the puck changed in the last half second before the shot:

| Distance | Small turn | Medium | Large |
|---|--:|--:|--:|
| under 5 m | 8 of 51, 16% | 22 of 57, 39% | **62 of 101, 61%** |
| 5 to 9 m | 38 of 187, 20% | 41 of 158, 26% | **28 of 66, 42%** |
| 9 to 16 m | 80 of 418, 19% | 25 of 112, 22% | 2 of 16 |

Small means that the sine of the angle changed by less than 0.2, large by more than 0.4. From close, a big turn doubles or triples the share. From farther out we see no clear effect.

## One rule for the save

Codex let the house goalie face 7,760 swings. From the 1,629 shots on target of the first 347 menus we learned a short rule for what beats him. It is in [examples/finish/goalie.py](../../examples/finish/goalie.py). The gap between the shot and his body matters, then the time he has, the way he is moving, and the height of the puck.

**It also holds in matches, which it had never seen.** For the 128 shots above, a goal gets a higher number than a save 91% of the time. Where the rule says 50% or more, 6 of 7 went in. Where it says less than 10%, it was 4 of 112. It is a little strict: it expected 10 goals and 16 came.

## What to do with it

- **Shoot high from within 8 m, within half a second of moving the puck across.** [Finish](../../examples/finish/README.md) already waits for such a moment. It cannot create one.
- **Teach the hands to create it.** The puck has to go from one side of the body to the other while skating at the net. That is the next question.

## Repeat it

```sh
python -m research.goalie.run
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12
python -m research.goalie.run --people
```

The first line needs NumPy and ten seconds. The last one reads the 120 human games and takes a few minutes. [results.json](results.json) has every number of this page.

## Limits

- 16 goals against the house goalie are few. The people and the drill point the same way, and together they are the evidence.
- Shots at a moving goalie are chosen by the shooter. A good shooter turns more and also aims better, so the table for people does not prove that the turn alone makes the difference.
- For people we take a shot as on target if its first straight flight after the stick would hit the net, for goals and saves alike.
