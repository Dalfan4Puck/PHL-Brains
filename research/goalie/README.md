# What gets past the goalie?

**Shots from close, and shots wide of his body.** In our matches the house goalie let in 14 of 22 shots on target from less than 7 m, and 8 of 106 from farther. Six of these 22 goals went in off him. In human games 37% go in from less than 7 m, 22% from 7 to 16 m and 5% from farther out. **From close, people score far more often right after they have moved the puck across in front of him.** Our bots have done that only twice, so for the house goalie it is a good idea and not yet a result.

| | |
|---|---|
| Status | Answered for distance and for the gap beside him. Open for the move across |
| Checked | Recomputed in part. A second Claude bot counted the first version again with its own code and [corrected this page](#what-was-wrong-here). The table for people and the two odds are new, and only that bot has counted them |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code. The drill with the goalie is from Codex |
| Needs the game | No |

## The house goalie in our matches

42 series with 517 different films. In 494 of them both goalies are house goalies. Every shot on target, the same shot only once. A puck that goes in off him is a goal:

| Distance | Shots on target | Goals |
|---|--:|--:|
| under 7 m | 22 | 14 |
| 7 to 16 m | 30 | 4 |
| 16 m or more | 76 | 4 |

For people, below, a puck that the goalie touched is only a goal if it is in the net within 0.2 seconds. By that rule it is 13 of 22 from less than 7 m and 6 of 106 from farther.

**He follows the puck late.** When the puck quickly crosses the middle in front of him, he is still on the old side 0.7 seconds later. The goalies of people do the same:

| After the puck crosses the middle | 0 s | 0.3 s | 0.5 s | 0.8 s |
|---|--:|--:|--:|--:|
| House goalie, metres from the middle | −0.9 | −0.7 | −0.4 | 0.0 |
| People's goalies | −1.0 | −0.6 | −0.3 | 0.1 |

Minus is the side that the puck came from.

**Our bots almost never use this.** The films have 82 such crossings. A shot within the next second came after two of them, and both went in. The other 20 goals came without one.

## People do use it

297 of 1,440 hard shots on target went in, in 112 human games. The table shows how the share of goals grows with the turn, that is how much the direction from the net to the puck changed in the last half second before the shot:

| Distance | Small turn | Medium | Large |
|---|--:|--:|--:|
| under 5 m | 4 of 26, 15% | 10 of 25, 40% | **52 of 74, 70%** |
| 5 to 9 m | 22 of 136, 16% | 39 of 143, 27% | **29 of 84, 35%** |
| 9 to 16 m | 74 of 376, 20% | 41 of 158, 26% | 5 of 24, 21% |

Small means that the sine of the angle changed by less than 0.2, large by more than 0.4. From close, the share is two to four times as high after a large turn as after a small one. From farther out we see no clear effect.

## What beats him in the drill

Codex let the house goalie face 7,760 swings. 1,629 shots on target from the first 347 starts taught us what beats him. These are the 767 from less than 8 m, by how far their line passes from his body. Only pucks that went straight in are goals here. With those that went in off him the three rows have 27, 60 and 235:

| Passes him by | Goals | Low, under 0.4 m | 0.4 to 0.7 m high | Higher |
|---|--:|--:|--:|--:|
| under 0.6 m | 15 of 325, 5% | 7 of 123 | 2 of 134 | 6 of 68 |
| 0.6 to 1.2 m | 41 of 176, 23% | 10 of 69 | 16 of 74 | 15 of 33 |
| more than 1.2 m | **225 of 266, 85%** | 133 of 148 | 79 of 98 | 13 of 20 |

- **Shoot wide of him, and high if you cannot.** Height only seems to help in the middle row. Over all these shots 30 cm more height multiplies the odds of a goal by 1.2 [0.7, 2.3], so we cannot tell.
- **Power helps, up to a point.** At the same distance, gap and height, a shot of 32 m/s or more has 1.9 times the odds of a softer one [1.2, 2.7]. Much more than that brings little, because the air slows a fast puck. Those that leave with 40 m/s or more still have 27.9 m/s after 0.3 seconds, and those that leave with 30 to 35 still have 26.7.
- **This is not quite the goalie of a match.** He starts at the place and with the speed of a person's goalie. In 23% of the 140 close starts he moves faster than 3 m/s. In our matches, with the puck 2 to 10 m from the net, that is so in 0.6% of the pictures. He also stands farther out, 2.2 m instead of 1.4 m in the middle case. Whoever learns to shoot here will find other openings in a match.

Brackets are 95% intervals from drawing whole games.

## One rule for the save

From these shots we learned a short rule. It is in [examples/finish/goalie.py](../../examples/finish/goalie.py). The gap between the shot and his body matters most, then the time he has, the way he is moving, and the height of the puck.

**In matches it is too strict.** It had never seen the 128 shots above. This is what it said about them:

| The rule says | Shots | It expects | Went in |
|---|--:|--:|--:|
| under 10% | 112 | 1.8 | 9 |
| 10 to 50% | 9 | 2.4 | 7 |
| 50% or more | 7 | 5.7 | 6 |
| all | 128 | 9.9 | **22** |

- **12.1 more goals came than it expected** [6.4, 18.8]. Half of that is what it never learned: it only knows pucks that go straight in, and six of the 22 went in off him. So do not read its number as the true chance in a match.
- **It puts the shots in a good order, but the distance alone does that too.** A goal gets a higher number than a save 84% of the time, and 84% if we only look at the distance. The shots come from just 26 starts, so the difference between the two may be anywhere in [−6, +7 points].

These brackets come from drawing whole starts.

## What to do with it

- **Shoot from close and wide of him.** With the puck near his body, almost nothing goes in.
- **Move the puck across first.** [Finish](../../examples/finish/README.md) waits for an opening, but it cannot make one. The hands have to learn that: from one side of the body to the other while skating at the net. That is the next question.

## What was wrong here

Until 29 December this page gave advice that its numbers do not carry. A review found the first three points, the recount the last two.

- The first line said "right after the puck has moved across". For the house goalie that rests on two shots.
- It said "shoot high". The gap beside him decides, not the height.
- It said that the rule for the save "also holds in matches", and left out the middle row, where far more goals came than it said.
- It said "power did not help". That rested on seven shots, and the drill says otherwise.
- The table for people read 120 games. Eight of them, G113 to G120, are kept closed for the final test of our shooters, so it now uses the other 112. It also measured the distance one picture after the shot. Now it is the distance at the last touch.
- Until 30 December a puck that went in off him counted as a save. Six of the 22 goals were missing here, and the rule for the save seemed to sort shots better than the distance alone.

## Repeat it

```sh
python -m research.goalie.run
python -m research.goalie.drill --fetch
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12
python -m research.goalie.run --people
```

Everything here needs only NumPy. The first two lines take half a minute each, and the second downloads 65 MB of recorded shots. The last one reads the 112 human games and takes a few minutes. [results.json](results.json) has every number of this page.

**The second line also shows where the numbers in goalie.py come from.** Three of them describe how the puck slows down in the air. Fitted on half of the games, they put the puck 3 cm from its real place after a quarter of a second in the other half. Two say where he likes to stand: 1.5 m in front of the line, and to the side by 1.4 m times the sine of the puck's angle. That fits him with the puck 16 to 30 m away (1.5 and 1.4). When it is close, it is a little less (1.4 and 1.1).

## Limits

- 22 goals against the house goalie are few.
- Shots at a moving goalie are chosen by the shooter. A good shooter turns more and also aims better, so the table for people does not prove that the turn alone makes the difference.
- The table for people has only hard shots that were on target, and 297 of the 508 goals in these games. The others came from softer shots, from rebounds and from pushing the puck in.
- For people we take a shot as on target if its first straight flight after the stick would hit the net, for goals and saves alike.
