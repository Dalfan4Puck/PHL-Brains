# Can a skater actively move the puck away from a blade?

A carrier can get more room because the other player overskated the puck, because the carrier turned, or because the carrier pulled the puck across the body. A full forehand-to-backhand cycle also counts when the player has the entire rink open. These are different questions.

**Before inspecting this breakdown.** My expectation is that the player taught with human wrist movements will make more successful evasive hand movements when a checker closes. Measure qualifying moves per scheduled shift changing only the first carrier, including after a turnover. This is a secondary look at the same development games. Existing possession, stickhandling and goal measures stay unchanged.

Consider the first low-puck threat in each uninterrupted carry after the initial eight ticks. The checking blade is within 1.8 m horizontally and the gap closed by 30 cm over the last 15 ticks or is already below 1.15 m. The checking blade cannot be more than 60 cm off the ice. Keep the skater moving and upright in this exercise. Include a carry already under pressure after the first eight ticks. Do not select on the result.

Mark the horizontal line away from the other blade at that instant. A quarter-second later, where would our puck and blade have gone if they had remained fixed to our current stance? That gives the part due to our translation and body turn. The rest is the motion of the puck and blade relative to our body. Also measure how much of the separation came from the checker's own movement.

Count a hand escape when control is continuous, both the puck and the working blade move at least 24 cm farther along that original line than body motion would explain, and the actual separation from the check grows by at least 30 cm. Count a body escape separately if skating and turning move the puck at least 24 cm along the line with the same actual separation and control. A play can use both. Check the rival's touches, rushes from behind and direct takeaways, with incomplete endings separate. Record both teams' goals. A bounce or a forced animation can move the stick too, so the measurements describe the play without claiming intent.

## Did the extra moves actually beat the check?

The [blended wrist](RIVAL.md) did not produce more hand escapes. The carrier saw 439 pressure windows in A and 413 in M. There were 32 qualifying hand escapes on 29 starts in A and 31 on 30 in M. Body escapes went from 64 to 65. Both opened space 79 times. A play can count in both categories. Seven windows in A and eleven in M ended too early for a full reading. The skater retained continuous control over 245 windows in A and 222 in M. Goals went from 4–1 to 3–1.

With pressure coming from behind, the hand count went from five to ten. This is a small subgroup. The carrier held through 59 of 85 such windows in A and 56 of 88 in M. A clear-looking move can still leave the other stick close to the puck.

```sh
python -m research.duel.room local/raw local/recount local/room.json exchangeA exchangeM
```

## What changing the route did

Apply the same measure to the [Evade comparisons](EARLY.md). Neither skater has a new wrist. A different skating line changes which situation the original wrist sees.

| Carrier vs checker | Windows | Too short | Kept for 0.25 s | More room | With hand movement | Different shifts with hand movement | With movement of body | Hand movement while ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Switch vs Switch | 439 | 7 | 245 | 79 | 32 | 29 | 64 | 5 |
| P · Evade vs Switch | 423 | 10 | 245 | 84 | 39 | 35 | 68 | 13 |
| G · Switch vs Pursuit | 456 | 11 | 245 | 81 | 39 | 38 | 64 | 6 |
| Q · Evade vs Pursuit | 465 | 8 | 269 | 92 | 48 | 44 | 71 | 15 |

In 0011-blue Q at 2.24 s, the blade and puck moved 1.44 and 1.01 m farther along the original line away from the checker over the next 0.25 s, after accounting for the body's translation and turn. The gap grew by 3.93 m including movement by the checker. Counting all of it as hand skill would be misleading. While these samples show more room on a different route, the same check rarely happens twice. Goals in these four series were 4–1, 3–0, 4–1 and 6–0.

```sh
python -m research.duel.room local/raw local/recount local/room-evade.json exchangeA exchangeP exchangeG exchangeQ
```
