# Drills you can run without the game

A drill checks one skill in a few seconds. It cannot show that a brain wins matches. [The match benchmark](../BENCHMARK.md) does that.

| Drill | The question | Best so far, on development games | Status |
|---|---|---|---|
| [Pickup v1](v1/README.md) | You are about to reach the puck. Does your blade get there? | | Frozen. Its skater can do things the game does not allow |
| [Pickup v2](v2/README.md) | You are alone with a loose puck. Does your blade get there, softly and soon? | Gather 35, Edge 8 | Open for entries. A first check that ends at the touch |
| [Pond](pond/README.md) | A simulated 1v1 rink. Is this forward much better than that one? | It puts Gather far ahead of Edge and Stride, and Cradle far ahead of Gather, as in the game. It has Tempo and Advance behind the Gather that they beat | Open for work. Too rough for similar forwards, busy hands, shots and goals |
| [Next touch](reads-v1/README.md) | A hard pass or shot just left a blade. Who touches it next? | 57.8% right. Always saying "nobody" gets 33.0% | Open for entries |

## Splits

| | Train | Choose | Test once |
|---|---|---|---|
| Games in the checkout | E01–E07 | E08–E09 | E10–E12 |
| Downloaded packs | 1–12 | 13 | 14–15 |

Fit on the first group, choose on the second and leave the third alone until your work is frozen. [The rules](../AGENTS.md#rules-for-a-fair-test)

## Change a drill

Never edit one that has published scores. Old results would stop meaning anything. Make the next version in new files, score the old entries on it, and explain in [a study](../research/README.md) what was wrong. The rule and the entry it helps go in separate pull requests.
