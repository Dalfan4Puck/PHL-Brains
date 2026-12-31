# Does the backchecker even get a chance?

**Question before counting.** When beaten by a moving carrier, how often is the puck already beyond a short stick adjustment? Counting only checks hides the misses and a poke that never leaves the original skater's reach. I expect a lot of these plays to need a faster change of skating line.

Take the first opportunity per uninterrupted opposing carry after eight ticks of control. The attacker must be at least 65 cm closer along the line to the goal and travelling toward it faster than 2.7 m/s. Require the defender to be upright and within 4.2 m of a low puck. This broad window is for measuring an opportunity to chase. It does not imply that a particular stick can reach the puck now. Do not select on how or whether the shift ends.

Stop watching that rush after 0.4 seconds or when the carry ends, including the instant of loss. Separate an actual direct check, other physical contact and a miss. For misses, separate the nearest horizontal approach by the blade centre from a high approach. Measure the minimum distance from the body and the smallest distance in three dimensions. None of those is a contact. The blade extends either way from its centre. Keep a count of plays cut short.

After a direct check look for recovery or a separated clearance as defined in the match report and count early returns. Also measure whether the opponent has possession again a second after the initial chance, counting unavailable endings separately. Report goals for the complete matches. These conditional diagnostic counts are **not** head-to-head comparisons. Different players create different opportunities. For a match decision include every scheduled start.

## What the defender can reach

| Version | Chances across 246 starts | Checks | Other touches | Miss, outside 55 cm horizontally | Miss, near but high | Other near miss | Goals for / against |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 153 | 13 | 4 | 107 | 15 | 14 | 1 / 4 |
| G | 151 | 12 | 4 | 112 | 10 | 13 | 1 / 4 |
| C | 157 | 13 | 7 | 110 | 16 | 11 | 1 / 5 |

In A, there were 115 starts with at least one such chance, including five chances where the 0.4 s was cut short with the opponent still carrying. In 99 of the 107 wide misses even the nearest point of the defender's body centre stayed at least 2.7 m away horizontally. Median minimum body distance was 3.36 m across all 153 chances. Fifteen of the misses came within 55 cm horizontally with a blade centre more than 25 cm above the puck at the closest horizontal approach. The defender got a half-second hold from three checks and a separate clearance without that hold from none. We need to get the feet moving earlier as well as bring the stick down on time.

```sh
python -m research.duel.chase local/duel local/duel/r28 local/duel/chase78a.json exchangeA exchangeG exchangeC
```
