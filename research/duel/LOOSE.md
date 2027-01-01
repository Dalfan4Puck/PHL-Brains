# Where are the loose seconds?

Switch against itself spends 40.72% of its recorded exchange time
without either skater in measured control. Both players can touch
the puck and still leave it loose. Anyone controlling a slow, flat
puck can get a short gap in the control clock between two moves.
A good shot or last-resort clear can also start a long loose interval.

**Before splitting the time.** My expectation is that extended races,
when both skaters' bodies are more than three metres from a low puck,
account for more of the loose time than missed opportunities within
three metres. Identify which phase is actually taking up the time,
on A, N, P and Q. These are development records only.

Use actual 100 Hz positions, both colours together, with no double
counting. Partition each loose tick by the first applicable condition.

1. The puck is at least 38 cm high.
2. The puck is within 1.4 m horizontally of either keeper.
3. An upright skater has the centre of the blade within 88 cm in
   three dimensions. Split out relative skating speeds of at least
   8 m/s, which prevent measured control even after a touch.
4. An upright skater is within 3 m horizontally with the stick
   outside that gap. Split by whether both bodies are nearby.
5. Neither upright skater is within that distance. Count this as the race.

Show separately the opening before anyone controls the puck, gaps
shorter than 0.30 s, and all longer gaps. Identify long gaps that
start with a direct interruption or soon after a recognized shot.
On runs of at least 0.20 s with just one upright skater within 3 m
of a low puck outside the crease area, use the first such run per
loose spell. How often does that skater get it first? How often
does the other skater? How many are cut short? A body nearby is
only an opportunity to investigate. Seeing the puck behind your
skates does not guarantee you can reach it.

## The long race dominates

The table gives seconds at the first applicable position, during
intervals with neither player in control. All 246 shifts in each leg.

| Leg | All loose | High | Near keeper | Fast pass by blade | Close blade | One near | Both near | Race |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 891.69 | 6.74 | 7.15 | 15.69 | 237.06 | 88.96 | 9.90 | 526.19 |
| N | 886.35 | 5.40 | 10.58 | 14.59 | 229.86 | 86.67 | 13.24 | 526.01 |
| P | 911.44 | 5.78 | 7.70 | 14.31 | 233.88 | 81.55 | 12.45 | 555.77 |
| Q | 923.84 | 3.52 | 11.03 | 15.82 | 235.99 | 88.08 | 11.20 | 558.20 |

On A, of 278 loose spells with an uninterrupted fifth of a second
with one nearby skater, 165 ended with that skater getting the puck,
85 with the other player and 28 at the end of the film. This includes
occasions when a stick was in close. A player who plays the puck
immediately will not appear in this selected group.

**Next question before review.** Is it mainly a miss with the puck
close, a deliberate clear, or a check that sends it past both bodies?
At the first race tick per gap, look back to the most recent physical
stick contact from 0.30 s before loss through the first race tick.
Count obstructions by a body or keeper separately. Compare the last
stick with the preceding owner, whether the rival was close, how long
control had lasted and whether a shot or a desperate check preceded
it. This description does not infer intent or assign blame.

## Where the races started

In A, 343.09 of the 526.19 race seconds had the same player on the
last stick impulse as on the preceding possession. Another 14.65 s
followed the opposing blade, 2.04 a clash and 0.68 an obstruction.
For 165.73 s, there was no impulse in the specified window. All of
those gaps began on expiry of the 30-tick clock. Extending the search
one tick to include the last contact that could support the previous
possession attributes those seconds to the previous owner. Keep the
original number separate.

Here are races following the previous owner's own impulse, without a
recognized shot or direct interruption in the window. For the last
columns require at least 2 m from the other blade, 6 m from either
goal at that contact and at least 0.25 s of control before the gap.
Add an expiry column using only impulses exactly 31 ticks before
the gap. All values in seconds except the spell count.

| Leg | Same | No shot or check | With space and control | Spells | Extra at expiry |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 343.09 | 317.26 | 153.95 | 109 | 93.65 |
| N | 337.43 | 307.46 | 151.88 | 99 | 90.11 |
| P | 365.27 | 334.09 | 167.44 | 113 | 105.03 |
| Q | 371.76 | 343.20 | 159.76 | 113 | 105.98 |

Of the 109 in A, 62 returned to the original skater, 29 went to
the rival and 18 ended without a recovery. Twenty followed control by
the rival in the second before the carry. The median time from touch to
loss was 0.22 s. At contact the puck moved at a median 9.4 m/s and
the skater at 7.6 m/s. Their median relative speed was 5.7 m/s,
but its signed component along the skater's forward axis was only
+0.4 m/s. A slower straight push alone could still lose a puck
travelling across the body. The [next lesson](STRIDE.md) tests this.

These counts assign all race samples in a gap by what preceded its
first race sample. A later deflection can change the play again.
A clear or a setup can be useful even outside the recorded events.
The labels above never enter a player.

```sh
python -m research.duel.loosecheck local/raw local/recount local/loose exchangeA exchangeN exchangeP exchangeQ
```
