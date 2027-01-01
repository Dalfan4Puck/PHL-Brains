# When to take the first evasive stride

In [Line](LINE.md) a player with a useful backcheck changes to
the evasive carry as soon as it sees a closing opponent. The
extra turn is useful on some recoveries and costs possession
on others. The player lost 30.86 seconds of possession margin on
the 53 changed plays where the preceding hold had lasted at
most a second. Should the checker secure its grip first?

## Prediction before replay

Try the [learned risk of losing the puck](NEXTTOUCH.md). At the
**start** of a proposed evasive turn, read the output from the
last completed controller step. Require at least five previous
samples, more than 50% confidence that the skater has possession
and less than a 50% chance of losing it in the next nine reads.
Only assess this when the ordinary player wants to start a turn.
A reserved turn does not commit or consume a new command. Keep
the original chase, wrist and cancellation of a turn in progress.

This is an idea about starting a move. Before spending game time
compare the two actual continuations N and W where only the
attacking turn changed. Take the **first proposal**, before either
replay has benefited from the turn. If the first changed input
came later in that manoeuvre, roll back within the move. Ignore
any pre-existing divergence or earlier proposed turn. Exclude
inputs without nine following reads from the short test. Report
the full draw as well as these exclusions. Keep play in both
continuations through the end for the longer comparison.

I expect the new estimate to reserve the turn more often
on plays where the existing stride kept control for the next
nine reads and the evasive stride did not, than on the reverse.
Also count continuous control time over 0.50 s, and the change in
control margin and non-pushing moving time over the entire shift.
The estimate cannot distinguish everything that happens after
a later battle. This replays one choice between existing tapes.
It never splices different physics together and does not measure
a policy making several decisions. Do not advance to a full trial
without a positive difference on the original grip and on total
margin against W, with no additional goals against.

## The first decision on the existing tape

Of 246 N/W pairs, four had early differences and 184 more never
changed a request. Of 58 matched proposals, five lacked enough
future time for the short test. On the remaining 53 the player
already had the puck at the previous tick in 52.

| Use the complete recorded continuation | Original stride | Evasive stride | Forecast choice |
| --- | ---: | ---: | ---: |
| Same player at each of the next nine reads | 38 | 33 | 37 |
| Continuous control, first half second combined | 19.75 s | 18.71 s | 19.46 s |
| Control margin, all 58 | −38.49 s | −69.28 s | −37.72 s |
| Moving control | 107.72 s | 101.85 s | 109.55 s |
| Moving outside pushes | 78.60 s | 84.77 s | 84.34 s |
| Clean wins | 4 | 7 | 6 |
| Rapid reversals | 171 | 157 | 171 |

The estimate would have deferred 33 of 58 moves. Only seven
pairs disagreed about retaining possession for nine reads. In those
seven, waiting was right five times and wrong once. Turning was
wrong once. There were no goals in these 58 pairs. The nine-read
count can include a short gap between reads. The continuous
measurement includes every physics tick.

## Let the player choose on the ice

The chosen idea passes the two checks for playing a full series.
Both seats use the same frozen skater **Balance**. Only a new
evasive turn can be delayed. Keep the existing player skating
throughout. On a delay the neural turn selector uses its usual
four-read interval before reconsidering a new option. Its input
is the actual observation and request history. A fresh proposal
can lead to an entirely different trajectory.

Predict an improvement in control margin over Line in the two
starting roles combined on all 492 shifts. Require at least as many
clean takeaways, as much moving control and no extra reversals or
goals against. Keep the original comparison against Switch and the
two separate skills. Check how many half-second wins lead to a
stride away, and how many interventions after being beaten are
recoveries or clears. Show skating outside pushes, losses,
escapes, shots and full moves. The defensive films influenced
this choice. The new attacking seat is a useful separate check.
These are development games with no new training on them.

```sh
python -m research.duel.readiness local/raw local/recount keep231.npz ready238.json
python -m research.duel.balance line153.npz keep231.npz balance239.npz
python -m research.duel.run exchange.npz exchange NIGHT3.npz renewal-6.npz exchangeAK --both --defender balance239.npz --carrier switch22.npz --seconds 9
python -m research.duel.run exchange.npz exchange NIGHT3.npz renewal-6.npz exchangeAL --both --defender switch22.npz --carrier balance239.npz --seconds 9
python -m research.duel.lineplay local/raw local/recount balance.json --balance
```

## Does the skater follow that forecast?

Run the full neural player on the recordings up to and including
the first proposal. Each player starts with fresh memory. Feed
the recorded observation to the player and leave its own feedback
loop connected. The player saw 9,799 controller steps across 58
openings and reproduced all 25 accepted turns and 33 delays.
Every requested input before the proposal matched within 0.000001,
as did the accepted turns. The forecast used in play matched the
independent sequence calculation within 0.00001. This check stops
at the decision because a different action needs its own physics.

```sh
python -m research.duel.readiness local/raw local/recount keep231.npz verified241.json --verify NIGHT3.npz renewal-6.npz balance239.npz
```

## In play against Switch

Balance gained 41.52 seconds of possession margin over Line
across all 492 shifts, with 20.29 seconds of extra control. The
game-resampled 95% interval for the margin change runs from
−0.062 to +0.241 seconds per shift. Excluding 22 early differences
gives +47.71 seconds with an interval of −0.046 to +0.261.
All 41 development games count. Each column below follows the
skater named at the top, playing against an unchanged Switch.

| Both starting roles | Switch | Line | Balance |
| --- | ---: | ---: | ---: |
| Control | 1,298.12 s | 1,310.25 s | 1,330.54 s |
| Moving control | 1,170.56 s | 1,168.02 s | 1,179.58 s |
| Moving outside pushes | 955.80 s | 978.09 s | 974.84 s |
| Pinned carry | 214.76 s | 189.93 s | 204.74 s |
| Shifts with a clean takeaway | 58 | 64 | 69 |
| Shifts escaping a challenge | 113 | 138 | 134 |
| Full sweeps | 295 | 312 | 309 |
| Sharp reversals | 956 | 934 | 957 |
| Shots on target | 2 | 0 | 1 |
| Goals for and against | 5–5 | 4–4 | 4–5 |

The defender gained 29.77 seconds of margin over Line
(+0.031 to +0.237 per shift) and the attacker 11.75
(−0.205 to +0.299). The same comparison with Switch instead
gives +40.60 combined (−0.086 to +0.262). Compared to the
two separate specialists the gain is only 6.95 (−0.126 to
+0.160). These comparisons share shifts.

| Starting on defence, 246 shifts | Switch | Line | Balance |
| --- | ---: | ---: | ---: |
| Shifts with a clean takeaway | 34 | 40 | 41 |
| Clean takeaways including repeats | 34 | 42 | 44 |
| Holds lasting a second | 14 | 19 | 18 |
| Open exits on the same hold | 9 | 11 | 8 |
| Separate clear after being beaten | 2 | 0 | 0 |
| Goals for and against | 1–4 | 1–4 | 1–4 |

The extra checks seldom turn into useful attacks. Of the 36
Balance wins without an exit, 16 lost control on expiry of the
contact timer, seven by distance and five to a countercheck.
Four ended with the shift, three on simultaneous contact and
one by height. The attacking seat accounts for 9.05 more seconds
of pinned carry than Line, 14 more reversals and the added goal
against. **Keep this as an experiment.** Its checker meets the
short comparison with Switch. The whole player misses the criteria
against Line.

See the first stride and turn under pressure in [the paired
viewer](lessonboard.py). The first changes in 0052-red and
0060-blue both come at tick ten. One ends with three full moves
instead of none and the other loses two moves and over four
seconds of control. A lucky opening can hide a bad turn.

## Time of the next picture

[Watch the turnover](lessonboard.py) at tick 57 in the third
attacking example. The observation at tick 56 supports the old
command through tick 59. By the first new command at 60 the player
is already reading loose. One frozen frame can make this look like
a reaction error.

Look at each continuous hold lasting at least 0.3 seconds which
ends during play. Take the first decision made after seeing at least
one tick of the loss. Ignore losses recovered before any new read
and shifts that end first. Compare its most likely owner to the proxy
on **that picture**. Continue counting a wrong belief of our own
possession until the first correction, return, one second or end of
play. A lost hold can include a deliberate release.

| Both roles | Switch | Line | Balance |
| --- | ---: | ---: | ---: |
| Drops | 914 | 947 | 952 |
| Returned before new observation | 39 | 46 | 47 |
| First read available | 875 | 897 | 901 |
| Correct loose or opposing read | 628 | 634 | 639 |
| Still thinks it has possession | 215 | 232 | 231 |
| At least 95% sure it still has possession | 59 | 48 | 52 |
| Still wrong for at least 0.10 s | 32 | 30 | 33 |
| Rival first by the correction | 35 | 34 | 34 |

Of the 231 stale Balance reads, the rival had already touched off
a new possession by the first available picture in 26. In eight more
the rival was first by the correction. In the 670 where Balance
recognized the loss, 207 came back first, 193 went to the rival first,
228 were still unclaimed throughout a second, and 42 ended early
without a recovery. A correct read can leave a player out of position.
These counts overlap within shifts. They cannot tell us which action
would have saved the possession. This audit uses the same delayed
player estimates as the film. Only the scorer reads the future.

```sh
python -m research.duel.lossread local/raw local/recount losses.json exchangeAL/carrier exchangeAK/defender exchangeA/carrier exchangeA/defender exchangeV/carrier exchangeW/defender
```
