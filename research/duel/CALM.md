# Save the quick reach for a playable puck

The starting defender in A made 684 sharp pitch or yaw reversals
in 246 shifts. **581 came from more than four metres away.** At
least 623 of the 684 had no blade contact over the next 0.30 s.
The starting carrier had 167 of 272 from that far out. Grading
all changes of direction as errors would also punish a stick save
or a quick transfer onto the backhand.

## Prediction before practice

Expect a neural estimate of reaching the puck to remove most
wasted reversals on the backcheck without taking away a useful
motion when an attacker is coming into range. Include cases where
neither player has control. Use the existing paired and two-way
practice recordings, usual learning games only, multiples of seven
for diagnostics only. Require a complete 42-tick future. Learn
three things from each decision.

* Will the skater touch the puck in the next 0.15 seconds?
* Will the skater touch it in the next 0.42 seconds?
* Is it already close or will it come into playing range within
  the next eight decisions, or will a touch happen in 0.42 seconds?

Keep separate estimates for closing fast and starting far away.
Predict from the skater's observations and previous frames. Include
the puck's velocity relative to the body and the delayed opponent.
Keep outcomes, true ownership, source and time out of the player.

Only ask for a change on an immediate reversal of the blade by
more than three degrees in each direction or opposing scroll
steps. If both readers see little chance to reach, slow just
that reversal. Keep all continuous swings, full turns, skating,
intentional changes of face and approaches intact. Reassess on
every request. On the diagnostic games require recall of at least
99% on touches within 0.15 s and 98% within 0.42 s while allowing
at least half of decisions beyond four metres to coast. Report
both misses and near decisions.

## Test on the ice

Change Switch as the initial defender only. Play the 246 paired
[exchanges](EXCHANGE.md), both colours in turn. Predict half as many
sharp reversals, including those made after winning the puck.
Report the actual number of distant reversals, scroll reversals,
full moves, moving possession, danger, shot placement and goals.
Require at least as many controlled takeaways, as many emergency
interventions when beaten, no extra goals conceded and no loss of
control margin. A calmer motion alone cannot earn a promotion.

## Practice result

With seed 813269 and 4,500 updates, the network fit 643,872
decisions. The five other games supplied 110,348 decisions
with a full future. Each row is one chance to make a decision.
One physical touch can appear in more than one window.

| Decisions | All | Low reach estimate | Touch within 0.15 s | Missed | Touch within 0.42 s | Missed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 110,348 | 56,720 | 25,095 | 1 | 33,532 | 28 |
| Over 4 m | 60,468 | 54,801 | 36 | 0 | 1,412 | 24 |
| Within 4 m | 49,880 | 1,919 | 25,059 | 1 | 32,120 | 4 |
| Closing faster than 6 m/s | 12,037 | 7,434 | 680 | 0 | 2,257 | 4 |
| Far and closing that fast | 9,908 | 7,434 | 31 | 0 | 891 | 4 |

In practice 78 of the 48,427 nearby or impending plays had
low estimates on all three outputs. A low estimate means all
three below 0.025. On the ice the original reader can also veto
a change when either of its near touch estimates reaches 0.15.
The four-metre line is used for reporting only. In the first
three recorded inputs examined the new player changed a movement
at 3.92, 10.42 and 7.56 m. Actual skater commands matched through
the last request before each change. Those were supplied views.
They do not show how a live opponent will respond.

```sh
python -m research.duel.calm train paired.npz duals.npz need170.json need170.npz --device cuda
python -m research.duel.calm equip switch22.npz need170.npz calm170.npz
python -m research.duel.run exchange.npz exchange NIGHT3.npz renewal-6.npz exchangeAC --both --defender calm170.npz --carrier switch22.npz --seconds 9
```

Measure actual blade movement as well as sharp input reversals.
Compare the closest pursuer 4–12 m from a carrier in real games
with each player at matched skating speeds and distances using
[the same 30 Hz method](pace.py). A miss in the table means a
low prediction on an actual touch opportunity. No motion was
changed during that measurement.

## Chasing a visibly loose puck

The previous comparison ([pace.py](pace.py)) looked at the
nearest skater pursuing someone in apparent control. In A, 537
of the starting defender's 684 sharp input reversals came while
neither player had measured control. Look separately at a skater
approaching an apparently free puck.

Use the closest skater to a puck below 50 cm, with no blade
within 1.6 m. Require skating speed above 3 through 13.5 m/s,
distance 4 to 12 m and at least 2 m/s skating towards it.
Exclude fallen players. Compare in the same distance and skating
speed bins as before. Both sides use blade positions in the
moving body frame at 30 Hz. A pass or shot can satisfy these
conditions. The PHL footage does not supply a contact oracle.

For the original defender in A, the 41 PHL games have 224,508
qualifying positions before matching. At the speeds and distances
of the 2,974 matched bot frames the human blade moves at
3.09 m/s on average. The bot moves at 1.09 m/s. The measured
roll changes in 5.46% of human frames and 18.33% of bot frames.
A change back on the very next sample happens in approximately
0.02% and 8.27% respectively. These are roll settings recorded in
the replay and host. They cannot tell us how far anyone moved a
mouse or scrolled. The same discrepancy was present on the
[other backchecks](SEPARATION.md).

```sh
python -m research.duel.pace local/arrays separated.json exchangeA exchangeN exchangeQ --current --seat defender --loose
```

## The complete backcheck

On the 246 starts, A uses the original defender and AC changes
only that skater. The first two rows count changes in its requested
stick angle, including its turns as puck carrier. Neither defender
had a measured shot on target.

| Measure | A | AC |
| --- | ---: | ---: |
| Sharp pitch or yaw reversals | 684 | 136 |
| Of these, beyond 4 m | 581 | 52 |
| Immediate roll reversals | 1,967 | 788 |
| Full moves | 91 | 93 |
| Clean takeaways | 34 | 31 |
| Broad last chances | 23 | 17 |
| Moving control | 383.08 s | 383.91 s |
| Moving outside long pushes | 297.81 s | 307.44 s |
| Own control minus opposing control | −402.58 s | −410.64 s |
| Danger allowed | 270.69 s | 273.44 s |
| Goals for and against | 1–4 | 0–5 |

No pair diverged early. Of 1,251 slowed requests, one had a
nearby touch soon after. A quieter blade still changes its approach
to a later contest. The defender missed the hockey criteria.

On the separate matching for loose pucks, measured blade speed
is 1.13 m/s against 3.13 in human play. Immediate changes back
in roll fall to 0.38% against 0.02% in human play. For pursuit
of a likely carrier the same AC measurements are 2.36 against
3.25 m/s and 0.21% against 0.01%. There is room for both a
more active reach and fewer sudden reversals. See the
[human wrist prediction](CURVE.md).

```sh
python -m research.duel.quietcheck local/raw local/recount quietAC.json --matchup quiet
```
