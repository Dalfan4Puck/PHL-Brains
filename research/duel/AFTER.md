# Keep it after the steal

[How the turnovers are counted](TOGETHER.md) · [Rebuild the film](turnfilm.py)

A loss of recorded control can be three different plays. On the Q
schedule the Pursuit defender had a clean takeaway on 40 of 246
shifts against Evade. On the first such win in each shift both
skaters recognized the new owner within half a second in all 40 cases,
a median of 0.03 s after the gain. This is a high-confidence subset.
It does not tell us how well they read a contested puck.

The first hold lasted a full second on 14 shifts. On four the attacker
got it back inside a second. Three ended too early to tell and **19
had a gap without an opposing recovery during that second**. The
first break on these 19 was a blade gap of at least 88 cm in ten,
a touch over 0.30 s old in five and a touch by the other stick in
four. The defender got it back inside 0.30 s in eight of the 19.
Some of the others had less than a second left to watch.
Keep the existing conservative control clock for every comparison.

- **0104-blue.** Red has held it for 2.49 s. At 3.31 the touch clock
  expires but the blade is still 24 cm away. Red touches it on the
  forehand at 3.98.
- **0111-red.** Blue takes it on the backhand at 1.11. At 1.71 the puck
  is travelling 14.3 m/s against Blue's 8.1 m/s. The gap goes from 91 cm
  to 2.52 m in 0.30 s. Blue has to chase it.
- **0071-red.** Blue takes the puck on the backhand at 6.88. Red reaches
  around with the backhand at 7.50 and gets it back.
- **0106-red.** Blue skates past it. At 1.67 the puck falls behind the
  body with both sticks in reach. A speed bonus alone makes this worse.

## Prediction before the next fit

When the skater thinks it owns the puck, learn which small change will
leave the puck reachable and deny a quick return. Use the actual
randomized choices of both skaters from [sparring](SPAR.md).
Keep a puck close to the blade, moving with the skater and out of the
rival's reach. Distinguish an expired contact clock from a fast spill
and a steal. A loose puck with no recent contact is still loose.
Charge long pushes and no skating speed. Do not reward making extra taps.

Use updates 18 through 167 for fitting. Check on later decisions 168
through 207. They are different shifts on the same set of training games.
Use the logged choice probabilities and the [same correction](CONTRAST.md).
Require at least 250 supported recommendations, a positive estimate for
the original practice reward, and positive estimates for retention, moving
control and the actual possession margin. Try one action at a time,
including no change. No new sensors. Record the result even if the
player fails. Only if it passes, compare against Switch on the separate
practice games, 40 openings in both colours with each starting role.

**Main measure** on fresh ice is change in control margin across the two
roles. Also require no lower moving control, no loss of clean takeaways
and no extra goals against. Report actual coverage, gaps, reversals,
goals both ways, and shifts that disagreed before the change.

## Repeat the turnover analysis

Use the audited G and Q match folders and the matching comparison CSV.
The example follows all 40 shifts with a clean first recovery, beginning
with a control timeout, a spill, a short gap and a steal. The switch
estimates come from the actual observations in the recording.
The next-owner button can point to the same tick as a loss.

```sh
python -m research.duel.transition local/raw local/recount local/turns.json evadepress
python -m research.duel.spills local/raw local/turns.json local/gaps.json
python -m research.duel.film cache local/raw/exchangeQ local/filmQ --partial
python -m research.duel.turnfilm exchangeQ local/filmQ local/turns.json local/gaps.json local/after-the-steal.html --first 0104-blue 0111-red 0018-blue 0071-red 0106-red 0073-blue 0007-blue 0080-blue 0050-red
```

The [extra lesson](stay.py) uses a separate practice score. If a solitary
own contact aged out between 31 and 55 ticks earlier, allow partial
credit while the blade stays within 55 cm, speed differs by less than
3.5 m/s, puck height is below 28 cm and the rival blade is at least
28 cm farther away. A body touch, opponent touch or fall can stop that
credit. No change to the measured control or moving-control labels.
Train on the same actual [sparring tapes](SPAR.md) as the other
practice studies. Set the training folder's `record` flag as described
there before the first update you want to use. Keep those logs local.

```sh
python -m research.duel.stay cache local/duel/rally63 18 168 local/duel/stay18to168.npz
python -m research.duel.stay cache local/duel/rally63 168 208 local/duel/stay168to208.npz
python -m research.duel.stay train local/duel/rally63 local/duel/stay117.json local/duel/stay117.npz --fit local/duel/stay18to168.npz --check local/duel/stay168to208.npz --device cuda
```

## A check against PHL games

**Before counting.** The recovered puck sometimes runs several metres
ahead. I expect our players to hold the puck farther from the body than
a person in a comparable change of possession. Use the same replay
tracker on both sides. It sees positions, speeds and blade gaps. It
does not see contacts. Call these changes of possession, not confirmed
stick checks.

Take a change of teams after at least eight frames of opponent control.
The new player must take over within 15 frames, with the two skaters
within 4 m at the change and no other skater within 3 m of the puck
then. Count full and partial recoveries. Measure the mean horizontal
distance from puck to skater over the first 15 frames of complete
half-second recoveries. This is the main comparison. Also report fast
escapes, distance ahead of the body, lateral movement by the blade
and puck, blade speed and the next player in control. Compare with
people on the same game build, matched by skating speed and wall
distance, using the 41 development games. Report unavailable groups.
People have teammates. An early handoff need not be a failure.
Neither results nor source IDs are used to train a player.

## Check the direction

The first comparison placed the puck about 7 cm farther from the body
after a takeover in Q, but 71 cm farther in front. One speed and wall
group had only one matching human example. Check the forward distance
again on the groups with at least five people examples from at least
four different games and five bot examples. Drop each human game in
turn within those groups. Also show the absolute lateral offset, the
projection along actual skating velocity, facing relative to velocity,
and the separation of the puck from the opponent's stick. Does the
same difference remain? A greater forward distance need not imply that
the puck is more exposed.

## The supported comparison

Of 307 changes of team in 41 PHL games, 38 had at least half a
second of tracked control and 17 lasted a second. In Q there were
232 changes, 118 half-second holds and 68 at a second. People can
choose to pass. These rates have different opportunities.

Matching all 118 Q holds by speed and wall distance puts the puck
2.25 m from the body for the bots and 2.18 m for people, 1.84 and
1.14 m ahead respectively. The more stringent comparison keeps only
6–8 m/s and at least 3 m from the wall. This leaves 19 human holds
from 18 games and 42 bot holds in Q. The average speed is 7.29 and
7.25 m/s respectively.

| First half-second | PHL | Evade vs Pursuit | PHL if any one game is dropped |
| --- | ---: | ---: | ---: |
| Distance from body (m) | 2.23 | 2.52 | 2.18–2.29 |
| In front of body (m) | 1.74 | 2.12 | 1.68–1.81 |
| Along skating direction (m) | 1.68 | 2.12 | 1.61–1.73 |
| Absolute side distance (m) | 1.14 | 0.97 | 1.07–1.20 |
| Gap from opponent blade (m) | 2.96 | 1.69 | 2.84–3.05 |
| Lateral range of blade (m) | 0.66 | 1.21 | 0.56–0.70 |
| Speed of blade relative to body (m/s) | 3.19 | 3.43 | 2.98–3.32 |

The player makes bigger sideways sweeps yet holds it closer to the
middle. The same direction of the forward difference appears in G,
P and A. Those three also have enough examples near the boards in
that speed band. This does not establish that moving sideways is
better. To tell whether the gap already existed, measure gap at
the first frame and attribute subsequent changes to the skaters'
relative translation, the rival's blade relative to their body, our
turn and the puck relative to our body during that turn. Start with Q,
then check G, A and P. Same criteria and same groups as above.

```sh
python -m research.duel.distance local/arrays local/raw local/measure.json exchangeQ exchangeG exchangeA exchangeP
```

## Where that space comes from

Keep the same 19 human and 42 Q recoveries. Relative to the first
sample, gap gain is the mean distance over the next half-second minus
the initial distance. The initial sample is included. These are
changes in metres.

| Part of the gap | PHL | Evade vs Pursuit |
| --- | ---: | ---: |
| Already there at takeover | 1.534 | 0.901 |
| Relative motion of skaters | +0.888 | +0.598 |
| Turning with the original puck offset | +0.114 | +0.139 |
| Puck motion in the turning body frame | −0.047 | +0.144 |
| Rival blade motion relative to rival body | +0.475 | −0.087 |
| Mean gain since takeover | +1.431 | +0.794 |
| Gap at the last sample | 4.249 | 2.399 |

The difference in initial gap accounts for 0.63 m of the 1.27 m gap
difference. The largest remaining term is **the other blade**. The
opponent could be staying on the puck, reaching later or already
travelling past the play. A body-relative puck shift includes a free
glide as well as a deliberate move. No contribution establishes intent.
Dropping a single human game left the mean gain between 1.308 and
1.548 m. In G, A and P the rival blade term was also negative and
translation was smaller. Try a [different skating choice](PEEL.md)
when the checking blade stays close. Score control directly.

For any frame let x be puck position minus rival blade, and x0 its
first value. Project changes in each part onto (x + x0) divided by
the sum of the two lengths. Their sum is the exact difference of
lengths because the numerator of that sum is the difference of squares.
If both vectors vanish give each part zero. Use the recorded horizontal
facing to rotate the initial puck offset. The remainder includes
height changes. The code checks the identity on every hold.

## Testing the longer contact credit

The training extract had 38,813 eligible decisions, the later practice
extract 12,096. There was one missed shift in training. 1,878 seat
traces had no corresponding physics tape there. All later tapes
were available. Of 2,021 later recommendations 1,256 had support
for the comparison. Over the 30 source games, the corrected estimates
were +0.0357 for retention, +0.0277 for moving with control, +0.0019
for possession and **−0.0272 for the original objective**. Every
source-game interval included zero. Keep the earlier player. These
are estimates under recorded play. No new head entered a match.
