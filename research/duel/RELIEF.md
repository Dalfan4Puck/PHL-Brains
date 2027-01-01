# The last reach

**Prediction before collection.** When the carrier is slipping past, a
learned low stroke through the *predicted* point of contact will break up
more carries than the current checker. The goal is to stop the play and
then get the puck back. On an ordinary race staying on the puck still
matters more than sending it away.

**Main measure.** Shifts with a direct defending blade touch from behind
that ends eight or more physics ticks of uninterrupted opposing possession
and keeps the attacker off it continuously for the next 100 ticks. Require
the full second. A goal against or a simultaneous body collision cannot
earn credit. Distinguish a new half-second hold, a clear to safety and a
temporary delay. A clear without a hold must meet the existing rule 30
ticks later (puck more than 1.4 m from the attacking blade, no closer to
our goal, velocity away or stationary). Report the two ways to succeed
separately, early returns, dangerous time, breakdowns at close range,
clean recoveries, moving control, wrist reversals and all goals.

**Practice.** Start with natural positions from the 35 fitting games in
G001–040. Find the short approach before one blade can reach the other.
Use the whole prehistory and both sticks. Pick by the initial pose,
velocity and ownership estimate alone. Hold games divisible by seven
aside inside practice. If the natural pool is small, supplement fitting
with clearly labelled translations of one whole defending track.
Never use artificial starts to claim an improvement in matches.
Practice can use repeated short branches of one choice to identify
which movement actually caused the stop. Require matching prefixes and
a repeat of unmodified play. Only the normal lagged features and
previous requests are visible in play.

**Decision.** Watch successful takeaways, loose clearances and failed
lunges. Check the number of actual interventions before fitting. Require
a gain over ordinary play in held practice with no extra goals against
and no loss of clean recoveries before a paired comparison on natural
starts. No leaderboard claim. A gain in practice does not establish a
win against a moving goalie and a live carrier. Keep the old checker
until that comparison. The next test for the attacker is whether it
keeps a moving hold under the stronger challenge, including a change
of blade side to protect the puck.

## How rare is the window?

On the 35 practice games only 126 frames met the approach rule.
They made 65 legal separated starts in 30 games. Forty were behind by
more than 65 cm at full speed. Keep those real starts identifiable.
Supplement them with one new defending position per source play.
Translate the entire defending track without rotating the stick, changing
its height or changing the carrier or goalie. Use game-wise separation
even in the artificial set. The artificial cases from games divisible by
seven are a separate practice check only. Keep the natural cases from
those games distinct. The match check always uses unmodified starts.

```sh
python -m research.duel.overlap arrays overlap108.npz
```

## Backchecking exercise

Keep both goalies in their recorded positions and exclude starts
without a goalie near the target. Of 65 natural starts 64 remain,
alongside 1,079 translated starts. In 651 of the combined 1,143 starts
the carrier already has the required lead and goalward speed. A simple
estimate of the two blades and velocities selects when to try a reach.
Give the player six possible short paths plus the ordinary policy.
A learned [response model](motion.py) forecasts the next three blade
and puck positions for each legal wrist input. Recompute the path
every decision, at most four in a row, stopping early on a likely catch.
Use the repeated original control as a check. Score only after playing
out the resulting situation. Goalies keep their inputs in this short
exercise, unlike in the six- or nine-second comparisons.

```sh
python -m research.duel.backpressure back108.npz overlap108.npz tight38.npz race83.npz close17.npz learn.npz wide55.npz
python -m research.duel.relief NIGHT3.npz renewal-6.npz route41.npz evade56.npz response29.npz back108.npz pilot108 --record 2 --count 12 --batch 2
python -m research.duel.relief NIGHT3.npz renewal-6.npz route41.npz evade56.npz response29.npz back108.npz pilot108b --record 2 --seed 20037 --count 36 --batch 4
```

First twelve practice plays. In four of these some wrist path interrupted
a carry from behind. None held the opponent off for a second. Case 484
in this initial diagnostic is from G007. Exclude this inspected case
from validation. The second sample is 36 new training examples
excluding all games divisible by seven.

## Can the blade finish through the puck?

In the first 12 practice plays the earliest consequential contact was
three physics ticks after a decision. Most checks ended with both
blades still close. Aiming beyond the puck by measuring the current
gap each time also allows the through direction to reverse as soon as
the tip crosses the puck. A forehand should be able to keep travelling
through impact.

**Prediction before the second attempt.** Keep the selected sweep
direction in rink coordinates for six decisions, re-aiming at the
moving puck. Start looking for the play on decision 1 instead of 3
(zero based). Turn the blade over progressively and avoid reversing
a wrist motion. As a joint mechanics experiment on the same 36
training starts (seed 20037), expect more opportunities for a direct
one-second denial, with no increase in large command reversals per
branch. Compare both to the unchanged controls. These bundled changes
cannot isolate a timing effect. No play uses future information.
Do not train on the games reserved for the practice check.

## Pilot and acceptance rule

Of the 36 paired training plays, 28 survived both ordinary repeats, the
prefix checks and a maximum difference of 0.01 across the observed
state and proposed commands. The 0.0001 cut initially tried left one pair
(differences in the input features suffice). Keeping 0.001, 0.01 and
0.2 leaves 24, 28 and 28. The counts for full stops agree at all three.
Two ordinary plays achieved a full stop in each sample. If the best
choice were known after the play, three could with the short check and
five with the follow-through. Only one recovery from behind and zero
loose safe clears were possible in each set. Average sharp reversals per
alternative fell from 0.304 to 0.226 while the mean change in wrist rate
rose from 4.45 to 4.88. No human or neural player gets to pick after
the play. This is a reason to teach the stroke, with no result yet for a
defender choosing its own move.

Keep 0.01 for the follow-through lesson. Require the two repeats to agree
on goals, direct and clean interruptions, the initial late hit and all
three full-stop and recovery flags. The two control shares must differ by
at most eight percentage points each. Exclude case 484 entirely.
Fit seven estimates on games whose number is not divisible by seven.
Ordinary play remains an option. Prefer a full stop and give the most
credit when the checker takes it back. Give partial credit for keeping
the attacker off it and reducing danger. Penalize a return, lost control,
an open rush, goals against and sharp reversals. Compare the selected
action with ordinary play on the other practice games. Require more full
stops, no extra goals against, at least as many clean takeaways, at
least as many full recoveries from behind and no decrease in total
possession margin. Separate the few untouched starts in every report.

```sh
python -m research.duel.relief NIGHT3.npz renewal-6.npz route41.npz evade56.npz response29.npz back108.npz pilot110 --record 2 --follow --seed 20037 --count 36 --batch 4
python -m research.duel.relief NIGHT3.npz renewal-6.npz route41.npz evade56.npz response29.npz back108.npz follow112 --record 1 --follow --parts 20 --shard 0
```

Repeat the latter for shard numbers 0 through 19. The ordinary policies
are Pursuit on defense and Evade on offense. No benchmark split is
involved in selecting a stroke.

## Training one wrist choice

The [choice network](denial.py) sees the normal sensor history, the two
players' motion, the forecast and the requests under consideration. It
receives no label, source index, future or true ownership during play.
It estimates the advantage of each action over leaving the hands alone.
Adjust for disagreement between seven estimates. The chosen direction
is held in rink space. On each subsequent decision update the predicted
contact point, stop early on a catch and respect the same wrist limits.
The two ordinary plays anchor the training target. The first ordinary
play is the reporting reference.

In addition to the acceptance rule above, require a positive total
change in the training objective on the separate practice games,
at least ten actual interventions and at most one extra sharp reversal
per ten interventions. A preview reads results only from fitting games
for training and reporting. It cannot export weights. Use the second
command only if the first saved a qualifying model.

```sh
python -m research.duel.denial train follow112 denial113.json denial113.npz --device cuda
python -m research.duel.denial equip route41.npz response29.npz denial113.npz finish-check113.npz
```

## Will the new reach hold up on fresh ice?

A look at fitting games only found four early opportunities for a full
recovery or loose clearance in cases 138, 675, 363 and 245, all with
translated defending tracks. Test the alternatives on a fresh host for
six seconds with responsive goalies on both sides. Use the original
seeds, forcing at most the first opportunity for the checker. Compare
ordinary twice, meeting the puck, sweeping through and pulling it
back. Keep every result. The hypothesis is that a pull can remove a
puck that would otherwise stay on the attacking blade, while a shorter
reach sometimes secures it instead. Verify real direct contacts, the
first full second and the rest of each play. This is an illustration of
training alternatives, selected with hindsight, independent of which
action a fitted player chooses.

## Replay selected training choices

```sh
python -m research.duel.checkfilm NIGHT3.npz renewal-6.npz route41.npz evade56.npz response29.npz back108.npz last118 --index 138 675 363 245
```

All four openings use a translated path for the defender. The filenames
0, 1, 2, 5 and repeat denote ordinary, meet, through, pull and another
ordinary attempt. They keep the requested actions, the actual contacts
and the whole continuation. The path name is a target for the stroke.
The game records the face that actually contacted the puck.

## Four different answers

On the fresh ice, all four ordinary repeats agreed on control time and
on the early checks. None of these 20 practices ended in a goal.
The first time shown is the instant of the changed check. The total
in the table covers all six seconds. Both start at zero when the
practice starts.

| Practice | Blue move | First touch | Control | What happens |
| --- | --- | ---: | ---: | --- |
| 138 | Meet | 0.12 s | 5.27 s | Red gets it back twice, then Blue takes over at 1.10. |
| 138 | Pull | 0.11 s | 0.02 s | Red never regains control, Blue barely has it either. |
| 675 | Meet | 0.09 s | 1.02 s | Blue gives up contact below its own goal line. |
| 675 | Pull | 0.08 s | 5.77 s | The backhand gets the puck out and up ice. |
| 363 | Ordinary | 0.46 s | 0.28 s | The sticks meet, Red is back at 0.50. |
| 363 | Pull | 0.11 s | 1.25 s | At that tick the blade is 2 cm off the ice instead of 21. |
| 245 | Meet | 0.14 s | 0.87 s | After the first takeover, Red comes back at 3.44. |
| 245 | Through | 0.34 s | 2.88 s | Blue wins the second race at 3.23. |

There is no universal choice. In the second play both of the options
shown win the first second. In the last, the early test prefers the
move that eventually loses. This motivates a [longer lesson](SECOND.md).

## The first learned follow-through

**The extra stops were mostly delays.** Starting with 1,143 approaches,
1,102 returned a choice. After excluding the inspected example and
the failed repeats, the network learned from 818 approaches and was
checked on 119 from other games. It changed 83 of those 119. These
are the wrist outcomes in the short exercise against a reacting
opponent, including unchanged attempts.

| Last chance | Leave the wrist alone | Let the network choose |
| --- | ---: | ---: |
| Direct interruptions | 22 | 29 |
| Attacker off it for one second after the early check | 4 | 10 |
| Of those, controlled recovery | 2 | 1 |
| Of those, loose safe clear | 1 | 1 |
| Of those, delay only | 1 | 8 |
| Original carrier returned after the early check | 11 | 7 |
| All clean recoveries | 3 | 3 |
| Defender control | 19.97 s | 17.65 s |
| Attacker control | 85.90 s | 60.79 s |
| Moving control by defender | 19.56 s | 15.33 s |
| Time facing a fast rush | 33.12 s | 23.17 s |
| Rapid wrist reversals | 11 | 27 |
| Goals for and against | 0–0 | 0–1 |

Seven new full stops and one lost stop improved the count. Credit for
keeping it loose hid a regression in actually winning the puck. The
control margin rose by 22.79 s and the defender's own time still fell.
There were only eight unchanged starting arrangements among the 119.
On those, one full stop became two, the controlled win stayed at one
and both players finished scoreless. The rest used the translated
approach. The extra goal and all 16 extra reversals came from those
arrangements. Do not equip this player. Compare [smoother choices](SMOOTH.md)
and [playing out the second battle](SECOND.md).
