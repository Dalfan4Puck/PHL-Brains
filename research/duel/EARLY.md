# Can a carrier learn from a better checker?

The new skating line (G) limited the opposing carrier to 57 escapes in 246 shifts, down from 66 in A. It also let that carrier make more full moves. Changing the timing of the defence is a way to create different problems for a carrier. The close challenge starts too late to steer clear of a collision. Go back to the beginning of the approach and give the carrier room to change direction.

## Prediction before practice

After practicing against the new line, a carrier will get clear with control more often against that line. Compare with the original Switch carrier against G on the 246 exchange shifts. Also compare the trained carrier against Switch with exchangeA. The primary number is shifts with an escape by the starting carrier. Use all starts, including races and plays that never become close. Also count controlled seconds minus the opponent's, moving control excluding long pushes, clean losses, stall time, full moves, quick reversals, shots and goals both ways. Use the existing measures. Do not count staying out of trouble as a successful escape unless there really was pressure. Report when this measure penalizes early avoidance.

## How to check the teaching

Collect low, moving holds with a challenger closing from about three to ten metres away in G001–040 except multiples of eight. Do not choose by what happens afterward. Keep multiples of seven separate throughout fitting. Use the first opportunity in a CTU shift after at least three frames of ordinary observation. The carrier sees the other skater a tenth of a second late. The challenger also gets only a delayed view.

Play out alternative steering decisions on native practice ice. Ask two questions from exactly the same approach. What would happen if the challenger continued the original pursuit? What would happen if it could switch to the learned line now? Neither future is revealed to the carrier. Let both skaters keep moving their sticks and reconsidering possession every frame. Change only the carrier's skating for part of a second. Include doing nothing. Preserve the legal inputs, repeat that control and discard unstable positions. In this exercise only, keep goalie controls fixed.

Fit a neural estimate of the **difference** each action makes from the ordinary controls. Compare learning on the original defence with learning on the improved defence and with learning on both. Freeze the lesson before measuring changes on the separate games. The player trained with the improved defence must gain possession margin, lose no extra clean takeaways and earn at least as many escapes against that defence before going on to full games. Test the opposite pairing as well. Report both successes and losses even if the carrier learns to avoid risk altogether. The full comparisons use both active goalies and fresh hosts. The change of defensive policy in mid-play is a training exercise only.

## A better route and a worse finish

**Evade** is the carrier trained specifically against the learned approach. The practice collector tried 2,100 positions and returned 1,869. The paired repeat check excluded 513 noisy cases. Of the remaining positions, 1,162 went to fitting and 194 to the separate games. Three fits used the original defence, the new defence or both. Only the new-defence fit qualified. Against that approach the chosen carrier had 20 escapes against 20, with five clean losses either way. Skating control rose from 152.13 to 156.43 seconds, while forward progress fell from 775.83 to 708.05 m and time at the wall rose from 0.97 to 2.45 s. The improvement in control margin was 0.011 s per practice.

The longer comparison changes only the starting carrier's learned skating choice. Both players can switch between attacking and defending. The carrier uses the same wrist network with different skating inputs. Every result below includes both colours, 41 source games and all 246 nine-second starts, ending early on goals.

| Tape | Carrier vs checker | Escapes | Carrier / other control, s | Moving outside pushes, s | Skating under pressure, s | Clean losses | Goals for / against |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Switch vs Switch | 66 | 850.35 / 447.77 | 657.99 | 272.95 | 34 | 4 / 1 |
| P | Evade vs Switch | 74 | 849.15 / 433.95 | 665.87 | 290.14 | 28 | 3 / 0 |
| G | Switch vs Pursuit | 57 | 849.67 / 427.41 | 658.06 | 266.00 | 38 | 4 / 1 |
| Q | Evade vs Pursuit | 68 | 867.37 / 398.46 | 677.61 | 289.31 | 40 | 6 / 0 |

The **primary** G to Q comparison gained 30 escapes and lost 19. The difference of 4.47 percentage points has a 95% interval from −1.22 to +9.76 points, resampling paired source games. Control margin improved by 46.65 s overall, or 0.190 s per shift (−0.156 to +0.539). The checker won two more clean takeaways. On A to P there were 29 gains and 21 losses, a 3.25 point improvement (−2.03 to +8.94). That margin gain of 12.62 s comes entirely from the other skater losing more time. Both comparisons are uncertain.

One pair in each comparison diverged before the carrier could change it. Keep 0098-red in G/Q and 0063-red in A/P flagged. Excluding those pairs leaves both escape differences unchanged, G/Q margin unchanged and A/P at +12.77 s. Do not attribute those two plays to a choice.

| Tape | Full moves | Fast reversals | Long pushes, s | Wall / net, s | Other skater's emergency plays | Attempts / on target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 204 | 272 | 129.49 | 12.00 / 19.12 | 16 | 4 / 2 |
| P | 219 | 281 | 120.32 | 17.88 / 18.47 | 10 | 1 / 0 |
| G | 230 | 348 | 123.90 | 18.79 / 25.22 | 15 | 3 / 2 |
| Q | 235 | 294 | 123.67 | 18.06 / 20.64 | 18 | 1 / 0 |

Both Evade runs ended with **zero** shots on target, including the six goals in Q. See the [separate shot experiment](RELEASE.md). The stronger possession numbers do not demonstrate shooting ability.

**Watch the controls.** In 0097-red G/Q the first different command takes effect at 0.23 s. G loses the puck to a clean takeaway at 0.93. Q keeps it out of reach and earns 5.34 s of control. In 0094-blue the new route costs 2.24 s and Red takes over at 3.13. In 0011-blue Q the recording shows a forehand at 2.34 and backhand at 2.52. See the [pressure windows](ROOM.md) for what part of that separation came from moving the stick.

```sh
python -m research.duel.turns NIGHT3.npz local/mentor/renewal-6.npz local/duel/switch22.npz local/duel/route41.npz local/duel/wide55.npz local/duel/wideplay56
python -m research.duel.avoid local/duel/wideplay56 local/duel/stride15.npz local/duel/swerve56.npz local/duel/swerve56.json --device cuda
python -m research.duel.steering local/duel/switch22.npz local/duel/evade56.npz --carry local/duel/swerve56.npz
python -m research.duel.run local/duel/exchange.npz exchange NIGHT3.npz local/mentor/renewal-6.npz local/duel/exchangeP --both --defender local/duel/switch22.npz --carrier local/duel/evade56.npz --seconds 9
python -m research.duel.run local/duel/exchange.npz exchange NIGHT3.npz local/mentor/renewal-6.npz local/duel/exchangeQ --both --defender local/duel/route41.npz --carrier local/duel/evade56.npz --seconds 9
```

## Can the checker keep the puck after a turnover?

Evade changed the skating decisions on an estimated carry while both defender and carrier remained able to win the puck back. Its good results starting in possession leave the other half of the job open. Before trying any change in the wrist or combining it with a shot, start Evade as the defender against Switch on the same schedule. Compare R against A for the full shift, all 246 starts. Predict that control margin increases **for the defender** by keeping the puck after it changes hands. Also report time near a loose puck, clean interruptions, checks from behind, sustained control after contact, wall losses and goals. Require improved own time and margin with no extra goals against and at least as many clean takeaways as A before calling this a two-way gain. No change of player at the moment of a steal.

```sh
python -m research.duel.run local/duel/exchange.npz exchange NIGHT3.npz local/mentor/renewal-6.npz local/duel/exchangeR --both --defender local/duel/evade56.npz --carrier local/duel/switch22.npz --seconds 9
```

## Fresh reruns of the two flagged pairs

Replayed both sides of the flagged comparisons, keeping their opening
IDs, orientations and seeds. The fresh prefixes agree. Replacing only
those pairs leaves the escape differences unchanged. The G/Q margin
is +46.65 seconds and the A/P margin is +12.77 seconds. Keep the original
all-shifts table as the main result.

## Giving the defender the same turn

Over the 246 shifts, the additional turn did **not** help the
starting defender. Clean recoveries fell from 34 to 33 and control
from 447.77 s to 437.35. Opposing possession grew from 850.35 s to
873.62. The original 33.69 s loss of control margin becomes 32.37
with three flags removed and 31.70 after repeating both arms.
0057-blue still diverged before the change. Goals stayed 1–4, with
no shots on target by our skater. Breakaway exposure increased by
7.90 s, full moves fell from 91 to 85 and quick reversals from 684
to 682. Escapes went from 47 to 48.

**Look at the same win.** Thirty of those recoveries agreed up to the
first control tick. In the next two seconds the turn changed one of
the 30 carries. Total control in the observed time went from 36.64
to 36.65 seconds and the other side controlled it for 6.85 in both.
0078-blue was the one exception. Red checks Blue at 6.24 s. The
unchanged hold lasts 1.80 s. With the turn, Red has a gap after
0.84 s, yet controls 1.81 s of that two-second window.

On the same 30 wins, the early-turn geometry allowed a decision in
the first half-second just three times, before checking cooldown or
which move the model preferred. In ten of the 30, the other body was
within 2.35 m throughout that half-second. The [close turn](PEEL.md)
had an opportunity on all 30 when applied to the same observations.
That measures which situations reach the player, without saying what
it would do with them.

```sh
python -m research.duel.transition local/raw local/recount local/recoveries.json evadeback
python -m research.duel.opportunities local/raw local/recoveries.json
python -m research.duel.sensitivity local/raw local/recount local/raw/coldevadeback121 local/back-repeats --exchange --only evadeback
```

## What did the defender pay for the extra checks?

Compare Q against P to hold Evade fixed in the other role. Pursuit
raised shifts with a clean takeaway from 28 to 40, and last-resort
interventions from 17 to 27. It spent 35.49 s less in control and
let the carrier have 18.22 s more. The defender scored zero both
ways. It allowed six goals compared with three. Of the 53.71 s
lost in margin, 47.12 s were on the 82 starts from behind. The
mean on those shifts was −57.46 ticks, with a 95% paired interval of
[−97.43, −20.24] ticks resampling source games.

Four pairs differ in physics before a changed request can act.
On a new run of both players for those four, 0020-red and 0071-red
still differed. Omitting all four changed the result to −52.53 s
and 11 extra shifts with a win. Substituting both fresh runs gave
−53.20 s and 12 additional shifts with a win. Each way, three more
goals conceded. We keep the original 246. A high count of checks
alone would select the wrong defender here.
