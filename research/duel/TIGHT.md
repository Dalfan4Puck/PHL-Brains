# Learning to win the second touch

Start a new practice pool in crowded areas of the ice. Most backchecks have to be won with the skates before the blade can make a difference. To isolate the hands, sample moments in which a rival blade is already within 1.72 m of a moving carry. Include a beaten defender and a goal-side one. Look at every frame in a legal game stretch, with no selection on who subsequently wins or whether the human defender gets a touch. Keep the bodies and blades where they were, including handedness, and use both goalies. The skaters start the simulation afresh. A replay label does not put the puck on a stick in Puck.

**Prediction.** An attacker and a defender learning against each other's responses in a close contest can win more controlled time after the challenge. Primary measure is the difference in the two skaters' controlled seconds over the entire shift, compared with the same player before the lesson. Compare each role separately against a frozen partner. Report both components, clean strips, emergency recoveries and clears, movement with possession, sustained pushes, stickhandling, missed contacts and goals. Also check the effect away from close starts. A higher score in tightly clustered starts cannot establish better open-ice play.

Use G001–040 except multiples of eight for training. Within this pool keep multiples of seven aside for diagnostics. Further judging on the iteration games uses new starts at least six seconds from the previous comparisons. A development comparison, not a new league result.

## Seven choices against seven replies

Use the same neural player, `read28.npz`, for both skaters in practice. Wait for a challenge where one player sees possession and the other sees a chance to take it. That agreement is a collection rule. The skater itself has access to a single local view, its recent requests and a prediction of where the opposing blade will be. The labels never tell it to defend or whether it is behind.

On practice ice, restore the memories and play each of seven options against all seven replies. Leave the pair of neural players unchanged, try a short stroke left or right, carve in either direction, or try a stronger stroke and carve together. These are alternative inputs, not marks on the ice. Both players continue to choose what to do at 30 Hz. A change of possession can cancel a move early. Each branch plays for a second after the decision or until a goal. Goalie requests stay fixed in this exercise. Reject a table with early physics drift outside the [practice tolerances](melee.py). Re-run the unchanged pair once more. Exclude the table from fitting and diagnostics if either skater's share of control differs by over eight percentage points.

**Prediction before fitting.** The attacker should gain more time by protecting against the defender who actually challenges than by learning only against an unchanged rival. Fit a first policy against the unmodified opponent. Use predictions on separate training games to estimate which replies a learning rival might try. Fit a second policy on both original and new replies. Neither input to the neural player can use the other skater's current or future commands. For each role, test the chosen option against the predicted response on separate practice games and against the original. Report the change in post-decision possession margin, half-second holds, direct strips and emergency plays. If a role loses possession margin against either opponent or drops clean recoveries as a defender, do not promote it on the strength of those drills. Watch both a win and a loss. A successful practice lesson still needs full, independent matches with ordinary goalie controls and continuous changes of possession.

## Reproduction

Place the unpacked game arrays in `arrays` and the earlier starts in the working directory. From a fresh checkout use the same interpreter as the native game research runner.

```sh
python -m research.duel.tight arrays learn tight38.npz
python -m research.duel.tight arrays angle live38.npz --count 8 --apart 180 --exclude .
python -m research.duel.melee night-3-brain.npz renewal-6.npz read28.npz tight38.npz matrix39
```

For parallel collection, add `--parts 16 --shard k`, once for each k from 0 to 15. All 1,336 training openings are attempted. The 183 development positions stay separate. The response table viewer below is an illustration on development positions. No outcomes from this film enter fitting. Each scene contains all 49 choices, even the ones that did nothing.

```sh
python -m research.duel.replies night-3-brain.npz renewal-6.npz read28.npz live38.npz branch39 77 130 162 3 168 123 119
python -m research.duel.matchups two-decisions.html branch39/0130-blue branch39/0168-blue branch39/0162-blue
```

Open **Emergency recovery** on the first play. The red skater tries a different carve while Blue chooses the same wide stroke. In this recording, Red first gets the puck around 0.20 s on both sides. Red loses it and regains it at 0.59 s on the right. The attacker's 0.52 s of control after the decision falls to 0.21 s. The defender goes from 0.13 s to 0.65 s. The next two plays show examples where almost nothing improves after the defender intervenes against the original carrier. Resetting a practice rink can change the exact spin and contact sequence. The viewer checks the approach in each accepted recording, including identical recorded commands and contacts, plus the three-millimetre position tolerance. Use the original film to inspect a particular play.
