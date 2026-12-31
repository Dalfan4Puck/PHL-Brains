# Can the carrier escape a learned check?

Prediction recorded before viewing the [approach](APPROACH.md) match results. An attacker that practises different skating lines against the trained challenger will get out of pressure with control more often. We want attacks to continue. Skating away from the goal to run the clock down is a cost.

## How to tell

The primary measure is the fraction of **all** starting positions with an escape by the original carrier. The scorer looks for a continuous hold of at least half a second from a moment of pressure. During that hold the player needs at least a quarter second continuously clear of the press, moving at 4 m/s or faster outside sustained pushes. Pressure means the other blade is within 1.25 m of the puck or the two bodies are within 3 m. Use the existing [clock and scorer](review.py) unchanged. Include the positions where no move fires, the attacker never controls the puck or the game ends early.

Use the same 138 natural positions and both orientations as in the approach test. In **B** the challenger has the learned entry and the carrier has its original close wrist. In **C** give just the initial carrier the new skating network. Keep the wrist and the opponent fixed. Use the B tapes without changing or replacing them. This compares one additional change against the exact same defender. It is a follow-up on the same development games, so it cannot be an independent confirmation of the defender result.

Count clean takeaways conceded, control time, pressure time while moving outside pushes, pushed time, backhand contacts, shots and goals as guardrails. Check whether the attacker lingers near a wall or coasts. Report the changes for all starts, with both rotations together and the 23 games resampled as clusters. Keep original physics discrepancies. Show omissions and repeats of whole pairs separately. Report losses even if only one highlight looks impressive.

## What changes

Practise in G001–040 excluding multiples of eight. Use the same 2,662 source opportunities as the skating lesson. The initial attacker sees only its ordinary view, including the delayed challenger. A neural read of control and an approaching opponent opens one short choice between keeping the original controls, turning, sprinting, sliding and braking. A new possession read can end the choice immediately. Both skaters keep responding to each other with their own memories throughout each alternative.

Fit the value of the actions from actual possession after the decision, including time moving under pressure, breaking free, conceding a strip, forward progress and goals. Train on repeatable trials, use two unchanged controls, test the prediction on separate training games and freeze the first full fit before looking at C. Don't select the player using B or C results. Practice uses a reused host with the goalie controls held constant. Each scored shift uses a new host with both goalies active. Neither player sees an event label, a future command or an opponent input.

The first complete fit is frozen as `learned24.npz` (SHA-256 `bb8b80eed679e3f4efa42d9c75f2f892b1e5128ce6f1da49e3018a748b72a0f8`) for `pressC` against `pressB`.

## What happened in those 276 pairs

The carrier learned to hold the puck longer against the same press. **Escapes were flat**. Five appeared and five disappeared. Chases improved from 11 to 13, head-on starts fell from 26 to 25, and close starts fell from 23 to 22. The interval for the change across all starts spans −2.5 to +2.2 percentage points when resampling by source game.

| Starting carrier | Original B | New skating C |
| --- | ---: | ---: |
| Escapes | 60 | 60 |
| Control, seconds | 723.33 | 760.21 |
| Carrying at speed outside long pushes, seconds | 583.55 | 605.87 |
| Of that, under pressure, seconds | 187.67 | 197.32 |
| Carrying at speed in long pushes, seconds | 101.06 | 117.10 |
| Complete moves | 196 | 205 |
| Goals | 4 | 3 |

A long push means continuous blade contact with the puck for at least 0.50 s. The +36.88 seconds include +16.04 with this sustained contact at speed. Some gains are real moves. Watch 0017-blue at 1.63–2.56 s and compare it with 0038-blue. In 0023-red longer control costs the only goal that changes.

In 0073-red the puck and bodies diverged before the first different input. A cold start for each side produced identical commands and physics. Excluding this pair or replacing it with the cold games leaves the same escape count difference, +36.98 s of control, +9.82 s moving under pressure outside long pushes, and one fewer goal. The table retains both original tapes. Keep C experimental.

## Run the lesson

The diagnostic changed 51 of 284 decisions. Nineteen gained, 18 lost and the rest were inside the tie band. This used 1,669 fit examples after excluding 234 repeats. Follow the [setup](REPEAT.md). To reproduce the original collection add `--parts 12 --shard k` to the first command once per k from 0 through 11. Or download chart24 to skip it.

```sh
python -m research.duel.scrimmage night-3-brain.npz renewal-6.npz carry20.npz learned23.npz chart24 learn.npz close17.npz --carrying --seed 732314
python -m research.duel.angle train chart24 stride15.npz new24.npz --carrying --seed 24792 --device cuda --report new24.json
python -m research.duel.angle equip carry20.npz new24.npz carrier.npz
```
