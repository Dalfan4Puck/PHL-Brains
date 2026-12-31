# Winning a 1v1 after the other player starts with the puck

The target is a skater that can read a carry, take the puck away and skate out with it. In a losing race the next best outcome is a clean interruption out of danger. When our player controls the puck, give the opponent a moving target. Protect against the blade and leave with options to pass or shoot.

## What counts

Start the challenger **without the puck**. Compare its neural policy with [Student 6](../mentor/WEIGHTS.md) against the same Student 6 carrier. The primary measure is the number of starts where the challenger has at least **50 consecutive control ticks within the first 500 ticks**. Every scheduled start counts once. Do not condition on winning an opening touch, reaching the opponent or having enough time left after a goal. The shared 100 Hz control measure requires recent uncontested contact, a blade within 88 cm of the puck, relative speed under 8 m/s and a low puck.

Count the following separately, over the whole six seconds or until the whistle.

- **Direct disruption** requires at least 8 continuous ticks of opponent control followed immediately by a challenger stick impact over .003 without an obstruction. Opponent control must stay off for 15 ticks. A simultaneous contact can interrupt, but cannot itself award control.
- **Clean takeaway** adds a continuous 50-tick hold inside the next second without an intervening opponent hold.
- **Separation** requires at least 30 ticks off their blade, then either a clean takeaway or a puck over 1.4 m from their blade, at least as far from our net as before contact, moving away from it or level. **Emergency recovery or clear** also requires the attacker to have been over 65 cm ahead along the route to our net at the loss. Count starts, not the number of events.
- **Breakaway exposure** measures control by an opponent that far ahead going toward our goal faster than 2.7 m/s inside 25 m. Also report wall time, low-speed time, simultaneous impacts, shots and goals.
- **Protection** compares carriers facing a frozen defender. Count moving control under pressure with sustained pushes removed. Pressure means a rival blade within 1.25 m of the puck or skaters closer than 3 m. Moving means at least 4 m/s. Sustained means at least 50 consecutive ticks of contact in control. Report total moving control excluding long pushes, possession, [verified moves](../mentor/MOTION.md), how often the challenger succeeds and the cost in prolonged pushes and wall contacts. A goal is not necessarily a shot.

## Split and comparisons

Fit only on G001–040 except each eighth game. G008, G016, G024, G032, G040 and G041–058 are for iteration. Do not reuse the final draw to tune. The base player may already know the underlying games. This is a development comparison, not a new benchmark or a test-set record.

Use `pool.py` to select three starts per game at least 300 source frames apart on G059–084 and G090–104. The local set has a close, a facing and a trailing defender in each of the 41 games. Use all **123** starts and rotate each 180 degrees with teams exchanged, preserving hands. That gives 246 shifts in each condition. A selected carry is not a grant of control on the new host. Both players have to make contact again. Use the ordinary Puck and CTU runner, active house goalies, fresh host per scored shift, identical start and seat seeds between conditions. Require matching initial state hashes.

1. Student 6 carrier against Student 6 defender.
2. Same carrier against the selected challenger. Test the defensive change here.
3. The selected protection policy against that frozen challenger. Test the attacking change here.
4. Both skills available on both sides. Check whether the result survives changes of possession.

Freeze the candidate settings and weights before comparing the four series. Inspect both orientation directions. Use paired differences, resampling entire source games 10,000 times with replacement so neither the two colours nor three plays from a game count as independent games. Report uncertainty, failure cases and what was inspected along the way. No deployment or automatic promotion.
