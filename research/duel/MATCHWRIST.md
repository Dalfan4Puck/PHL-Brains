# Predict an off-puck reversal one decision earlier

Our [Two-way player](LONGSHIFT.md) won more clean takeaways than
Shooter on the long shifts. It still made 23 extra sharp reversals in
the two roles combined. That difference changed sign after excluding
early divergences. The *level* of abrupt movement is worth tackling
in both players.

[Window](CALM.md) reacts when the skater is already pulling back.
Will a network trained to recognize a short-lived request **before
the wrist travels out** keep its check and full swing while reducing
the rapid changes in direction?

## Prediction before the fit

Train on the two recorded practice courses used in Window. As
before, exclude multiples of eight, reserve multiples of seven,
and require the full 0.42 s follow-up. No long shifts for fitting.
On 343,285 fitting decisions more than four metres from the puck
with a full future and a preceding action, there were 18,829
immediate changes back in roll. Pitch and yaw reversed sharply
2,506 and 3,211 times. These count axes independently, so they
cannot be summed for a count of events.

Predict separately how much of each current request will be
undone in the next decision and the one after that. Let the
causal input include the current motion request, recent motions
and the delayed view used for possession. A full lateral swing
or a lasting roll should be able to continue at full speed. Train
with an auxiliary prediction of an imminent touch or reach.
Use the independent neural reach reader as well. Leave valuable
checks, contested pucks, carries and shots alone. No hard-coded
turn toward a board, forehand or backhand.

Require the predicted smoother to preserve at least 98% of
requested wrist travel within 2.8 metres in the held practice.
Among changes beyond four metres require less than 1% to be
followed by contact in the next 0.42 seconds. At least 100
changes on those games. Require a reduction in immediate pitch
or yaw reversals and in roll reversals on the recorded sequence.
A change to one action changes the next observation on ice.
Only judge the real hockey in free play.

If these conditions hold, repeat the [24-second comparison](LONGSHIFT.md)
against the same Shooter in both starting roles, same development
openings, same goalies. **Primary aim** at least 20% fewer sharp
reversals than Two-way on the full comparison. Require at least
as many full sweeps as Two-way, positive control margin, no fewer
clean wins or moving possession than Shooter in the original
paired roles, nonnegative target and goal difference. Count
changes to actual takeaways, escapes, uncontrolled time, short
emergency clearances, full swings, pushes, speed under control and
all scoring. Report any decrease from Two-way, including control
margin. Show both the full set and starts with no premature
divergence. No change to official scoring.

## Earlier changes on the practice tapes

The learned control is **Composure**. In 627,304 training decisions
it learns how much of a requested motion the following two requests
undo. A high prediction can shorten the change only on that axis.
Scroll stays integral. The player can neither launch a new swing
nor reverse a request with the adjustment. The reach models must
both agree to leave room for a correction. A saved observation is
sufficient to predict one adjustment.

On 107,500 diagnostic decisions in the five reserved practice games,
the model adjusted 3,581 requests. In 3,481 the skater was beyond
four metres. Two of those preceded a touch in the next 0.42 s.
Recorded near travel remained unchanged. Immediate scroll reversals
fell from 4,980 to 2,577, abrupt pitch or yaw reversals from 1,180
to 1,143. This is an open-loop comparison to the recorded sequence.
A smaller requested stroke could produce a larger correction on
the next observation.

The frozen skater digest is
`3bb81a799fe5efe0e55d2ab7cc677e33f35d88b169fd63ab246bef94ab71d2c5`.
Use the same [two practice files and reach reader](CALM.md), and the
[long sessions](LONGSHIFT.md#repeat-the-shifts) A, B and C. In E, only
the starting checker changes from B. In F, only the carrier changes
from C. Both keep playing throughout. The holder can become the
checker on the next read.

```sh
python -m research.duel.leadwrist need170.npz check.json filter306.npz paired.npz duals.npz --device cuda
python -m research.duel.composure twoway263.npz need170.npz filter306.npz steady307.npz
python -m research.duel.run long263.npz exchange NIGHT3.npz renewal-6.npz local/raw/longE --both --defender steady307.npz --carrier shot99.npz --seconds 24
python -m research.duel.run long263.npz exchange NIGHT3.npz renewal-6.npz local/raw/longF --both --defender shot99.npz --carrier steady307.npz --seconds 24
python -m research.duel.wristseries local/raw local/wrist-scores local/series.json --recount
```
