# Give the following decision its share

**Observation.** In a recorded practice, update 19 shift 43, Red knocked it loose at 0.23 s and got four ticks on the puck. Blue recovered. At 0.63 s Red won it on the backhand and carried uninterrupted for 1.65 s, heading toward its own end. In update 20 shift 27, three checks by Red still ended with Blue carrying it. They were shifts with sampled choices on both sides. No match result is implied.

**Timing problem.** In the first [two-skater course](SPAR.md), control earns credit every 10 ms. In addition, a good poke earns a bonus at the moment of impact according to what happens up to one second later. That teaches when to hit. It also means the decision immediately **after** the hit gets none of that extra bonus, even when that decision determines who gets the puck. A second course can pay for the same milestones as they happen.

**Prediction.** In a matched pair of neural courses, paying for the completion of a defensive play should lead to more lasting stops that end with our skater controlling the puck. Count the events where the other skater never touches back into control for one second after a direct interruption and the defender has control at the last tick. The primary match measure is the number of such starts among all 246 scheduled shifts, changing only the initial defender. Also count direct checks, half-second takeaways, clearances when behind, beaten time, sustained moving control after a takeaway, margin of control, quick wrist reversals, full moves and goals both ways. Evaluate the initial carrier separately against the same opponent and test protection against the stronger checker if there is one.

## One change first

Use the first 40 updates as a common warm start. Start two fresh critics and optimizers with identical initialization. Both branches draw the same shifts and action randomness with the same seed. Only the timing of defensive bonus credit changes. Both observe the same inputs, make fresh requests every frame, and can interrupt a choice at a possession change. The full reward summed over an identical trajectory must agree in both branches. Check this property on training tapes before allowing the new clock into practice.

- The small direct poke bonus follows 15 ticks without a return.
- Safety and clearance bonuses arrive after 30 ticks without a return when the conditions can be checked.
- The biggest bonus for taking it back arrives on the tick that completes half a second of uninterrupted control before the rival returns. No moving the credit into a later encounter.
- Goals, skating, avoidance of long pushes, penalties for abrupt reversals and all other costs stay on their existing clocks.

Practice does not include league or evaluation games. Oversample real low-puck escapes with a trailing defender in both branches. Aim for 96 updates of 48 shifts each. Compare after 48 and 96 updates with each other and the unmodified player on both colours of 40 separate practice positions. Prefer the last model for a full match comparison unless it loses controlled stops or gives up more goals in those practices. Always retain negative results. Log any short or invalid shifts and the original controls. Keep analysis-only future labels out of the policy.

## Halfway through practice

The same 40 positions and the opposite colours give 80 three-second
tests with held goalie commands. Report the first unchanged player and
all three alternatives. The last uses the later payment plus the
[loose-puck pursuit](HUNT.md) objective.

| Starting defender | Direct | Clean | Still holds at one second | Control (s) | Opponent (s) | Moving (s) | Beaten (s) | Goals for / against |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Switch | 16 | 5 | 5 | 23.88 | 129.91 | 15.81 | 85.06 | 0 / 1 |
| Poke 48 | 11 | 5 | 6 | 21.72 | 129.21 | 14.90 | 87.74 | 0 / 0 |
| Finish 48 | 23 | 9 | 8 | 27.04 | 117.41 | 18.41 | 72.17 | 0 / 4 |
| Hunt 48 | 13 | 5 | 4 | 16.64 | 130.23 | 11.65 | 83.50 | 0 / 1 |

One defending practice, 0007-red, differed during the initial response
check. The gain in control margin for Finish is 0.196 s per play,
with the source-game interval from −0.026 to +0.544, only five games.
The four goals against came from blue openings 4, 15, 16 and 22.
Switch conceded on 4. Finish reached the puck on 16 but held it for
only 0.30 s in total. There is no evidence of a safer defender here.

As the initial carrier, Finish went from 105.85 to 106.30 s of moving
control and 18.22 to 14.42 s pushing. Total control fell by 6.18 s.
The score went from 1–0 to 1–1. Poke and Hunt each scored once,
conceded none and lost 3.65 and 6.98 s of margin respectively.
No carrier had an early discrepancy. Leave all three in practice.

## After 96 updates

The same repeated 80 development shifts per role, five source games,
three seconds and held goalie commands. Both comparisons passed all
prefix checks. "Ours at one second" counts direct disruptions without
a rival return for one second and with control at its end.

| Starting defender | Direct | Clean | Ours at one second | Control (s) | Rival (s) | Moving (s) | Beaten (s) | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Switch | 16 | 5 | 5 | 23.88 | 129.91 | 15.81 | 85.06 | 0–1 |
| Poke 96 | 14 | 6 | 5 | 21.95 | 133.42 | 17.03 | 85.81 | 0–1 |
| Finish 96 | 20 | 6 | 7 | 25.88 | 123.86 | 17.85 | 80.00 | 0–2 |
| Hunt 96 | 18 | 5 | 5 | 26.31 | 127.12 | 17.38 | 81.02 | 0–2 |

Finish's improvement in time margin over Switch fell to 0.101 s per shift
(source-game interval −0.172 to +0.275). There were fewer clean wins
than halfway through and still one more goal against than Switch.
On offense Finish moved with control for 109.83 s versus 105.85 s,
escaped on 23 shifts versus 19, completed 46 full movements versus 48
and scored 1–0, the same as Switch. Poke lost 5.00 s of margin, scoring
1–0, and Hunt lost 1.11 s but scored 3–0. No change of starter.
See [distance and direction](HUNT.md) for why the pursuit reward
fell short.
