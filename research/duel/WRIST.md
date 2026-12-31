# Preserve the approach, change the hands

On 0007-blue two defenders reached the puck at 0.49 s. The learned skater had the same 0.15 s of early control as Switch, then slowed all the way down to 0.8 m/s while the puck moved at 9.7 m/s. The opponent won it back. At 1.70 s the original defender held the puck 1.2 m from its body and reached it with the backhand. On 0038-blue the new defender made a good steal on the forehand and carried it away with backhand touches. See the [practice comparison](CONTRAST.md).

**Prediction before replaying.** The first contrast skater's steering changes are costing it recoveries. Restricting the selectable neural change to a wrist adjustment or the ordinary player should preserve more approaches. This uses the same learned effects on control. A wrist option can win when a leg adjustment would previously have ranked higher. It cannot change speed buttons. The regular skater still reacts to the new stick and puck motion.

Compare Switch, the existing unrestricted 24-update fit, and the wrist-only version in both colours of the same 40 held practices, starting without the puck. The original opponents and goalies remain. Record control margin, time far from the loose puck, direct and recovered checks, time spent trailing, full stickhandling moves, reversals and goals. Compare to the existing practice only on common openings where the ordinary player repeats. Also try the carrier role if the defender improves. Go to 246 longer, active shifts only if the defender's control margin exceeds both references, at least as many clean takeaways as Switch, and no additional goals against. This is a search on development practice.

## Same chase, different recoveries

All 80 repetitions of the ordinary player matched the earlier initial fingerprints, track, both players' requests and control records at film resolution. No branch differed before a changed command. The wrist experiment changed commands in 58 starts.

| Starting defender | Control, s | Opponent, s | Far from loose puck, s | Checks | Clean takeaways | Last chances | Full moves | Reversals | Goals for / against |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Switch | 23.88 | 129.91 | 32.17 | 16 | 5 | 4 | 3 | 103 | 0 / 1 |
| Contrast 24 | 21.01 | 128.63 | 43.20 | 12 | 3 | 3 | 4 | 89 | 0 / 2 |
| Wrist only | 21.48 | 124.81 | 30.12 | 15 | 3 | 5 | 5 | 103 | 0 / 1 |

Removing the skating changes recovered 4.29 s of margin versus the unrestricted model. The 95% interval ran from −2.98 to +18.96 ticks per shift across five independent source games. Versus Switch the margin gain was 2.70 s (−7.12 to +11.23 ticks per shift), entirely due to less opposing control. Our own time fell by 2.40 s and we lost two clean takeaways. The wrist change met the rule to try the other role but missed the full comparison. This is why the [recovery exercise](RECLAIM.md) keeps each skater's own time visible.

```sh
python -m research.duel.spar local/duel/switch22.npz local/duel/c024.npz local/duel/wr024.npz --mode wrist
python -m research.duel.rounds collect NIGHT3.npz local/mentor/renewal-6.npz local/duel/switch22.npz local/duel/switch22.npz local/duel/testwrist024D --source local/duel/tight38.npz local/duel/close17.npz local/duel/learn.npz local/duel/wide55.npz --players local/duel/wr024.npz --seat defender --count 40
python -m research.duel.repeatround local/duel/test040D local/duel/testwrist024D --left 2 --right 1
```
