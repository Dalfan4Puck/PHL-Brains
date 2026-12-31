# Win the race after the check

We tried the [wrist](WRIST.md) after watching the skater lose good lines. The defender disrupted possession more often than it won it back. The next question is whether it manages speed well enough to get the next touch.

During randomized training, two different [contrast](CONTRAST.md) fits independently recommended some useful changes to forward, sprint, slide and brake. Here are probability-corrected gains in the training objective per supported decision. The policies share some training data. Their follow-up windows do not overlap.

| Updates fit / checked through | Direction | Speed controls | Wrist | Supported speed choices | 95% interval for speed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24 / 40 | −.0043 | +.0181 | −.0275 | 4,145 | −.0141 to +.0480 |
| 96 / 120 | −.0223 | +.0351 | −.0256 | 3,289 | −.0065 to +.0737 |

The intervals include zero. These are exploratory estimates with continued randomized play. They give a reason to try a change in a match.

**Prediction before practice.** Keeping only the choices from the middle column of the 96 fit will increase the starting defender's control margin over both Switch and the unrestricted 96 fit. Do not let the network score another choice when it prefers steering or wrist. Keep the ordinary player then. Never repeat a choice through a detected change of possession. Also play the initial carrier and count damage to its control.

Reuse the same 40 held practice starts in each colour and role from [sparring](SPAR.md). Inspect an improvement and a failure. Report our time and theirs, clean takeaways, direct checks, recoveries from behind, handling, goals and the repeated Switch control. For a longer defender run require a positive margin change versus both, no loss of our own control time or clean takeaways and no extra goals against versus Switch. Keep the carrier separate. Require more control margin and our time with no extra goals against to take it to a longer run. These are development comparisons.

```sh
python -m research.duel.spar local/duel/switch22.npz local/duel/c096.npz local/duel/drive096.npz --mode drive
```

## Faster toward a loose puck, slower to get possession

Update 120 and three other alternatives played the 80 defending practices. Both teams have the same clock and opening on each comparison. No shift showed changed physics before a different input. These times sum over 80 shifts. Far means more than eight metres from a loose puck.

| Defender | Own control, s | Opposing control, s | Far, s | Direct checks | Clean wins | Late saves of possession or clears | Full moves | Reversals | Goals for / against |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Switch | 23.88 | 129.91 | 32.17 | 16 | 5 | 4 | 3 | 103 | 0 / 1 |
| Update 120 | 18.82 | 130.91 | 44.84 | 13 | 5 | 2 | 3 | 94 | 0 / 2 |
| Contrast 96 | 10.38 | 127.89 | 36.17 | 10 | 1 | 2 | 2 | 143 | 0 / 2 |
| Approach 96 | 22.23 | 132.72 | 32.98 | 16 | 6 | 5 | 5 | 108 | 0 / 1 |
| Speed controls only | 13.76 | 139.60 | 28.01 | 12 | 1 | 3 | 3 | 107 | 1 / 2 |

Changing just the speed controls reduced time far from the loose puck by 4.16 s but cost 19.81 s of control margin. The estimated difference was −24.76 ticks per shift (95% interval −65.12 to +1.61 from five source games). The approach alternative made one more clean recovery and still lost 4.46 s of margin. The original is the defender to beat. None of these four alternatives qualified on defence. The [distance check](HUNT.md) measures position as well as speed.

```sh
python -m research.duel.rounds collect NIGHT3.npz local/mentor/renewal-6.npz local/duel/switch22.npz local/duel/switch22.npz local/duel/test120D --source local/duel/tight38.npz local/duel/close17.npz local/duel/learn.npz local/duel/wide55.npz --players local/duel/s120.npz local/duel/use096.npz local/duel/cut96.npz local/duel/drive096.npz --seat defender --count 40
python -m research.duel.rounds show local/duel/test120D
python -m research.duel.hunt local/duel/test120D
```

## Switching ends

Play the same alternatives now starting **with** the puck. All ordinary references matched the earlier 40-update carrier comparison and no practice showed early drift. No model here improved the control margin against Switch.

| Initial carrier | Changed shifts | Our / opposing seconds | Moving outside pushes, s | Escapes | Full moves | Quick reversals | Goals for / against |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Switch | 0 | 129.91 / 23.88 | 105.85 | 19 | 48 | 31 | 1 / 0 |
| Update 120 | 47 | 128.82 / 23.96 | 107.50 | 18 | 44 | 32 | 1 / 0 |
| Contrast 96 | 79 | 113.78 / 29.19 | 102.33 | 15 | 43 | 51 | 0 / 0 |
| Approach 96 | 9 | 129.89 / 24.26 | 105.83 | 19 | 48 | 28 | 1 / 0 |
| Speed controls only | 54 | 128.49 / 23.61 | 105.38 | 19 | 49 | 28 | 1 / 1 |
| Wrist only at 24 | 62 | 115.69 / 20.75 | 96.57 | 14 | 43 | 41 | 1 / 0 |

[Wrist only](WRIST.md) gained 14.30 s on its unrestricted 24-update counterpart. It still fell 11.09 s short of Switch. The improvement in moving carries at update 120 versus the initial 40 is encouraging. Opposing control fell from 32.44 to 23.96 seconds in those carrier practices. Compare each update to Switch before giving weight to a training curve.

```sh
python -m research.duel.rounds collect NIGHT3.npz local/mentor/renewal-6.npz local/duel/switch22.npz local/duel/switch22.npz local/duel/test120C --source local/duel/tight38.npz local/duel/close17.npz local/duel/learn.npz local/duel/wide55.npz --players local/duel/s120.npz local/duel/use096.npz local/duel/cut96.npz local/duel/drive096.npz local/duel/wr024.npz --seat carrier --count 40
python -m research.duel.rounds show local/duel/test120C
python -m research.duel.repeatround local/duel/test040C local/duel/test120C --left 2 --right 5
```
