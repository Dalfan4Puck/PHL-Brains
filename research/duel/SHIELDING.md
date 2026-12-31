# Which side of the check?

In the first answer from the carrier the skater controlled longer but did not escape more often. In the exchange the extra wrist strokes lost moving time under pressure. Most of the useful decision may happen before either blade touches the puck.

**Prediction.** A skater that has first learned to anticipate a loss to a specific moving blade will keep more moving control under pressure against a learned defensive approach. Use pressB as a control and the same six-second, 276-start schedule with the new carrier. Compare also to pressC, the earlier carrier trained on the same alternatives. Use the existing pressureMoves clock. Goals, pushed seconds, full moves, reversals, clean losses, total controlled time and escapes go alongside. Do not count moving with sustained contact in the primary measure. This is a development series, including repeated work on the same family of drills.

Use only practice from G001–040 except multiples of eight. Reserve multiples of seven as a diagnostic within practice. On both views predict whose blade comes near the puck and on which side, control and carrying through pressure over the next 0.2 to 0.8 seconds. Use the actual bodies to make targets and the normal delayed opponent for all inputs. Test against a velocity or constant rate reference. Freeze this representation before comparing control alternatives.

Then use the same eight live-response interventions from chart24 with and without this prediction. Changing any future opponent controls cannot affect the deployed pitch, skating or wrist request. Fit and test on whole separate games. With a favorable practice forecast, require better moving control under pressure and a positive possession margin change versus the original controls, no more clean losses and no fewer goals on the separate intervention screen. Also compare to the identical network without pretraining. If the transfer fails, keep the earlier player. Open ice and the nine-second comparison are separate questions.

## Held practice result

On 24,383 decisions when carrying, the learned median rival blade error at 0.2 seconds was 0.438 m, compared with 0.783 m from coasting. At 0.4 and 0.8 s the learned errors were 0.634 and 1.058 m. The Brier score for the opponent touching near 0.2 s was 0.0356 against 0.0660 using the training mean conditional on true possession. Lower is better. The contact target covers 150 ms beginning four decisions before each horizon. Neighbouring examples overlap and are highly correlated.

Two fits on the same 1,669 practice screens, with 284 held out, give a different picture. Of 2,662 attempted screens, the repeatability filter left 1,953. Full durations are included even when a move has no effect.

| Inputs | Changed choices | Moving seconds under pressure | Change of possession margin, s | Clean losses | Goals |
|---|---:|---:|---:|---:|---:|
| Unchanged controls | 0 | 141.235 | 0 | 12 | 0 |
| Skating options alone | 84 | 142.140 | +0.900 | 7 | 0 |
| Plus pressure prediction | 90 | 142.100 | +0.815 | 8 | 0 |

There is no reason to pay for the forecast in the player on this evidence. It failed the planned transfer check. These short drills had no goals and say little about finishing. Can the carrier learn from a defender who attacks a weak side several decisions in a row?

```sh
python -m research.duel.pressure local/raw/read1.npz local/tell.npz local/tell.json local/raw/paired.npz local/raw/duals.npz local/raw/battles29.npz --device cuda
python -m research.duel.guardplay local/tell.npz local/raw/chart24 local/raw/stride15.npz local/try.npz local/chart.json --device cuda
```

The first command needs the extra later practice set `battles29.npz`. The second writes the report and withholds the player if its check fails.
