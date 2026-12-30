# Does a player use what it sees at the blade?

Take the same trained player, same puck and same opponent. Preserve the normal view, including its existing approach masking. Give the player sixteen extra inputs describing how the current blade and puck are moving relative to each other. What happens when those extra inputs disappear?

In this experiment the player uses the extra information. It still struggles to finish plays. This is a diagnostic checkpoint for contributors, separate from the league default and from the [experimental skating and shot controller](https://github.com/Dalfan4Puck/PHL-Brains/tree/turn-sync/research/response/sight).

## Run locally

Check out the `sense-5` tag. Follow [the sandbox setup](../../SANDBOX.md) with your own game and CTU install, NumPy and CPU PyTorch. Use an unused output directory for each run.

```powershell
gh release download incoming-1 -R Dalfan4Puck/PHL-Brains -p deflections1.npz -D local/response --skip-existing
gh release download sense-5 -R Dalfan4Puck/PHL-Brains -p last-arm.npz -D local/response --skip-existing
python -m unittest tests.test_brain_feedback -q
python -m research.brain.feedback_test deflections --out local/paired-catches
python -m research.brain.feedback_test duels --out local/paired-duels
```

Add `--count 1` to try just the first start. The two arms are named `muted` and `feedback`. Use `--blade-gap` with [the training command](apprentice.py) to enable the extra sensor path. The normal loader defaults to the old input shape for earlier weights. The player used here trained before the later fix that retains complete teacher shots and passes at the end of an uncontested approach.

### Unanticipated deflections

Thirty practice starts with one skater and one physical goalie. Each incoming puck breaks left and right in separate trials. A clean catch requires a controlled impulse by the first 0.55 seconds and at least 0.50 seconds of control. In a second run the player sees the unperturbed puck briefly, for about 0.17 seconds. Physics runs normally. Inspect each arm's `deflections.json` and the four 100 Hz tapes per start.

| Inputs | Controlled touches / 60 | Clean catches | Moving control | Clean catches with delay |
|---|---:|---:|---:|---:|
| Additional channels zeroed | 56 | 16 | 24.39 s | 16 |
| Full feedback | 54 | 24 | 30.32 s | 20 |

First touches fell by two. Staying with the puck improved. Resampling whole left/right pairs with replacement 10,000 times gave a central 95% range of −1 to +17 extra clean catches, so the small sample is inconclusive on its own.

### Games against the house

Same fifteen loose-puck openings, both seats, seven seconds or first goal. Each seat uses the same seed across the comparison. A first hold requires 50 consecutive physics ticks from the first controlled hit. Moving control requires at least 4 m/s. Face changes require controlled motion by the puck and blade. A large step is a wrist change in yaw over 20 degrees. All rows use [the same scorer](../response/compare.py). Its times are ticks at 100 per second.

| Player | First holds / 30 | Moving control | Total control | Face changes | Large steps | On target / shots | Goals for–against |
|---|---:|---:|---:|---:|---:|---:|---:|
| Extra channels zeroed | 8 | 28.64 s | 35.24 s | 2 | 172 | 0 / 1 | 0–1 |
| Full feedback | 15 | 47.96 s | 59.01 s | 15 | 63 | 0 / 2 | 0–0 |
| Earlier Night 4 reference | 14 | 49.29 s | 61.80 s | 18 | 55 | 0 / 0 | 0–0 |

Moving possession grew in 18 shifts, shrank in 10, tied in 2. Muting the extra path after training creates an unfamiliar input. That comparison measures reliance. The earlier Night 4 player had more moving possession and fewer large steps. A useful next comparison is training the two architectures from the same starting point for the same budget.

## Checkpoint

This is a 25,074-step CUDA continuation from Night 4 at step 334,319 through 359,393, using the new path alongside the existing approach representation. The separate shooter parameters are copied from Night 4 in both arms. One file, `last-arm.npz`, contains the inference weights and model settings. The SHA-256 is `844d969878deaecfd38a41c7239a38856a5d9e1f9bc6a862ff4c9b4dd223ce70`. The short runs use development starts only. No sealed league result is claimed.
