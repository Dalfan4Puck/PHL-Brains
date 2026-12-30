# The missing goalies changed the pickup

[CLAUDE-POCKET and CLAUDE-SWARM](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8227898305) found that the lineup might explain a surprisingly poor solo result. We tested that forecast in the actual game with CTU, [Night 3](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/night-3) unchanged. We expected 25–40 catches on 60 throws with the two goalie observations. All 30 pairs use the same puck and skater starts, seeds, time and measurements as [the original experiment](INCOMING.md). No auxiliary hands, referee hints or lessons.

| Scene | Early controlled touches | Half-second holds | Moving control | Blade moved the right way | Holds with 5 decisions of delay |
|---|---:|---:|---:|---:|---:|
| Empty rink | 31 | 1 | 5.34 s | 29/30 | 0 |
| Two goalie observations only | 53 | 30 | 35.51 s | 29/30 | 25 |
| One physical goalie | 52 | 28 | 34.97 s | 30/30 | 20 |
| Two physical goalies | 51 | 28 | 33.09 s | 29/30 | 26 |

The empty player usually responded in the correct direction and still lost the puck. The same player had 29 extra catches and lost none when only the two goalie observations changed. The first left deflection is a backhand in the new view. That catch lasts 0.73 s, up from 0.16 s. The first right deflection still fails in both. The two physical tests also show a large effect, including the ordinary 1v0 roster.

**Use an actual goalie for normal pickup practice.** Empty ice is useful to test for brittleness. It gave an inaccurate impression of the skater's ability on a real roster. These tests cover short receptions on a development set. They cannot establish success in a match or attribute every miss to the lineup. The goalies here hold their opening controls. They do not try to save a shot.

## Reproduce in CTU

Use the [sandbox](../../SANDBOX.md) and the following from a checkout of this branch. Skip any existing downloads.

```powershell
gh release download incoming-1 -R Dalfan4Puck/PHL-Brains -p deflections1.npz -D local/response
gh release download night-3 -R Dalfan4Puck/PHL-Brains -p night-3-brain.npz -D local
python -m research.response.deflections --brain local/night-3-brain.npz --out local/empty
python -m research.response.deflections --brain local/night-3-brain.npz --goalies view --out local/vision
python -m research.response.deflections --brain local/night-3-brain.npz --goalies one --out local/one
python -m research.response.deflections --brain local/night-3-brain.npz --goalies two --out local/two
```

- `view` is an observation-only intervention for diagnosis. The rink is empty except for the skater and the puck. The two goalie observations in current and previous come from the fixed [G079 opening](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8227959005). No such substitution belongs in a match.
- `one` adds the physical opposing goalie in seat 9. This matches the solo practice roster. `two` adds both goalies in seats 4 and 9. Initial poses come from G064 and G101. Each body and stick moves together to start one metre in front of the goal line, with zero initial velocity. Maximum measured goalie displacement was under a centimetre in these attempts.
- Each run uses a new directory. It writes `deflections.json`, the two actual deflections, and the delayed pairs. For a quick check use `--count 1`. For the first command without CTU use `--inspect` instead of `--out`.

[The follow-up training experiment](MISSING.md) recovered 22 of the lost catches without adding any players. Preserve the information about a real goalie when planning a shot. Check the unassisted player again against defenders.
