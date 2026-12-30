# Can the skater read a deflection and still turn with the puck?

[Did the commands actually change?](EVIDENCE.md) compares both colours, checks the tapes and groups openings by source game.

[Carry through a turn](CARRY.md) tests whether a turn learned from human players helps once the puck is under control.

[Did the blade win the puck?](CONTACT.md) compares the same controller with and without a learned possession estimate in traffic.

[Turning through the first pickup](TURN.md) covers a longer chase, the learned wall approach and their failure cases.

The first version gets more clean pickups. **Keep the existing game player.** In short 1v1s the same change lost moving possession and put the puck in its own net. A half-second catch alone is a poor selection rule.

## Play the same puck both ways

Set up [offline CTU](../../../SANDBOX.md) with your own installation, NumPy and CPU PyTorch. Run at the repository root. The published weights are small numeric arrays. No GPU or server is needed to play.

```powershell
gh release download night-4 -R Dalfan4Puck/PHL-Brains -p night-4-brain.npz -D local/response
gh release download incoming-1 -R Dalfan4Puck/PHL-Brains -p deflections1.npz -D local/response
gh release download sight-1 -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response
python -m unittest tests.test_response_sight -q
python -m research.response.sight catch raw --out local/night-catch
python -m research.response.sight catch soft --out local/sight-catch
```

Use fresh output folders. For a quick check add `--count 1`. Inspect `deflections.json` and the 100 Hz tapes. At G056-4562-8 the new wrist controls the two breaks for 1.07 and 0.94 seconds. Delay the puck signal for the first five decisions and those holds last 0.37 and 0.28 seconds. This example was selected afterwards. All 30 starts count equally, with two directions and one goalie each. Each trial lasts 1.2 seconds.

| First run | Touch | Clean catch | Moving control | Clean with delay |
|---|---:|---:|---:|---:|
| Night 4 | 48 | 22 | 28.22 s | 21 |
| Demonstrations only, earlier pilot | 56 | 28 | 33.02 s | 18 |
| Demonstrations plus outcome predictor, soft | 58 | 34 | 33.74 s | 25 |

[Clean](../deflections.py) requires early contact and a continuous half second of control. Paired resampling of the 30 starts gives a 95% interval of +1 to +23 clean catches and −1.73 to +12.89 seconds moving, comparing soft with Night 4. These are development data used to iterate. A second CTU run of the packaged soft player reproduced 58 touches, 34 clean catches and 25 with delay. Moving control was 33.58 seconds. Native resets differed slightly even at the first frame. Count contacts and time, and watch the losses.

## Check the turn

```powershell
python -m research.response.sight duel raw --out local/night-duel
python -m research.response.sight duel soft --out local/sight-duel
python -m research.response.sight duel mix --out local/mix-duel
python -m research.response.compare local/night-duel/focus local/sight-duel/focus
python -m research.response.compare local/night-duel/other local/sight-duel/other
```

All 15 loose-puck starts in [the development list](../__main__.py), both sides, seven seconds or a goal. Same seed, house opponent and goalies. Two outcome-based variants plus the earlier imitation pilot were tried. Counts below sum both sides. The primary comparison is **soft against raw**.

| Player | Half-second holds from first contact | Moving control | Opponent control | Carries of at least 1 s | Shots | On target | Goals |
|---|---:|---:|---:|---:|---:|---:|---:|
| Night 4, raw | 14 | 49.29 s | 17.09 s | 23 | 0 | 0 | 0–0 |
| Earlier pilot | 10 | 36.02 s | 16.20 s | 9 | 1 | 0 | 0–0 |
| Soft | 18 | 46.83 s | 12.67 s | 21 | 0 | 0 | 0–1 |
| Mix | 16 | 38.82 s | 15.90 s | 13 | 2 | 1 | 0–1 |

At G063-6445 on the other side, soft gained 3.39 seconds moving. At G064-7571 on the other side it lost 2.79 seconds. Watch blue at G080-23572 in particular. Its last touches at 5.06–5.09 seconds send the puck past its own goalie. Returning control near the goal came too late in mix as well.

## What changed

1. Three small networks read the actual puck, blade, relative motion, body turn, hand, board clearance and current skating command. They predict wrist commands for the current and next few decisions. All come from the current observation. The main skater handles positioning, threats and shots.
2. In private practice the same incoming puck was tried 15 ways, including the unmodified prediction. Each trial ran eight tenths of a second through CTU. A pair of networks learned to predict control at several horizons from the present situation and a proposed command. Future positions, hits and possession enter only as training targets. See [labels](fit_value.py).
3. During play, [the wrist](steer.py) compares small changes in timing, pitch, yaw and roll at 30 Hz, favors agreement between predictors and bounds each step. Soft returns to Night 4 gradually as the puck stays near. Mix compares the original command too and leaves very fast pucks and the defensive crease to the original policy. Both respect an active shot. There is no simulation call in inference.
4. The extra predictor has **no goalie, net, teammate or rival input**. Its data cover a single skater. A teammate or a goalie's reaction can reverse the value of a good first touch. Its next test should be whether a skater can carry through a turn and choose a safe outlet under pressure.

## Refit

For demonstration data download the three level archives below. For incoming pucks use the [public training packs](../../replays.py) to populate `local/arrays` for G001 through G040. The commands regenerate the pilot on CPU. Collection of practice attempts needs CTU. Training fits use the indicated files only. Keep raw practice output under `local/`.

```powershell
foreach ($i in 1,2,4) { gh release download "level-$i" -R Dalfan4Puck/PHL-Brains -p "level-$i.zip" -D local/matches }
python -m research.response.sight.collect local/matches local/feel.npz
python -m research.response.sight.fit_wrist local/feel.npz local/nerve1.npz 3
python -m research.response.sight.starts local/arrays local/practice_offer1.npz 40
python -m research.response.sight.roll local solves 15 522
python -m research.response.sight.fit_value local/solves local/value1.npz 420 2 cpu 2000
```

The first fit used 420 completed starts in filename order. The collector wrote them in random order. The training script fixes that same subset by seed, with 376 for learning and 44 for validation, split by game. A local refit from the stored attempts reproduced every weight in both predictors. New CTU trajectories can differ. When comparing your own refit, put both local models, the brain and the deflection file in the weights folder, then pass `--refit`. Keep the public reference files separate.

The demonstrations include 50,387 training rows and 13,086 validation rows. Games from G095 onward are held back for wrist validation. Game numbers, times, true collision flags and future movement are excluded from player inputs. The public challenge and exam starts are excluded from the new incoming puck practice. All numbers here describe local practice.
