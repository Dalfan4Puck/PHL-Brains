# Keep the catch when the ice is empty

[The goalie check](LINEUP.md) found that removing distant players changed the way Night 3 caught a puck. We trained a small network to correct the visual representation when the skater is completely alone. We [predicted at least 20 catches in 60 attempts](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8228141002) and unchanged play with other players present.

## What the player learned

| Same 60 empty-ice starts, live puck observations | Night 3 | With the trained correction |
|---|---:|---:|
| Early controlled hits | 31 | 48 |
| Held the first hit for 0.50 s | 1 | **23** |
| Total movement with control | 5.34 s | 29.67 s |
| Blade responded to the correct side | 29/30 | 29/30 |
| Holds with the puck signal delayed 5 decisions | 0 | 20 |

The change restored 22 catches and lost none. On the first left deflection, G049-307-7, the skater reached backhand and kept it 0.63 s versus 0.16 s. Both still lost the right deflection. There are no scoring opportunities in this drill. We tried one network and selected its epoch by representation error on separate games. The 30 starting positions are a familiar development set and the two directions at each start are related.

The player does **not** need goalie positions at inference. The original visual encoder attends to the skater and other visible people. When its attention mask contains just the skater, the small network transforms that skater's final visual representation. The recurrent memory and action selection of the original brain run as usual. Nothing picks the side of a catch, commands the hands, or supplies simulated players.

In CTU we also played the first practice opening in each of 1v1, 2v2, 3v3, 4v3 and 5v5 for six seconds per condition. Red used Night 3 against the house team. **Every order, physics tick, puck and body sample matched exactly** over 3,000 paired ticks. All five scores were 0–0. This verifies isolation. This particular correction cannot make the player stronger in a populated match.

## Try it

Follow [sandbox setup](../../SANDBOX.md). Use this branch from the repository root. Skip any files already downloaded.

```powershell
gh release download incoming-1 -R Dalfan4Puck/PHL-Brains -p deflections1.npz -D local/response
gh release download night-3 -R Dalfan4Puck/PHL-Brains -p night-3-brain.npz -D local
gh release download perception-1 -R Dalfan4Puck/PHL-Brains -p percept1.npz -D local
python -m research.response.deflections --brain local/night-3-brain.npz --out local/base3
python -m research.response.deflections --brain local/night-3-brain.npz --correction local/percept1.npz --out local/corrected3
python -m research.response.check_lineups --brain local/night-3-brain.npz --correction local/percept1.npz --out local/populated
```

`--inspect` instead of `--out local/corrected3` checks the first command without the game. Each output directory must be new. The adapter file belongs to the exact base brain whose digest it contains. The training procedure is portable to other brains, but each needs its own evaluation.

## Train it

```powershell
gh release download level-1 -R Dalfan4Puck/PHL-Brains -p level-1.zip -D local
python -m research.response.missing local/level-1.zip local/night-3-brain.npz local/retrained.npz
```

The teacher sees the skater and the two measured goalies. The student sees only the same skater. Both come from the same frozen model. The loss is the difference between visual representations after the final attention block. There are 23,424 training moments in G059–G098, skipping G085–G089. On 2,214 validation moments from G099–G104, mean squared error fell from 0.1663 to 0.00861. No future movements or exam shifts enter the training targets. One CPU thread is enough for the 24 epochs.

The important next question is different. When a defender is present, can the player learn which part of the defender's movement affects the next contact and which parts to ignore? Use actual 1v1s with goalies to check that.
