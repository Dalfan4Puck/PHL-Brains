# Does the blade follow the puck?

**For normal solo pickups use a physical goalie.** [The lineup check](LINEUP.md) found that empty ice changes the neural skater’s behavior. The empty-rink numbers below measure sensitivity to missing players.

Try **Incoming**, a 1v1 research skater. Its reception model sees the current blade and puck, predicts how a collision will change their paths, and chooses a skating line and wrist motion together. After control, [Read](READ.md) carries and shoots. The underlying Pupil B neural policy, opponents and goalies are unchanged.

To label receptions for a neural skater, see [the teacher API and the follow-through experiment](TEACHER.md).

## Try a deflection without the game

From the repository root, use the [match Python environment](../../SANDBOX.md) with NumPy and CPU PyTorch. The inspection command needs no GPU, Puck installation or server. Download each set of numeric weights once. Skip any set already present. The loader verifies each file against its published digest.

```powershell
gh release download response-2 -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response
gh release download joint-1 -R Dalfan4Puck/PHL-Brains -p "turn0.npz" -D local/response
gh release download read-1 -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response
gh release download incoming-1 -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response
python -m research.response.deflections --inspect
python -m unittest discover -s tests -p "test_response*.py" -q
```

Each pair begins at the same measured skater pose and puck position with the same random seed. Change only the puck velocity by 2 m/s to the skater's left or right. The command reports how often this changes **the very first input**. Incoming changed hands in 23 of 30 pairs and feet in 16. That can tell you if the eyes and hands are connected. It cannot tell you whether either move worked.

## Try a standalone neural brain

Use this branch for `--brain`. A standalone skater needs only the deflection poses and a compatible inference file. It plays with the stored style, its own optional shooter and the Night input settings. The hash identifies the exact file. Skip downloads that are already present.

```powershell
gh release download incoming-1 -R Dalfan4Puck/PHL-Brains -p deflections1.npz -D local/response
gh release download night-2 -R Dalfan4Puck/PHL-Brains -p night-2-brain.npz -D local
python -m research.response.deflections --brain local/night-2-brain.npz --inspect
```

To play these same pairs in CTU, replace `--inspect` with `--out local/night-2-deflections`. Use a fresh directory for each brain. Night 2 changes the first hand command in all 30 pairs and its feet in 17. Compare clean pickups after contact before interpreting that result. A large correction can also push the puck away.

| Standalone Night 2 · 30 pairs | Current | Delayed |
|---|---:|---:|
| Blade farther right for a right deflection | 28/30 | 11/30 |
| Average separation | 67.6 cm | −1.2 cm |
| Controlled contact within 0.55 s | 32/60 | 30/60 |
| Same contact held for half a second | 1/60 | 1/60 |
| Seconds moving in control | 5.34 | 5.43 |

The first hand commands clearly differ, yet this skater loses almost every first pickup. It has a different base network, training history and style from Incoming. Test a change to a single brain before attributing that gap to any one part. Both start with empty recurrent memory.

## Isolate the effect of the extra controller

Use the four downloads at the top of the page for Incoming. The house player and Link also need the official house weights from match setup. You can alternatively download `phl-house-s5-v1.npz` from the [CTU S5 release](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-s5-v1) into `local/response`. The existing house loader verifies the digest.

```powershell
python -m research.response.deflections --brain local/night-2-brain.npz --with-incoming --out local/assisted
python -m research.response.deflections --variant house --out local/house
python -m research.response.deflections --variant link --out local/link
```

| Current puck · 60 deflections | Controlled hits | Clean pickups | Moving control | Correct blade direction |
|---|---:|---:|---:|---:|
| Night 2 alone | 32 | 1 | 5.34 s | 28/30 |
| Night 2 with Incoming | 59 | 42 | 39.43 s | 27/30 |
| House | 50 | 4 | 11.57 s | 26/30 |
| Link finish | 59 | 43 | 45.91 s | 30/30 |

The first two rows use identical weights, dice and stored style. The second adds reception, skating, carrying and shooting controllers to the same network. It made smaller corrections on average, 35.7 cm instead of 67.6 cm. With a five-decision delay it held 31 deflections. Six full pairs ran before a memory pause, then 24 after it. The initial poses and pucks matched the unassisted run to within 0.0001 in the recordings.

The last two rows use the native house player with its wrist substeps. Link uses the standard `Pair` interface and `Link("finish")`. The fixture has four poses but only one puck observation, so the house history repeats the first pose and the visible opening puck to fill missing rows. Every arm starts cold. These numbers measure how well a skater can recover from that reset, which can differ from receiving a pass during sustained play. The stronger skaters lose different pucks. Link and Night 2 with Incoming both held 30. Link alone held 13, the assisted Night player alone held 12 and both missed 5. These are outcomes visible only after play. A selector cannot look ahead to see which move succeeds.

A first movement alone cannot establish a good reception. Both reference skaters change a hand command in all 30 pairs.

## Play out the collisions

With your own local Puck B1692 and CTU S5 set up in the sandbox, run one pair first. Every output path should be new.

```powershell
python -m research.response.deflections --out local/one --count 1
python -m research.response.deflections --out local/deflect
python -m research.response.deflections --variant read --out local/deflect-read
```

For each start the game plays one unperturbed control, then a pair of deflections with either current or delayed puck information. In the delayed condition the skater sees the puck from the unperturbed run for the first five decisions, about 0.17 seconds. Its own body, stick and the physics remain live. After that it sees the real puck again. The skater chooses every input at 30 Hz for 1.2 seconds. The game records collisions at 100 Hz.

| Incoming in 30 pairs | Current | Delayed |
|---|---:|---:|
| Blade goes farther right on the right deflection after five decisions | 28/30 | 14/30 |
| Average separation along the original right axis | 34.8 cm | 0.1 cm |
| Controlled contact in the first 0.55 s | 59/60 | 56/60 |
| Same contact held for at least 0.50 s | 46/60 | 29/60 |
| Seconds moving in control | 42.30 | 37.08 |

These numbers compare **the same player with different information**. The initial prototype gave 46 and 29 clean pickups with slightly different totals for moving control. Small differences after the physics reset can grow through later contacts. See `deflections.json` for the seed and results of every pair. Contact requires a recorded impulse above 0.003 and custody at the same tick. A loss breaks the hold immediately. Moving requires 4 m/s. The blade check uses the original lateral axis and a 3 mm margin. The two directions within a pair share one start.

## Race the house skater

```powershell
python -m research.response --variant read --loose --out local/before
python -m research.response --variant incoming --loose --out local/after
python -m research.response.compare local/before local/after
```

The first player to make a controlled contact in the first two seconds wins the pickup. The new `won2s`, `lost2s` and `open2s` counters distinguish who got it first. `secured2s` counts wins held for another 50 ticks. The older `first` only checks if our player touched the puck in control in the first 0.8 seconds.

In the public runner, 15 loose starts were played for up to seven seconds each, using the designated red or blue skater of each opening. The same house skater and goalies were used. One change was made for this pair, adding the reception controller to Read.

| Development set | Read | Incoming |
|---|---:|---:|
| First control in two seconds, ours / theirs / neither | 9 / 1 / 5 | 10 / 1 / 4 |
| Our wins held for at least half a second | 6 | 6 |
| All seconds in control | 33.84 | 41.72 |
| Seconds moving in control | 29.67 | 37.56 |
| Continuous carries of at least two seconds | 3 | 8 |
| Opponent control, seconds | 3.48 | 1.70 |
| Shots / on target | 1 / 1 | 1 / 0 |
| Goals for / against | 1 / 0 | 1 / 0 |

Moving possession improved in nine starts, fell in four and tied in two. Three starts supplied most of the gain. In G071-18335, Red gathers at the boards and turns out with an extra 3.35 s moving. In G080-630, Red keeps the puck but loses speed and gives up 1.54 s of moving control. A goal can occur without a shot event at close range. Neither the game result nor the count of sustained first pickups improved here. These starts use the designated side of each opening, so this comparison cannot establish who wins a mirrored series.

For nine longer rushes repeat with `--rushes` and fresh output folders. In development Incoming moved with the puck for 40.03 s, up from 33.11 s for Read, but shots on target fell from 5 to 3. Neither scored. This is a tradeoff to work on.

For a matched test with Night 2, see [both sides of every loose 1v1](PAIRED.md).

## What to change

- [meet.py](meet.py) projects candidate skating lines and stick paths over the coming 0.30 s. Four learned predictors estimate impacts and remaining control from the free motion and inputs.
- [incoming.py](incoming.py) scores those paths at each decision. It yields to the carrier after a close reception and stays out of a shot already in progress. A close blade can still fool it into handing off too early.
- [deflections.py](deflections.py) owns the perturbation, held seed and common measurement. Keep these fixed in comparisons. A stronger candidate should keep more fast pucks without giving up shots in matches. Include examples that got worse.

There were 26,100 alternative physics rollouts from G001–G058. The network fit used 22,050 and validation used 4,050. The 30 starting snapshots come from G049–G058, selected near an approach. Each has four poses up to the decision, one puck and numeric sample coordinates. They contain no future actions. These are isolated right-handed practice starts with no opponent. Use the 1v1 and team tests before drawing conclusions about play against pressure. Keep the sealed exam separate.
