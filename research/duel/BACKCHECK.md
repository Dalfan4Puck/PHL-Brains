# Backcheck and escape

This is a second development study. The first draw and all its failures stand as recorded in [the original plan](DRAW.md). We won't replay it to optimize the new player. The new study is motivated by the gap between gaining more recoveries head on and struggling from behind in the first eight-game screen. The same pattern showed up in the original draw.

**Prediction.** If we teach the skater how the opponent can cross its path and give it time to commit to a skating line, it should interrupt more controlled carries after starting behind. Count the fraction of trailing starts with a direct interruption, including complete misses. Keep the previous [contact rules](DRAW.md). Report the safe emergency outcomes, actual half-second recoveries, time at speed, goals against and any cost on facing and close starts. For the attacker, look for more moving control under pressure outside pushes, without sacrificing initial holds, shooting, full moves and clean skating off the boards. Keep the unmodified wrist as a control.

Use the original training games and the original iteration games through G048. Only train with G001–040 except each eighth game. G049–058 are untouched by this study so far. The human games are public and the underlying network may know them. This is a check of development shifts. Use all 120 screen positions on both colours, one new process per shift in each condition, six seconds, live goalies. Within each comparison use the same opponents, poses and seeds. Keep the reference Student 6, the first Pressure defender, and the next trained defender against Student 6. Test protection against a fixed challenger. Choose from training and iteration alone. No minimum worthwhile effect set. Show paired intervals over the ten source games, which limit the precision.

Choose the best useful behavior by watching failure cases too. An increased number of taps with fewer recoveries does not settle the question of a better skater. A branch may still be useful in the next round of practice.

## Locked comparisons

We started the two references first and collected the first two challengers while training the wrist. We used the iteration results on G041–048 and the training diagnostics to choose the candidates. No comparison of the backcheck results informed these choices. There are no changes to the skater controls, starting positions or scoring between series.

| Series | Starting carrier | Starting defender | Comparison |
| --- | --- | --- | --- |
| chaseA | Student 6 | Student 6 | Reference |
| chaseB | Student 6 | Pressure | First defensive change |
| chaseC | Student 6 | Track | New skating against B, the main comparison |
| chaseD | Calm | Track | Wait for firm possession before a protection move, against C |
| chaseE | Student 6 | Parry | Add the late wrist only, against C |
| chaseF | Both | Both | Both skaters switch roles with Track, Calm and Parry. Descriptive against A |

Track learns from a skating model measured in practice. Parry adds a wrist trained with 720 constructed pursuit shifts alongside the unaltered practices. The 720 never enter a score. Check for more direct disruptions from behind without constant flailing, by looking at the sudden wrist reversals and unnecessary reaches as well as the result. In particular separate an emergency **clear without recovery** from an emergency **recovery**, as the former has been rare. These are additional diagnostics. The primary comparison stays B to C.

| File | SHA-256 |
| --- | --- |
| `screen.npz` | `a21e60822a1cda88295a5d9409684f49d9c9da2ea6740dd3cb6cc7bf1b16f8e6` |
| `press15.npz` | `68c884d425748107ba865490156525003823ebb6a6ea2235854e10c0fdde0cc6` |
| `quiet16.npz` | `4e78c252e3d123ac3e1127db5cf5e9a52a21140b6e63342bca4a5bcceb2ef9ed` |
| `parry17.npz` | `8e0183fd421cc59669b92f7dddf6d0fcaece2fc9e215bfbdd32b60ccbcd8ea47` |
| `both17.npz` | `a443e88f1a96a5a7088293b1f5f1ca8c94b3b121f2d360203221004b060a6cef` |

Use the [original weights](FROZEN.md) for Student 6 and Pressure.
