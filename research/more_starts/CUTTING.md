# What to cut for each start

One row of [starts.csv](starts.csv) is one start. `game`, `shift` and `offset` name the **launch tick**, the first live tick, in the numbering of the public packs. The history is the 33 ticks before it. `puck_x_mm`, `puck_y_mm` and `puck_z_mm` are the puck at the launch tick, so you can see that you found the right moment. Keep the recorded ticks as they are. In the packs and in today's starts they are 3 or 4 physics steps apart, usually in the order 3, 3, 4.

## Arrays

| Array | For 240 starts | What it holds |
|---|---|---|
| `b` | 240, 34, 10, 48 float32 | Every player on every tick. The last tick is the launch |
| `f` | 240, 34, 12 float32 | The puck on every tick |
| `spin` | 240, 7 float32 | Puck rotation x y z w and turning speed x y z, at the launch only |
| `roles` | 240, 10 int8 | Always 1 1 2 2 3 1 1 2 2 3. Forward 1, defender 2, goalie 3 |
| `focus` | 240 int64 | The slot of the skater on the puck, column `focus`. In 5v5 the game only checks that he is on the ice. Smaller formats always keep him |

Compressed, that is about 40 kB a start and 10 MB in all.

**Slot order.** Slots 0–4 attack toward +z and 5–9 toward −z. Put the two forwards first, then the two defenders, then the goalie. Inside each pair the skater nearer the puck comes first, so slots 0 and 5 are the tested forwards. All 24 current starts follow this. `red_slots` and `blue_slots` give the pack slots in that order. At the puck drop the forwards stood 3 or 4 m behind the middle line and the defenders 13 m. If the recording names positions, compare them. If one differs, trust the recording and tell us, because then our rule is wrong.

### Columns of `b`

| Column | Meaning |
|---|---|
| 0, 1, 2 | Side 1 or −1, stick hand 1 or −1, goalie 0 or 1. The same on all 34 ticks |
| 3 | Fallen. Must be 0, because the game cannot restore a fall |
| 4–6, 7–10 | Body position x y z, body rotation x y z w |
| 11–13, 14–16 | Body velocity, body turning speed |
| 17, 18 | Stamina 0 to 1, movement speed |
| 19, 20, 21 | Sprinting, sliding, stopping |
| 22–24, 25–28 | Stick position, stick rotation x y z w |
| 29–31, 32–34 | Stick velocity, stick turning speed |
| 35 | Blade notch, −4 to 4 |
| 36, 37 | Skating keys left/right and back/forward, −1, 0 or 1 |
| 38–41 | Nothing in the code names them. Zero is fine |
| 42, 43 | Goalie left and right pad extended |
| 44, 45 | Goalie left and right pad state, 0 to 2 |
| 46, 47 | Puck contacts. Zero |

[The host](../../phl_brains/ctu/host/Lineup.cs) does not read columns 3, 18, 38–41 or 44–47 when it loads a start. Lengths are metres, speeds metres per second, turning speeds radians per second. Rotations need length 1 within 0.005.

### Columns of `f`

Column 0 counts −33 to 0. Columns 4–6 are the puck's position and 7–9 its velocity. Columns 1 and 3 must not change during the history. Set them and columns 2, 10 and 11 to zero, as in today's file.

## Without the recordings

`python -m research.more_starts.rebuild --out local/starts.npz` writes all five arrays from the public packs. The runner's own start check accepts all 240.

The packs lack only the lean and height of the body, the shaft of the stick and the puck's spin. The script estimates the first three with rules fitted on D01–D06 and the play the game simulated after them. With each start left out of its own fit, the blade is right to a millimetre. The top of the stick is usually 3 cm off, and 16 at worst. In 800 poses from simulated play it is usually 2 cm off, and 58 at worst. The puck lies flat and does not spin.

After a rebuilt D01–D06 the house players pressed 99.8% of the same keys in the first second. With the launch pose simply repeated as history it was 94.8%. That test needs the match setup: add `--house`.

In the game, D01–D06 [start the same way](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8178543503) as the recorded poses and drift apart after about a second. Look at A071 before you use the banks. One red player holds his blade 3.2 m up, higher than anything the rules were fitted on.

## A new benchmark version

The runner is frozen, so new starts mean a new version. These places change:

1. `phl_brains/ctu/openings.npz`. Add the new rows after the current 24, so the old IDs keep their rows. Solo starts, drills and `match verify` all use D01–D06.
2. `phl_brains/ctu/assets.py`. `POSES` is the SHA-256 of that file. `tools/frozen.txt` lists it too.
3. `phl_brains/ctu/openings.py`. Add the new IDs to `ALL`. `KINDS[j % 6]` names a start by its place in the list, which is wrong for new ones. Store a label such as "loose, own third".
4. `phl_brains/ctu/cli.py`. Add `--set` choices for the banks if you want them. `--starts` already takes any ID in `ALL`.
5. The runner's digest covers all Python in `ctu`, so it changes. `progress/collect.py` and `tools/check_repo.py` compare it with the published runs. Those need to keep their own version, and the new one needs its own baseline.
6. `tests/test_match.py` and the pages that count 24 starts.

`match compare`, `match audit` and `progress/collect.py` take at most 24 starts a run. Column `series` splits each bank into five runs of 24 with the same mix. `evidence series` pools them, and it already treats IDs that do not begin with D as fresh starts. Decide how many series you will play before you look at the first one.

## How long is it?

**Unknown.** The project has not published how long a shift takes. Only the players' decisions can be timed without the game. `python -m phl_brains match verify --full` makes 1,680 ticks of them. One slow, shared processor core needed 37 seconds of computing and 50 seconds on the clock. A bank is 240 shifts of up to 900 ticks, so the decisions alone take about 1.3 to 1.8 hours there. The game's physics and start-up come on top. Comparing two brains takes two runs of the bank.
