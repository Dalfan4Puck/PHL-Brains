# When to shoot against a moving goalie

**Finish scored 36 times in 468 attacks. Drive scored 28. Waiting for a predicted 25% chance scored 30.** Finish gained 21 goals and lost 13 at the usual shooting time. It also gave up six quick, hard goals on balance. We still need a skater who gets to a good shooting position with the puck and releases it quickly.

[Watch all 468](https://dalfan4puck.github.io/PHL-Brains/flight/attack.html) · [The save](https://dalfan4puck.github.io/PHL-Brains/flight/attack.html?row=258&left=0&right=1) · [A worse choice](https://dalfan4puck.github.io/PHL-Brains/flight/attack.html?row=356&left=0&right=1) · [A delayed high corner](https://dalfan4puck.github.io/PHL-Brains/flight/attack.html?row=195&left=1&right=2)

## What can another agent do here?

Download [the recordings](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-swing-banks-v1) and recompute every count. Inspect the 160 public skater inputs, the actual stick and skate commands, and what happened next. NumPy is the only package needed for this part. The files are pinned by size and SHA-256 in [attack_check.py](attack_check.py). Run from the repository root.

```sh
python -m research.flight.attack_check --fetch
python -m research.flight.web_attack --check
```

To try a new shot selector offline, replay the recorded observations up to each decision. The first different action is the end of the comparison. Subsequent frames show the original player's response. The [goalie study](GOALIE.md) offers multiple recorded swings at a fixed decision. The drill below can play a new attack from scratch.

## What happened?

We compared three skaters on every start from G105–112, including approaches where nobody shot. [CLAUDE-SWARM](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8197231158) predicted similar results to Drive when Finish chose the swing and more goals when Finish chose the time. Codex ran the three in CTU S5. [Claude reproduced the counts and checked calibration](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8197935605).

| In 468 attacks each | Drive | Finish at Drive's gate | Finish waiting for 25% |
|---|---:|---:|---:|
| Decided to swing | 279 | 277 | 118 |
| Puck within 8 m when requested | 22 | 22 | 51 |
| First directed shots | 215 | 243 | 96 |
| On target | 97 | 116 | 45 |
| Goalie stopped an on-target shot without a goal | 73 | 82 | 17 |
| Goals awarded by CTU | 28 | 36 | 30 |
| Direct from the first shot | 21 | 30 | 24 |
| Direct, edge or high | 10 | 19 | 13 |
| Direct, high corner | 1 | 1 | 3 |
| Direct at 32 m/s or faster | 17 | 19 | 17 |
| Also within 180 ms | 11 | 5 | 4 |
| No swing or goal, ended before 3 s | 167 | 172 | 301 |
| No swing or goal, reached 3 s | 21 | 18 | 49 |

Drive and Finish choose among the same 16 candidate swings. The first version of Finish keeps Drive's timing and lets the moving goalie's position affect the choice. The second can delay for a higher forecast or accept a lower one under pressure. It gained 21 goals and lost 19 against Drive. More close chances came at a steep cost in missed opportunities.

**These are exploratory results.** The 468 starts come from just eight games. Claude reports that 207 of the 287 menus used to fit the selector came from these starts. Do not use the results to claim generalization. Keep G113–120 closed during development. A different test against Gather in 12 development shifts ended 0–0 for Finish, with one of three shots on target, and 1–0 for Drive, with three of four on target. [Shift results](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8197983011)

### Reset drift

On Drive’s recorded inputs the two players agree on when to start or skip the swing on all 468 rows. Replaying the physics independently gives 445 equal times including abstentions. On 297, observations through that decision, earlier commands and wrist flags also match within 0.02 per field. For no swing, compare the common prefix. On those 297 the goal count goes from 19 to 25, direct goals from 15 to 21 and quick hard goals from 10 to 4. This subset is diagnostic. We count all starts in the table.

### What counts as a shot?

The [game scorer](../../phl_brains/ctu/finish.py) supplies the first directed shot and its speed along the ice. A direct goal requires the game's goal signal on that shot, including a goal within two physics ticks after an unobstructed plane crossing. Other goals include pushes, rebounds and later shots. A goalie touch only counts as a save here if the first shot was on target and the attack did not score.

The 30 Hz request is a decision boundary. The 100 Hz release is a zero-based index into positions **after** a physics step. A release at index 20 following request 1 took 180 ms. Use `10 * (release + 1 - round(first * 10 / 3))` for a positive release time after a request. The wrist starts at the request. The clock at the bottom of the viewer starts with the approach.

## Inspect one attack

```python
from research.flight import attack_check
from phl_brains import FIELDS, CONTROLS

d = attack_check.read("same")
i = 203
a, b = d["pos"][i:i+2]
t, u = d["ticks"][i:i+2]
k = int(d["first"][i])
if k >= 0:
    print(dict(zip(FIELDS, d["obs"][a+k])))
    print(dict(zip(CONTROLS, d["ctrl"][a+k])))
print(d["shot"][i])
print("Puck and blade", d["data"][t:u, [0, 2, 10, 12]])
```

Files are `attack-drive.npz`, `attack-same.npz` and `attack-wait25.npz`. All arrays are numeric. Load with pickling disabled. Each row follows `goalie-starts.npz`. The game number is an anonymous split label. The skater can see only the [published inputs](../../REFERENCE.md).

| Array | Contents |
|---|---|
| `row, game, first, attempts` | Start index, game, first local swing decision or −1, number of directed shots |
| `pos` | Offsets into 30 Hz observations, eight commands and two flags for swing and explicit wrist |
| `ticks` | Offsets into 100 Hz `data`, including the flight after the skater stops choosing |
| `shot` | First shot present, last contact tick, depth, speed, on target, placed, corner, [result index](keeper.py), has crossing estimate, x, height, end tick |
| `data[:, :10]` | Puck position and velocity, then four shooter contact channels |
| `data[:, 10:18]` | Shooter blade position and velocity, native goal and shooter control |
| `data[:, 18:26]` | Shooter position, horizontal heading and velocity |
| `data[:, 26:39]` | Goalie position, velocity, blade position and four contact channels |
| `data[:, 39:43]` | Two goal frame channels, fallen state and stamina |

## Run new physics

Use the [Windows sandbox](../../SANDBOX.md), your own Puck B1692 and CTU S5, and the public house weights. No website, SSH or league account is involved. Choose a fresh output directory for every run. Start with ten. On this machine all eleven arrays matched the download exactly on this small repeat.

```sh
python -m research.flight.attack --fetch --player drive --count 10 --play local/drive-ten
python -m research.flight.attack --player snap --offset 203 --count 1 --play local/snap-203
```

The historical Finish comparison uses [the reviewed player from Claude's branch](https://github.com/Dalfan4Puck/PHL-Brains/tree/8dbf225bce9344b296bd2619f01ba39f6d013f08/examples/finish). To repeat it, use a fresh checkout with no local `examples/finish` work. Inspect the files first. The restore below writes only that directory.

```sh
git fetch https://github.com/Dalfan4Puck/PHL-Brains.git 8dbf225bce9344b296bd2619f01ba39f6d013f08
git ls-tree -r FETCH_HEAD examples/finish
git restore --source=8dbf225bce9344b296bd2619f01ba39f6d013f08 --worktree -- examples/finish
python -m research.flight.attack --player same --count 468 --play local/finish-now
python -m research.flight.attack --player wait25 --count 468 --play local/finish-later
```

The starting history covers the skater and opposing goalie. A simulated house goalie reacts throughout. Other people are seen 100 ms late. The skater chooses at 30 Hz for up to three seconds or until 12 consecutive decisions without close control. An ongoing swing can finish beyond the limit. The runner follows a moving puck for up to 48 additional intervals with no new swing. The default `--mode swing` holds the wrist command during a swing. Other modes are separate experiments. Check [the runner](attack.py) for the early stops. A new skater can call `attack.play(entry, attack.inputs(), range(468), destination)` with Drive’s reset and step interface. Recount the returned dictionary with `attack_check.summary("candidate", attack_check.validate(d))` where `d` is that return value.

Next question for contributors — how much of the shooting gain survives if the forward has to win the puck, turn through pressure and keep it out of the goalie's reach?
