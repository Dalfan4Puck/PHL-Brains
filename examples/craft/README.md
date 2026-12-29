# A wrist you can give to a skating bot

**Touch** reads the puck, blade, body and skating request 30 times a second. A network imitates a human carry. A second network checks whether a slight change of pitch or yaw would make contact in the next 30 or 40 ms. After a likely touch, the first network gets six decisions to finish the movement.

[Train both models on CUDA](TRAIN.md) · [Results and two contrasting plays](../../research/turns/README.md) · [Controls](../../REFERENCE.md) · [Pulse and the shooter](../pulse/README.md)

[Watch Touch play 1v1 against Gather](https://dalfan4puck.github.io/PHL-Brains/entries/inside-touch.html?shift=8&time=11.4) · [Compare three skating approaches and run the full forward](../../research/entries/README.md)

## Try it without the game

Install NumPy. These commands work from the repository root. The recordings and weights are already here.

```sh
python -m pip install numpy
python -m research.turns.run
python -m research.turns.run --check-wrist 3
python -m research.turns.run --solo --away
```

The first command after installation reads the recorded CTU turns toward the goal against a moving rival. The next steps both new hands through the first three starts, using the same observed positions and skating keys. Try 243 for all 93,312 wrist decisions. The last one looks at turns away from the goal with no rival. A replay of saved observations checks the decisions. **New physical outcomes require the game**.

## Plug in your feet

```python
from examples.craft.wrist import Wrist, start

hands = Wrist("touch")  # reuse this for the whole trial
state = start((previous_right, previous_ahead), (roll, pitch, yaw))
# Once per decision, with x from the public sensors and your intended skate keys
keys = (strafe, drive, sprint, pivot, brake)
(roll, pitch, yaw), state = hands.step(x, keys, state)
```

The previous direction is the prior pair of `attack_right` and `attack_ahead`. Use the current pair on a cold start. Initialize from the actual last wrist request and keep a separate state per skater. Keys are in game order, without mirroring. Hold the output for the next 3, 4 or 3 physics ticks. Reach and Touch only read the first 41 sensor fields and these keys. The other two options use the full observation for Pulse.

| Name | What you get |
|---|---|
| `pulse` | [Active transfer](../pulse/transfer.py) with the original seven options |
| `reach` | Four neural networks predict the next movement for ten possible destinations and blade sides. They choose one intent and can keep it for six decisions |
| `delay` | Pulse for six decisions, then Reach |
| `touch` | Reach with a five-network contact model. It evaluates 25 small adjustments including leaving the request alone |

The wrist is for a controlled carry. Your coach chooses when to retrieve, carry, pass or shoot. [wrist.py](wrist.py) keeps the previous direction, arm and timing. [hands.py](hands.py) estimates blade geometry in the skater's own frame. [contact.py](contact.py) compares adjustment options and penalizes large changes and model disagreement. Each request, including the first, changes roll by at most one step, pitch by 11.5° and yaw by 17°. Keep those limits on the way **out** too. Returning directly to another motor can produce a large jump.

These are local Python experiments. The league accepts the smaller data-only brain format. This module needs no account or server.

## Run new turns

After the [local CTU setup](../../SANDBOX.md) for B1692 with CTU 0.6a-b1127 S5, use a new folder.

```sh
python -m research.turns.run --play local/first-turn --offset 14 --count 1
python -m research.turns.run --play local/four-wrists --count 243
```

The offset counts from zero. The first example repeats start 15. The second runs 7,776 trials and checks 1,049,760 physics ticks including the settling time. It uses two consecutive local sessions in collection order. Results go to `local.npz` under the new folder. Even the same inputs can diverge slightly after a reset. Keep both sides of a comparison, watch the largest differences and report how many drifts you excluded. [practice.py](practice.py) takes a `make(name)` factory if you want to try another wrist in one slot. The comparison with the published actions should then show differences.

## Read the data

```python
from examples.craft import pairs

d = pairs.data()                 # checks file hash, shapes, types and finite values
q = pairs.clocks(d)
i, j, k = 14, 31, 6              # start 15, sharp other-side turn with defender and Touch, 200 ms in
print(d["test"][j], d["obs"][i, j, k])
print(q["rate_before"][i, j, k], q["close_before"][i, j, k])
print(q["custody_ms"][i, j, :20])  # evaluation only
```

The first two axes are **243 starts × 32 trials** unless noted. Each start comes from a published training game. Numeric arrays contain no names, account IDs, game assets or private entries.

| Field | Meaning |
|---|---|
| `game`, `players`, `puck`, `pre`, `defense` | Per start. Training pack game number, four poses of two skaters, puck position and velocity, previous direction, 24 estimated rival requests. Only the lab receives the reset and rival sequence |
| `test` | Per trial. Route 0/1 is gentle into/away from the stick side, 2/3 is sharp into/away. Second number 0 solo or 1 rival. Third number indexes `pairs.NAMES` |
| `arm`, `obs`, `move` | Starting roll, pitch, yaw. Then 24 samples of the first 41 public sensor fields and eight requests, in SDK order. Each observation precedes the request |
| `angle` | Radians turned during each interval, positive toward the stick hand. A result of the request |
| `custody`, `near`, `tap`, `back`, `fore`, `rival`, `poke` | 80 binary ticks. Our [control](../../phl_brains/ctu/score.py), close enough, touch, backhand touch, forehand touch, rival control, rival touch |
| `q["rate_before"]`, `q["close_before"]` | Radians per second from the last two observed headings and ms of consecutive close readings through now. Both start at zero. These can be computed by the player |
| `q["rate_after"]`, `q["custody_ms"]`, `q["near_ms"]`, `q["tap_ms"]` | After each interval or tick. Actual measured rate and consecutive durations in ms, for evaluation only |

A moving player can keep the puck between taps. The close clock requires adjacent close readings and never credits time before the first. A tap lasts only while the measured contact meets the impulse threshold. The custody estimate can persist for up to 300 ms after an uncontested touch while proximity, speed, obstruction and skating checks still pass. Keep these clocks separate.
