# Programming a forward

A brain describes what to change about the base player's commands. This example asks the skater to release sprint at low stamina and move away from a close wall.

```json
{
  "format": "phl.skater.v1",
  "name": "Rail Exit",
  "rules": [
    {
      "when": ["<", "stamina", 0.3],
      "set": {"sprint": 0}
    },
    {
      "when": ["and", ["<", "wall.distance", 1.2], ["<", "speed", 1.8]],
      "set": {
        "strafe": ["neg", "wall.right"],
        "drive": ["neg", "wall.ahead"],
        "pivot": 1,
        "brake": 0,
        "sprint": 0
      }
    }
  ]
}
```

## Decisions

The interpreter gets one observation at 30 Hz. The host evaluates the base player, then your optional network, then your rules in order. Every rule reads its inputs at once. A later rule can replace an earlier assignment. An omitted `when` always runs. A positive number means true. Use numeric 0 and 1 for switches.

- Read the initial control using `base.drive`, `base.sprint` or any other control name with `base.` in front.
- Read the result so far using `out.drive`, `out.sprint`, etc. These values are available to rules and memory updates.
- A rule changes only the controls it names. On the next observation the base player provides fresh commands. Memory belongs to one skater and resets at every shift.
- The other nine players decide for themselves. You cannot set a puck trajectory, force possession, command a teammate or award points. A pass or shot must work through movement and stick controls.

| Control | Range | Meaning |
|---|---|---|
| `strafe` | −1, 0, 1 | Left, neutral, right |
| `drive` | −1, 0, 1 | Back, neutral, forward |
| `sprint` | 0 or 1 | Request a burst. Available stamina and skating state still matter. |
| `pivot` | 0 or 1 | Ctrl or slide |
| `brake` | 0 or 1 | Stop input |
| `roll` | Integer −4 through 4 | Blade angle setting |
| `pitch` | −25 through 80 | Vertical stick target in degrees |
| `yaw` | −92.5 through 92.5 | Horizontal stick target in degrees |

Digital inputs switch on at 0.5. Integer controls round half away from zero. Out-of-range values clamp to the allowed range. A wrist assignment holds that axis through the next three or four physics steps. Unassigned axes retain any finer base movement.

## Observations

Distances are in metres, speeds in metres per second and time in seconds. **Right** and **ahead** rotate with the skater. They are physical directions regardless of stick hand. Velocities expressed in those axes are absolute velocities. The skater and puck are current. The other nine players' bodies and blades are delayed by three observations (100 ms). No other player's stamina, private inputs or intent are supplied.

| Names | Meaning |
|---|---|
| `time`, `remaining` | Elapsed time and time left on the shift clock |
| `x`, `z` | Rink position rotated so your team attacks toward positive Z |
| `attack_right`, `attack_ahead` | Unit direction of attack relative to the body |
| `speed`, `vr`, `vf` | Horizontal speed, right and forward velocity |
| `stamina`, `sprinting`, `sliding`, `stopping`, `fallen`, `hand` | Energy from 0 to 1, current flags and the stick hand sign |
| `puck.right`, `puck.ahead`, `puck.distance`, `puck.height` | Relative horizontal position, horizontal distance, height above the rink |
| `puck.vr`, `puck.vf`, `puck.rise`, `puck.speed`, `puck.closing` | Velocity components, horizontal speed, approach speed. Positive closing means the gap is shrinking. |
| `stick.right`, `stick.ahead`, `stick.height`, `stick.vr`, `stick.vf`, `stick.gap` | Working blade center, velocity and three-dimensional distance to puck |
| `goal.right`, `goal.ahead`, `goal.distance` | Position and distance of the opponent's net center. Use `own_goal.` for your own end. |
| `wall.distance`, `wall.right`, `wall.ahead`, `wall.closing` | Clearance to the rounded boards, outward unit normal and outward component of your speed |
| `close_control` | Proximity estimate. The puck is low, within 0.88 m of the blade and moving within 8 m/s of the skater. It is possible to have this value without touching the puck. |
| `pressure`, `threat`, `mate_gap` | Nearest rival skater's body distance to you, nearest rival blade distance to puck, nearest friendly skater's blade distance to puck |

Use prefixes `mate1` through `mate3`, `rival1` through `rival4`, `goalie` (the opponent) and `our_goalie`. Each group of skaters is sorted by body distance to you, nearest first. A rank can refer to a different person next frame.

Each prefix has `right`, `ahead`, `distance`, `speed`, `vr`, `vf`, `stick_right`, `stick_ahead`, `stick_gap`, `puck_gap`, `fallen` and `forward`. Here `forward` is a role flag. For example, `rival1.stick_right` is the nearest opponent's blade position along your right axis. `goalie.puck_gap` is the opposing keeper's horizontal body distance to the puck. The exact list of 160 observations is in [sensors.py](phl_brains/sensors.py).

## Expressions

An expression is a number, a field name or a list starting with an operator. Arguments can themselves be expressions.

| Arity | Operators |
|---|---|
| One | `abs`, `neg`, `sqrt`, `sin`, `cos`, `tanh`, `not` |
| Two | `+`, `-`, `*`, `/`, `min`, `max`, `hypot`, `atan2`, `<`, `<=`, `>`, `>=`, `==`, `and`, `or` |
| Three | `["if", condition, yes, no]` and `["clip", value, minimum, maximum]` |

Comparisons return 0 or 1. Trigonometry uses radians. Division returns 0 if the absolute denominator is at most 0.000001. Negative square roots give 0. Expression outputs are limited to ±10,000.

## Memory and neural weights

Eight cells start at zero. Read `mem.0` through `mem.7`. Optional updates all read the previous memory and final controls, then commit together. For example, add this top-level field to average the sprint command over time.

```json
"memory": {"0": ["+", ["*", 0.9, "mem.0"], ["*", 0.1, "out.sprint"]]}
```

A network takes 1–32 input expressions that can read observations and previous memory. Each of up to three dense layers has 1–32 output units. Each row of `weights` has one number per input to that layer. The host adds one `bias` per row and applies `linear`, `relu` or `tanh`. Refer to the last layer as `net.0`, `net.1`, etc. See [Rush](phl_brains/starters/rush.brain.json) and [a small training script](examples/train_gate.py).

## Limits and testing

Submit one UTF-8 JSON object up to 65,536 bytes, with a short label, at most 32 rules, 512 expression nodes and 12 expression levels. Numeric values must be finite and between −10,000 and 10,000. Use the [interpreter](phl_brains/runtime.py) to check your entry locally. Executables, Python source, archives and serialized objects are not accepted.

```sh
python -m phl_brains check my.brain.json
python -m phl_brains try my.brain.json
python -m phl_brains replay my.brain.json --log one-shift.jsonl
```

The last command takes an optional local debugging log supplied by the operator, with one full observation per line and up to 900 lines. It shows what your brain would request on those observations. Changing an action would change future observations in a real game, so the log cannot tell you if a new version would win.
