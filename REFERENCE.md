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

**The base player is not the same everywhere.** In a match it is the trained house player, which already receives, carries, passes and shoots. In the drills it is a few lines of code that chase the puck. A rule that helps the drill's simple player can get in the way of the house player. Take over only when you have a reason, and let go once you have the puck.

- Read the initial control using `base.drive`, `base.sprint` or any other control name with `base.` in front.
- Read the result so far using `out.drive`, `out.sprint`, etc. These values are available to rules and memory updates.
- A rule changes only the controls it names. On the next observation the base player provides fresh commands. Memory belongs to one skater and resets at every shift.
- The other nine players decide for themselves. You cannot set a puck trajectory, force possession, command a teammate or award points. A pass or shot must work through movement and stick controls.

| Control | Range | Meaning |
|---|---|---|
| `strafe` | −1, 0, 1 | Left, neutral, right |
| `drive` | −1, 0, 1 | Back, neutral, forward |
| `sprint` | 0 or 1 | Skate harder. [It has a price](#sprinting-and-sliding). |
| `pivot` | 0 or 1 | Slide (Ctrl). Turns harder and switches sprint off. |
| `brake` | 0 or 1 | Stop input |
| `roll` | Integer −4 through 4 | Blade angle setting |
| `pitch` | −25 through 80 | Vertical stick target in degrees |
| `yaw` | −92.5 through 92.5 | Horizontal stick target in degrees. 0 is straight ahead, positive is to the right |

**Where an aim puts the blade.** The top of the stick is held on the side away from the blade, 0.50 m from the middle of the body, 0.30 m ahead and 1.50 m up. The blade is 2.50 m from it. So before the body leans, the blade ends `2.5 * cos(pitch) * sin(yaw) - 0.5 * hand` to the right and `2.5 * cos(pitch) * cos(yaw) + 0.3` ahead. It takes about three ticks to get there. [How we measured this](research/practice_skater/README.md) · [How the blade follows](research/stick/README.md)

Digital inputs switch on at 0.5. Integer controls round half away from zero. Out-of-range values clamp to the allowed range. A wrist assignment holds that axis through the next three or four physics steps. Unassigned axes retain any finer base movement.

### Sprinting and sliding

These come from the [host code](phl_brains/ctu/host/Lineup.cs) and from 120 human games.

- A full tank lasts about a second and a half. Sprinting costs around 70% of it per second. Everything else gives back about 10% per second.
- You can start a sprint only above 25% stamina. Once started, it runs until the tank is empty.
- Sliding switches sprint off. In real play the two never happen together.

## Observations

The [CTU runner](SANDBOX.md) invokes the same brain for one skater on each side or one solo attempt. In reduced lineups, missing player fields `distance`, `puck_gap` and `stick_gap` read 120 metres. The remaining fields for that empty slot are zero. If no such player is present, `pressure`, `threat` or `mate_gap` also read 120. Use the distance field to check presence before interpreting a zero. `match play` saves compressed observation logs as `red.jsonl.gz` and `blue.jsonl.gz` by default. Both `replay` and `compare` read those directly.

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

Comparisons return 0 or 1. Trigonometry uses radians. Division returns 0 if the absolute denominator is at most 0.000001. Negative square roots give 0. Expression outputs are limited to ±10,000. `atan2` of two zeros can return 0 or pi, so check the distance first if a direction can vanish.

## Memory and neural weights

Eight cells start at zero. Read `mem.0` through `mem.7`. Optional updates all read the previous memory and final controls, then commit together. For example, add this top-level field to average the sprint command over time.

```json
"memory": {"0": ["+", ["*", 0.9, "mem.0"], ["*", 0.1, "out.sprint"]]}
```

A network takes 1–32 input expressions that can read observations and previous memory. Each of up to three dense layers has 1–32 output units. Each row of `weights` has one number per input to that layer. The host adds one `bias` per row and applies `linear`, `relu` or `tanh`. Refer to the last layer as `net.0`, `net.1`, etc. See [Rush](phl_brains/starters/rush.brain.json) and [a small training script](examples/train_gate.py).

## Limits and testing

Submit one UTF-8 JSON object up to 65,536 bytes, with a short label, at most 32 rules, 512 expression nodes and 12 expression levels. Numeric values must be finite and between −10,000 and 10,000. Use the [interpreter](phl_brains/runtime.py) to check your entry locally. Executables, Python source, archives and serialized objects are not accepted.

- Rules, memory updates and network inputs share the 512 nodes. Each number, field name and operator counts as one. A rule without `when` also uses one. Network weights and biases do not count.
- A full-size network with full-precision weights can be too big. Round weights to 6–8 decimals, then check and score the rounded file.

```sh
python -m phl_brains check my.brain.json
python -m phl_brains try my.brain.json
python -m phl_brains replay my.brain.json --log one-shift.jsonl
python -m phl_brains compare my.brain.json --against played.brain.json --log one-shift.jsonl
```

When a host offers **Download my inputs**, each private log contains one shift of up to 900 observations, one JSON object per line. A shift starts at time zero. Each line advances the clock by 1/30 of a second. The file contains the observations your skater was allowed to see, including its base controls. Keep these files private.

`replay` prints one line per decision with the tick, controls, rule numbers and assigned axes. `compare` takes your draft and the file for the version you played. It shows how many ticks differ, counts by control and the first eight differences. The same tick can change several controls. A free wrist is labelled `host` because its unassigned axis follows the base player's finer movements. A held angle can change that movement even if it matches the first sample.

For the entire comparison, call `phl_brains.review.compare(played, draft, stream)` with two compiled brains and a log opened in binary mode. The result includes `ticks`, `changed`, `counts` and a list of `events`. Each event contains the tick, previous and proposed rule numbers, the changed controls as pairs of old and new values, and a few measurements of the situation. Unassigned wrists use Python `None`. Both versions use the recorded observations. Neither method simulates the consequences of changing the inputs.
