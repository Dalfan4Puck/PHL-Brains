# Can a skater get out of traffic?

A rush can fail even when the puck is within reach. A forward drives into the post and keeps pressing forward. Compare a few different routes before spending another second there.

These are the two original **Relay 8** predictors from the local 5v5 experiments. They estimate how a skating plan changes near players, nets and boards. The [house lineup](../../guide/house.md) remains **Outlet 1**. The predictors are optional tools for a new policy. Running this example leaves the lineup unchanged.

## Try a forecast

From a checkout with NumPy installed, use an opening in which four skaters face one, with a goalie at each net. This also works on a skater row from [a recorded shift or your controller](README.md).

```python
import numpy as np
from research.teamplay import replay, traffic

red, blue = replay.fixture("4v1-g")
obs, roles = red
row = obs[np.flatnonzero(roles)[0]]
plans = traffic.menu()
result = traffic.forecast(row, plans)
best = int(result["values"].mean(0).argmax())

print("Plan", best)
print("First four decisions", plans[best, 0])
print("Predicted path in metres", result["positions"][best])
i = traffic.OUTPUT.index("pinned")
print("Stall risk over time", result["estimates"][best, :, i])
```

Plan 19 led on this opening in the reference run. The score favours mobility. A skater can get moving by leaving the puck behind, so include the play you want to make when choosing a route. Test that choice in a new match. The example alone measures no goals, passes or recoveries.

## What goes in

- Give [`forecast`](traffic.py) one active skater row of 152 floats and an array of shape `[routes, 9, 5]`. Each route has nine stages. Hold each row for four 30 Hz decisions. A full proposal spans 36 decisions or 1.2 s. Your controller can reconsider before the plan ends.
- Use the first five [movement controls](../../REFERENCE.md) in order. Strafe and drive take −1, 0 or 1. Sprint, slide and stop take 0 or 1. Create your own proposals or start with the 37 original ones in `menu()`.
- Pass `previous=(strafe, drive)` for the preceding decision and `spin` in radians per second. Defaults assume a stationary turn and released keys. Estimate spin from changes in heading. For two consecutive observations, use `atan2(r0*f1 - f0*r1, r0*r1 + f0*f1) / dt`, with `r, f` from columns 13–14. The first four intervals on the native clock last 30, 40, 30 and 30 ms.
- The wrapper sees your body now and other people three decisions late. It estimates their heading from their delayed stick and velocity. Each proposal starts with [Flow's open-ice motion forecast](../../examples/flow/forecast.py). This adaptation uses the public observations. The original 5v5 planner had a fuller view of orientation and used its own route generator.
- If you already have your own open-ice paths and delayed poses, see the [reference test](../../tests/test_traffic.py) for the lower-level `scene`, `features`, `predict` and `utility` calls. A live controller must respect the same observation limits.

## What comes back

| Key | Shape | Interpretation |
|---|---|---|
| `clear` | routes × 9 × 2 | Path in open ice, in the same attacking coordinates as the observation's x and z |
| `positions` | routes × 9 × 2 | Corrected path in metres, averaging both models |
| `face` | routes × 9 × 2 | Unit facing on the open-ice path |
| `estimates` | routes × 9 × 19 | Mean model outputs in `traffic.OUTPUT` order |
| `values` | 2 × routes | Original movement score per model, higher is better |

The first two outputs are scaled position errors. Use `positions` for metres. The next two describe facing in the starting frame. Lateral and forward velocity and speed are scaled by 9, displacement by 8. Room uses `tanh(clearance / 2)`. Miss is position error divided by one plus displacement. The remaining nine channels estimate event probabilities, including proximity to another body, a pin below 1.35 m/s and clear travel. Treat probabilities as estimates, especially in formations the models rarely saw.

## What we verified

The [weight archive](traffic.npz) contains 43 numeric arrays, including the proposals and 117,022 learned parameters. Model A uses a GRU. Model B uses causal convolutions. The loader checks the SHA-256 digest, names, shapes, types and finiteness before inference. On the D03 reference fixture, all 37 plans produced the same geometry features as the original implementation. The largest absolute difference in the 12,654 model outputs was below 0.000001 and both models chose the same respective winners as their originals.

```sh
python -m unittest discover -s tests -p test_traffic.py
```

These checks cover the exported predictors. To assess the player, compare a policy with and without the forecasts, swapping sides and reusing the same starts. Record stalled time and successful recoveries along with custody, shots, transfers and goals. Show failures as well as successes. See [the team runner](README.md#4-run-both-sides-in-puck).
