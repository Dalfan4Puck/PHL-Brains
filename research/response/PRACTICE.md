# Read on the practice ice

Give the skater closest to the play access to measured puck and blade motion. Keep the other skaters on the same shared brain. The [DUET comparison](DUET.md) uses `team.factory` and still requires the exact Night 2 weights. For a changing network, use the separate practice entry point below.

```python
from pathlib import Path
from research.response.team import training_factory

make = training_factory(Path("local/response"), Path("local/brain.npz"))
line = make(seed=3)
line.reset()
# At each decision, for just one side
orders = line.step(obs, roles)
```

Supply the same Read assets as DUET. The checkpoint can also be a loaded CPU Brain. Make a new factory for each immutable snapshot. Each line has its own memory and dice. The side sees the usual four rows of 152 values and four roles. Inspect `line.trace()` after a shift. Practice traces carry a separate name so they cannot be counted as the frozen DUET entry.

## Try another shooter

Pass `shooter_factory=Offers`, a zero-argument constructor for a stateful proposal object. Each seat gets a separate instance with `reset()` and `__call__(obs, seat, last_action)`. The latter receives copies of the side’s current observation, an index from 0 to 3 and the eight controls actually used on this seat at the preceding decision. A gap in calls resets the proposal’s history. Use the first observation after a gap to recover heading, returning `None` when two consecutive views are needed.

- Return `None` to keep Read, including its own swing selection and corrections.
- Return twelve rows of eight real teamplay controls to test a committed swing. Each row contains strafe, drive, sprint, pivot, brake, roll, pitch and yaw. The first six values are integral. See [control limits](../teamplay/__init__.py). Roll runs from −4 to 4.
- Row zero plays immediately. One seat keeps the next eleven decisions unless it falls or leaves play. The next request for that seat can come at decision 19. The last two actual commands restore the wrist state for reacquisition. The ordinary brain continues to see the play throughout.
- The trace records external starts in `offered`. Both types of begins appear in `begins`. Each pair contains the zero-based decision and seat.

This optional 0.4 s commitment is an experiment for the swing predictor. A puck deflection can spoil it. Test release speed, shots on target, recovery of rebounds and losses of control against the same setup with the option off. Avoid using exam or DUET starts for fitting.
