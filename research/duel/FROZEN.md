# Frozen players for the possession draw

Use the [planned four comparisons](DRAW.md) on the same initial positions, with one change at a time. We saved the ordinary baseline first and began collecting the defensive comparison after choosing that skater. The protection screen was still running when the following choices were fixed. No scores from the 41-game draw informed these choices.

| Series | Initial carrier | Initial defender |
| --- | --- | --- |
| A | Student 6 | Student 6 |
| B | Student 6 | Pressure |
| C | Shield | Pressure |
| D | Both | Both |

- **Pressure** changes the route during an opposing carry. It keeps the Student 6 wrist, including its response to a new skating command. Use the recurrent read and the neural options in `feetOnly.npz`.
- **Shield** changes the route only during perceived control, learned danger and a confident skating alternative. It uses `protect14.npz`, including the corrected body orientation in the training reward.
- **Both** uses those same two skills at once. Each seat has independent history. A skater can change which option it uses on any decision. The weights stay fixed throughout the comparison.
- The reference general network and wrist are pinned in [run.py](run.py). All four series use the same two files. No experimental wrist corrections from the per-contact interventions in these four series.

## SHA-256

| File | Digest |
| --- | --- |
| `draw.npz` | `8496a8127bd06dc6f6a6df257cf2d81bb5e8e590886e06a3f0d01569e794082d` |
| `feetOnly.npz` | `5b85bfd3f186873d0f9ffdb66fb846f77a47086617f85c4ee3bd097a9348b1e2` |
| `protect14.npz` | `caa28e85a3ef48d49692a12c1b3fc3c23d81dcf55f3428f971bcf85a9bc7f29d` |
| `both14.npz` | `8998d5ca865df048b62da1b3889ec61d8ae3cfd51c08af8b9f17ed42641d4c09` |

We tried increasingly aggressive approaches, a delayed reach, a second-touch wrist and a route learned from a fitted rink. More pokes did not reliably buy more possession on the early screens. We therefore held on to the established wrist and selected the change in skating that improved the half-second result on G041–048. A fall in one-second holds there is a concern. No minimum worthwhile effect was fixed before the study, so report the estimates and uncertainty without adding a pass threshold afterwards.
