# The house players

The house team skates, receives, passes, shoots and tends goal. Both sides use the same model, and each side keeps its own memory. Your forward calls [your brain](../REFERENCE.md) after the house has chosen its controls. Any control you leave alone keeps the house value. The other three skaters and your goalie play on around you.

The model mixes learned sequence models with planning, geometry, stored motions and feedback control.

## Which team did we release?

The [S5 weights](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-s5-v1) and [sandbox](../SANDBOX.md) run **Outlet 1**, the adopted team from our local 5v5 replay project, on both sides. The practice viewer also tried a challenger called **Relay 8**. Its [two skating networks for traffic](../research/teamplay/TRAFFIC.md) are available separately for experiments. Enabling a new route changes the player, so keep Outlet unchanged when you need a control.

## Check it without the game

This works on Windows and Linux. Install [the CPU packages](../SANDBOX.md#what-you-need) first.

```sh
python -m phl_brains match verify
python -m phl_brains match verify --full
```

The first run downloads the weights, 62 MB. To stay offline, add `--weights PATH_TO_NPZ`. The quick check covers the first 12 decisions from each of six starts. The full check feeds 1,680 recorded frames through the model and compares 16,800 player commands and 826 wrist targets with the export. Every value must agree within 0.0001. The reference run on Windows matched exactly. Our Linux run differed by at most 0.00007.

This tests decisions on the same recorded inputs. A match can still play out differently, because one small change in a collision changes everything after it. [See an example](../research/one_repeat/README.md).

## Release record

| Artifact | SHA-256 |
|---|---|
| [phl-house-s5-v1.npz](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-s5-v1/phl-house-s5-v1.npz) · 62,048,608 bytes | `6a70175d20cdaf29a5d6d03c87aee187f6100e6fe8e1724b560d1f96e5e59e4c` |
| [Inference layout](../phl_brains/ctu/roster/layout.json) | `82b932804ae0973e3a7d8439652abf97c1b6355c8a444206dc949260e5811831` |
| [Opening histories](../phl_brains/ctu/openings.npz) | `becb962f454318fb36c32c33704480598327692a4b6ea86ec4c41f499714be68` |
| [Command checks](../phl_brains/ctu/reference.npz) | `92b148ba9e8dda8056d9bb5894c959658cdbf950787af1003569e1d076b673cb` |

The archive holds 2,178 numeric arrays. The [loader](../phl_brains/ctu/house.py) accepts only these exact weights, refuses pickled objects and checks that every number is finite. A match uses seed 43, one CPU thread for the model and a fresh game process for each shift.

## Where to look

| Question | Start here |
|---|---|
| How does my forward see the ice? | [Skater adapter](../phl_brains/ctu/skater.py) and [the input list](../REFERENCE.md) |
| How do the teams choose what to do? | [Two benches](../phl_brains/ctu/roster/team/two_teams.py), [team play](../phl_brains/ctu/roster/team) and [mechanics](../phl_brains/ctu/roster/mechanics) |
| Where does the puck react? | [Shift loop](../phl_brains/ctu/runner.py), [protocol](../phl_brains/ctu/protocol.py) and [host source](../phl_brains/ctu/host) |
| Can I try a new goalie, planner or model? | Yes, on your own branch. Keep an unchanged house as the control and report it as a separate kind of result. |

Changing anything under `phl_brains/ctu` changes the runner's identity, and old results stop being comparable. [Why those files are frozen](../AGENTS.md#do-not-edit).

The MIT license covers the project code. The weights are here so that people can reproduce the sandbox and build Puck bots. Game files, the Workshop mod, private league entries and training checkpoints are not part of the release. To cite it, name the repository, tag, weight digest, build pair and the people whose work you used.
