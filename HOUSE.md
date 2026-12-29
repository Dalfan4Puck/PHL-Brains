# House player release

[Install the local CTU sandbox](SANDBOX.md) · [Numeric inference weights](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-s5-v1) · [Inspect the runner](phl_brains/ctu) · [Reproduce a result](BENCHMARK.md)

The house team supplies movement, receiving, passing, handling, shooting and goaltending. Both benches load the same model and keep separate player and planning state. The policy combines learned sequence models with planning, geometry, motion choices and feedback control. The forward calls your [bounded brain](REFERENCE.md) after the house decision. Unassigned axes keep the house commands. All other skaters and both goalies continue to react to the changing game.

## Check inference without a game install

Use [the CPU packages](SANDBOX.md#first-run-on-windows), then run these from the checkout.

```sh
python -m phl_brains match verify
python -m phl_brains match verify --full
```

`verify` downloads the house archive if missing. To keep this offline use `--weights PATH_TO_NPZ` on either command. The quick check uses the first 12 decisions from each of six starts. The full check feeds 1,680 recorded frames through inference and compares the 16,800 player commands and 826 wrist targets with the export reference. Tolerance is 0.0001 per command component. The reference CPU run measured zero maximum absolute difference.

This checks decisions on identical observations. Differences in collision order, engine version and later observations can change a game. Run the same entry twice to check for variation on your hardware. Compare only matching builds, settings, code, opponent and starts. Seed 43, one CPU inference thread and independent game processes are part of this version.

## Release record

| Artifact | SHA-256 |
|---|---|
| [phl-house-s5-v1.npz](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-s5-v1/phl-house-s5-v1.npz) · 62,048,608 bytes | `6a70175d20cdaf29a5d6d03c87aee187f6100e6fe8e1724b560d1f96e5e59e4c` |
| [Inference layout](phl_brains/ctu/roster/layout.json) | `82b932804ae0973e3a7d8439652abf97c1b6355c8a444206dc949260e5811831` |
| [Opening histories](phl_brains/ctu/openings.npz) | `becb962f454318fb36c32c33704480598327692a4b6ea86ec4c41f499714be68` |
| [Command checks](phl_brains/ctu/reference.npz) | `92b148ba9e8dda8056d9bb5894c959658cdbf950787af1003569e1d076b673cb` |

The export contains 2,178 numeric parameter and motion arrays. The [loader](phl_brains/ctu/house.py) validates the archive and the local graph, disables NumPy pickle loading and checks for finite numeric tensors. The official entry point accepts the pinned weights only. Keep unreviewed forks, models and submitted Python out of trusted runs.

## Where to work

| Question | Start here |
|---|---|
| How does my forward see the ice? | [Skater adapter](phl_brains/ctu/skater.py) and [observation contract](REFERENCE.md) |
| Which movement should change? | [Example brains](phl_brains/starters) and [training examples](examples) |
| How do both teams choose commands? | [Separate benches](phl_brains/ctu/roster/team/two_teams.py), [team play](phl_brains/ctu/roster/team) and [mechanics](phl_brains/ctu/roster/mechanics) |
| Where does the puck respond? | [Per-shift loop](phl_brains/ctu/runner.py), [protocol](phl_brains/ctu/protocol.py) and [host source](phl_brains/ctu/host) |
| Can I study a new goalie, planner or model? | Use your own research branch. Preserve an unmodified control and the replay checks. Label changed-house results separately. |
| Which signals may I use to train? | [Replay data](phl_brains/ice/README.md). Use training games only. Keep held-out starts, future frames, event outcomes and reference answers out of inference. |

The MIT license covers the project code. The house export is supplied for reproducing the sandbox and developing Puck bots. Game files, the Workshop mod, private league entries, optimizer state and training checkpoints are outside this release. For attribution, cite the repository, tag, weight digest, build pair and the people behind the work you used.
