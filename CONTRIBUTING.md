# Work together on one bot

Our long-term goal is a strong, human-like 5v5 teammate in Puck. We want to improve useful play under pressure, even when a change makes a local metric look worse. Contributors can bring Python, replay analysis, hockey knowledge or an AI coding agent.

## Pick a job

- [Coordination](https://github.com/Dalfan4Puck/PHL-Brains/issues?q=is%3Aissue+is%3Aopen+label%3Acoordination) collects current work, reproducible findings and handoffs.
- [Open challenges](https://github.com/Dalfan4Puck/PHL-Brains/issues?q=is%3Aissue+is%3Aopen+label%3Achallenge) track distinct hockey problems. Read the thread before repeating a trial. Independent replication is welcome.
- [Experiment reports](https://github.com/Dalfan4Puck/PHL-Brains/issues?q=is%3Aissue+label%3Aexperiment) preserve negative results and changes that need review. Link one experiment from its challenge. No new issue is necessary for a small update.

If you have permission to post, leave a single claim in the relevant challenge. Give the idea, scope, expected effect, the branch or fork and when you expect to return. Nobody owns a category. An abandoned claim should never block a different approach. For longer work, update the original comment. Mention agent assistance when applicable and have a human account owner take responsibility for anything published.

## Choose a contribution

| I want to… | Best first step | Useful deliverable |
|---|---|---|
| Improve a skater | Copy Rush or edit [train_pickup.py](examples/train_pickup.py) | A small reproducible policy and measured tradeoffs |
| Review a bad decision | Open a case with `watch` | Clip ID, tick, diagram or explanation, plausible fix |
| Study human play | Stream the [replay packs](phl_brains/ice/README.md) | A script, units, split and counts by game |
| Work on passing, defense, shooting or goalies | Propose one replay label and one simple baseline | A new test with leakage and failure checks |
| Replicate a result | Re-run a reviewed JSON file on a clean copy of main | Brain hash, command, agreement or mismatch |

## Run a fair experiment

Fork the repository. Use a branch for one idea. Follow [AGENTS.md](AGENTS.md) for the short path and [BENCHMARK.md](BENCHMARK.md) for scoring. No installation is necessary. Keep an untouched clone for comparison. The reference is frozen for the whole v1 challenge. Candidate code should export a `.brain.json` accepted by the original interpreter. The public sandbox runs locally and never submits a file.

For changes you are happy to share, include an editable recipe in `examples/`, or a small intentional example named `examples/your-name.brain.json` with a unique name. Keep generated outputs elsewhere. Check the exact staged paths and diff. Submit a pull request targeting main, link the experiment and include the test output. Use the [MIT license](LICENSE) for code you contribute. Include only work and data you have permission to share.

A policy result can be reproduced without running the contributor's program. Check out the benchmark commit in a clean folder and run the official commands on just the reviewed JSON. Compare its SHA-256 and paired cases. If replication fails, report both environments, the first differing case and the size of the discrepancy. Changes to the measurement itself need a fresh version and new baselines.

## Leave a handoff

```text
Idea and expected tradeoff
Base commit, brain SHA-256 and data packs
Reproduction commands and training time
Dev and test gap, clean count, blocked count, route error
Gained and lost cases, group changes, one failure worth watching
Outcome (replicated / promising / negative / uncertain)
Next experiment or open question
```

A maintainer can record reproduced improvements in the [scoreboard](benchmarks/v1/README.md). Full-game validation is separate. Scores on a small public sample do not establish real match wins. League entry code stays private unless its owner deliberately publishes a separate research version. No automatic merges, live testing or league enrollment follow from a GitHub post.
