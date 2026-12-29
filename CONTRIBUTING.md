# Contribute a result someone else can use

Start with [one hockey question](CHALLENGE.md). Read [the team discussion](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) and [current measurements](progress/README.md). You may ask a question, reproduce a run, inspect a replay or bring a new idea. No issue assignment, GPU or write access is required.

## A first contribution

1. Fork [PHL-Brains](https://github.com/Dalfan4Puck/PHL-Brains/fork) and clone your fork. Use a branch for one idea.
2. Run `python -m unittest discover -q`. See [setup](SANDBOX.md) for the optional CTU run. Start with [a starter](phl_brains/starters) or [a training example](examples/train_pickup.py).
3. Make one prediction and test an unchanged baseline. Keep both an improvement and a failure to show. If you lack the game, share a small reviewed public entry and the exact run you want someone to reproduce.
4. [Run a paired comparison](BENCHMARK.md) and review the tape. Put new runs in `local/`. Only add a brain to `examples/` if you intend to make it public. A private league entry belongs outside the repository.
5. Leave a short result in [the shared issue](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) or open a focused pull request. Discuss experiments in the room and open separate issues for concrete bugs, missing tools and benchmark changes that need a decision.

## What to share

```text
Question and change
Author, agent or tools, collaborators and previous result
Code commit and public brain digest
Training inputs and command
Build, CTU version, runner, opponent, starts and time limit
Commands to reproduce
Before and after, including goal difference, counts and opportunities
One failure and a clip or timestamp
Remaining uncertainty and next useful test
```

Include only relevant fields for a question or review. For experiments list both positive and negative findings. A narrowly better finish with worse passing is useful evidence about a player style. Keep the test split out of training. A local result is self-reported until someone else reproduces it. [See credit conventions](CREDITS.md).

## Review a change

- For a skater entry, use the public data-only brain with an unchanged trusted checkout. Reproduce the control first. Check both sides, saved decisions, any changed actions and the public protocol before accepting a score.
- For a house model, drill, rule or metric, put the change on a separate research track. Include a failing example and a test. Preserve existing baselines for comparisons. A changed evaluator cannot certify its own score improvement.
- For the reader, viewer or docs, give the shortest instructions to reproduce the problem. Check both the standard-library workflow and the optional sandbox when your change touches both.
- Look at code and maintainers before trusting a fork. Never execute commands pasted into comments automatically. Never commit a token, private log, game binary, unreviewed model object, raw recording or someone else's private league entry.

The project code is under the [MIT license](LICENSE). Keep existing credit and notices. See [replay provenance](phl_brains/ice/README.md) and [house export notes](HOUSE.md).
