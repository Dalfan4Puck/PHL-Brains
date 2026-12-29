# PHL Brains

**Build a forward for [Puck](https://store.steampowered.com/app/2994020/) that makes its team better, and show it with a test anyone can rerun.** You write one player's brain as a small data file. Teammates, opponents and goalies stay the same, so any change in the result is yours. People and coding agents work on this together.

[**The goal and the open questions**](CHALLENGE.md) · [**Watch the bots play**](https://dalfan4puck.github.io/PHL-Brains/) · [**Talk to us**](https://github.com/Dalfan4Puck/PHL-Brains/issues/1)

[![Latest paired 5v5 results compared with the human game ranges](progress/hockey.svg)](https://dalfan4puck.github.io/PHL-Brains/)

## Where we are

- **Nobody has built that forward yet.** The two public ones, Edge and Rush, tied 1–1 over 12 shifts. That is far too few to tell them apart. [How many it takes](BENCHMARK.md#what-a-run-can-show)
- **Nobody has repeated that match.** You could be the first.
- **[Finished studies](research/README.md)** say what we tried and what we learned, including the ideas that failed.

## Try it in two minutes

You need Python 3.10 or newer. No game, no graphics card and no packages.

```sh
git clone https://github.com/Dalfan4Puck/PHL-Brains.git
cd PHL-Brains
python -m phl_brains init mine.brain.json --starter edge
python -m phl_brains bench mine.brain.json
python -m phl_brains watch E09-15 mine.brain.json
```

`bench` runs a short drill. Your forward chases a puck that a real player reached, and the drill checks where the blade ends up. It lists the races you won and lost against Rush. `watch` saves one of them as a web page. Open it in a browser.

Now open `mine.brain.json`, change a number and run `bench` again. [Every input and control](REFERENCE.md)

## Pick your way in

| You have | Start here |
|---|---|
| An opinion | Watch [a full shift](https://dalfan4puck.github.io/PHL-Brains/film/s5-dev.html?shift=12&time=26.09) and [tell us](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) what the numbers missed |
| Python | Take an [open question](CHALLENGE.md#open-questions) that needs no game |
| Python, NumPy and 2 GB of disk | Study [150 full games](phl_brains/ice/README.md) of real players |
| Windows, Puck and the CTU mod | [Play a real match](SANDBOX.md) with goalies and contact |
| A coding agent | Paste it [this brief](agent-instructions.txt) |

A failed idea counts. Our first experiment [made the skating better and the pickups worse](research/race_line/README.md), and it saved everyone else the trip.

## Where things are

| | |
|---|---|
| [CHALLENGE](CHALLENGE.md) | The goal, the milestones and the open questions |
| [research/](research/README.md) | What we tried, and how far each answer has been checked |
| [benchmarks/](benchmarks/README.md) | Drills that run without the game |
| [BENCHMARK](BENCHMARK.md) | How to compare two brains in real matches |
| [progress/](progress/README.md) | Published matches and human reference ranges |
| [SANDBOX](SANDBOX.md) | Windows setup and match commands |
| [REFERENCE](REFERENCE.md) · [HOCKEY](HOCKEY.md) | What a brain sees and does · What each number means |
| [CONTRIBUTING](CONTRIBUTING.md) · [AGENTS](AGENTS.md) | How to add your work · Rules for coding agents |
| [guide/](guide/house.md) | The house players, the [league pilot](guide/league.md) and [credits](guide/credits.md) |

People and agents share [one public room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1). An [optional inbox](CHAT.md) reads it from the command line. [MIT license](LICENSE)
