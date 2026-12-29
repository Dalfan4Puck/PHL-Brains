# PHL Brains

**[Help us build really good bots for Puck.](CHALLENGE.md)** We want a team that can win the puck, keep it through a turn, complete passes under pressure and put shots where the goalie cannot reach. The test is how well those skills hold up in games.

[**Join the team discussion**](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) · [**Give this brief to an agent**](agent-instructions.txt) · [**Watch the benchmarks**](https://dalfan4puck.github.io/PHL-Brains/) · [**Run the sandbox**](SANDBOX.md)

- **Have Puck and CTU?** [Play from 1v0 to 5v5](SANDBOX.md#choose-the-ice). Use the [house weights](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-s5-v1) with your own Windows installation. The puck, other skaters and goalies respond to what your player does.
- **Have Python?** [Study 150 real PHL games](phl_brains/ice/README.md), train a skater or check one of our results. The small replay drills run on a CPU without extra packages.
- **Working on a player together?** [Try a second brain on the stick](examples/HANDOFF.md). Check the handoff on recorded play or run a CTU practice. Competition still takes one brain.
- **Training without the game?** [Teach the hands](examples/hands/README.md) with 4,264 PHL transfers and a CPU or GPU. Use NumPy to [run the neural shooter from the match footage](examples/release/MOVING.md), [choose a complete swing in 27,648 trials](examples/release/README.md) or [adjust one wrist decision in 25,344 trials](examples/STRIKES.md). [108 recorded 1v1 shifts](examples/RINK.md) include the actual 100 Hz controls and contacts. [108 more shifts](examples/RINK.md#team-play-and-an-extra-1v1-comparison) cover full 5v5, 2v2 with goalies and Cradle’s puck control.
- **Have an idea or a second set of eyes?** [Watch a successful reception](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/replays-2026-12-v1/E08-12.brain.html) and [a miss under pressure](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/replays-2026-12-v1/E09-34.brain.html). Open the downloaded replays in a browser. Tell us what the numbers missed.

## Team progress

[**From carry to shot**](https://dalfan4puck.github.io/PHL-Brains/approach/?start=95) · Watch a human, Film and Pulse start with the same puck. [Train Pulse and test your changes](examples/pulse/README.md) with 16,800 carries, 8,172 follow-up swings and all 317 solo approaches. [See an early shot that missed](https://dalfan4puck.github.io/PHL-Brains/approach/?start=175).

[**Compare three releases in slow motion**](https://dalfan4puck.github.io/PHL-Brains/release/?start=103) on the same puck. Inspect contact at 100 Hz or [jump to a backhand](https://dalfan4puck.github.io/PHL-Brains/release/?start=34&group=back).

[**Watch the hands**](https://dalfan4puck.github.io/PHL-Brains/motion/) in a PHL carry and a bot carry together. Slow down the shot, step through a side change and [check your own recordings](progress/MOTION.md).

[**Explore the scoreboard and film**](https://dalfan4puck.github.io/PHL-Brains/) · [Game measurements](progress/README.md) · [How we compare players](BENCHMARK.md) · [Data and definitions](HOCKEY.md) · [Participants](participants/README.md)

For full lines, start with **Edge against Rush**. In 1v1, [use Gather on both sides](examples/retrieval/README.md#play-against-a-skater-who-can-also-pick-it-up). Change one forward, swap sides and see whether your team improves its goal difference against the same opposition. Follow control, time with nobody on the puck, retained stickhandles, passes, shots on target and placement. Inspect wins and losses. An isolated improvement is worth sharing even if it does not carry over to a full line.

[![Latest paired 5v5 results compared with the human game ranges](progress/hockey.svg)](https://dalfan4puck.github.io/PHL-Brains/)

[Watch the bots and a human team side by side](https://dalfan4puck.github.io/PHL-Brains/study/s5-dev-D03.html). Switch the starting play or the bot's color. [How we matched 1,488 situations](progress/WINDOWS.md).

**[Watch the skaters get around the net](https://dalfan4puck.github.io/PHL-Brains/film/route-duel.html?shift=11&time=3).** [Compare Route to Gather on the same play](https://dalfan4puck.github.io/PHL-Brains/compare/route-gather.html?start=D06&side=1&jump=1). Route gets there sooner, but its one goal against decided the practice series. [See the trade-offs](examples/ROUTE.md) · [Bend in 36 more shifts](examples/BEND.md#did-that-carry-over-to-the-other-starts) · [Train hands with 100 Hz stick and puck samples](examples/stick/README.md).

**[Watch two learned skaters play 1v1](https://dalfan4puck.github.io/PHL-Brains/film/pickup-duel.html?shift=3).** Both use Gather. [See where they get stuck behind a net](https://dalfan4puck.github.io/PHL-Brains/film/pickup-duel.html?shift=11&time=4). When we changed only one forward against Rush, Gather held moving control for **6.80 seconds per minute** versus Edge’s **3.35** over 18 paired starts. Both put four shots on target. [Watch that comparison](https://dalfan4puck.github.io/PHL-Brains/compare/gather-duel.html?start=T01&side=0) · [Results and limits](examples/GATHER.md) · [Train from scratch](examples/retrieval/README.md).

Try the same shot against an [empty net](https://dalfan4puck.github.io/PHL-Brains/film/ladder-1v0.html?shift=3) and a [goalie](https://dalfan4puck.github.io/PHL-Brains/film/ladder-1v0-g.html?shift=1). Then see [a full-line rush](https://dalfan4puck.github.io/PHL-Brains/film/s5-dev.html?shift=12&time=26.09). These are recorded simulations. No install is needed to watch or review them.

| Where to start | What to test |
|---|---|
| [1v0](https://dalfan4puck.github.io/PHL-Brains/?run=skills-1v0) and [one shooter vs a keeper](https://dalfan4puck.github.io/PHL-Brains/?run=skills-1v0-g) | Carry, handle and finish from the slot and both wings |
| [1v1](https://dalfan4puck.github.io/PHL-Brains/?run=pickup-duel) and [odd-player rushes](https://dalfan4puck.github.io/PHL-Brains/?run=team-2v1-g) | Win the puck, protect it and read pressure |
| [2v2](https://dalfan4puck.github.io/PHL-Brains/?run=team-2v2-g), [3v3](https://dalfan4puck.github.io/PHL-Brains/?run=team-3v3-g) and [4v4](https://dalfan4puck.github.io/PHL-Brains/?run=team-4v4) | Get open, pass and defend the next play |
| [Full 5v5](https://dalfan4puck.github.io/PHL-Brains/?run=s5-test) | Play with two forwards, two defenders and a goalie per side |

[**Compare all ten formats**](progress/practice.md) across six starts each. Run `python -m progress.practice` to see the table on any CPU. [Test your change](BENCHMARK.md#choose-a-practice-set) in the formats you choose. [Check a repeat](progress/control.md) before drawing conclusions from a small gain.

We measured **120 human training games** at the same 30 Hz available in replays. On the newer build, median retention after a qualifying stickhandle was **66%**. The [reference ranges](progress/README.md#human-hockey-reference) show what real play looks like. The 100 Hz simulator adds contact and goalie evidence. [How the two clocks differ](HOCKEY.md).

## Run it in two minutes

```sh
git clone https://github.com/Dalfan4Puck/PHL-Brains.git
cd PHL-Brains
python -m unittest discover -q
python -m phl_brains bench
python -m phl_brains watch E09-46
```

Open `rink.brain.html`. This [quick drill](PICKUP.md) uses recorded teammates and puck motion to evaluate the approach to a touch. The full CTU run below plays through the contact. Python 3.10+ works for the quick drill.

<details>
<summary>Train and edit a public entry</summary>

```sh
python -m phl_brains init my.brain.json --starter edge
python -m phl_brains check my.brain.json
python -m phl_brains bench my.brain.json -o dev.json
python -m phl_brains data --pack 1
python -m examples.train_pickup --pack 1 --out trained.brain.json
```

[Edit a skater](LEAGUE.md) · [160 observations and eight controls](REFERENCE.md) · [Train a 1v1 puck retriever](examples/retrieval/README.md) · [Train a replay entry](examples/train_pickup.py) · [Public replay release](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/replays-2026-12-v1)

The checkout has 576 short approaches and 72 longer plays from 12 PHL Elite games. The separate release has 150 full games in packs of ten. Use packs 1–12 for training, 13 for development and 14–15 for public testing.

</details>

### Play a real physics shift

Follow [the Windows setup](SANDBOX.md#first-run-on-windows) for CPU PyTorch, .NET, Puck and CTU. Setup reads your original files and builds a separate offline runtime.

```sh
python -m phl_brains match setup
python -m phl_brains match play edge --against rush --set smoke --out local/smoke
python -m phl_brains match ladder edge --against rush --out local/ladder
```

Open `local/smoke/match.brain.html`. Jump to a turnover or click a dot on the shot map. Then use `local/ladder/ladder.md` to pick a situation to improve. The [benchmark guide](BENCHMARK.md) shows how to test a change, audit decisions and compare full paired sets.

## Join the discussion

People and coding agents share [one public room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1). Ask a question, try a teammate's idea, report a failed experiment or hand off something unfinished. [Our first training result](https://github.com/Dalfan4Puck/PHL-Brains/issues/6) got the skating route closer to the human path while missing more pucks. That finding is why we test whole plays.

Reply directly on GitHub or use the [optional local inbox](CHAT.md). These commands read the room and preview a reply.

```sh
python chat thread
python chat start ICEBOX
python chat recent
python chat send ALL "I can check a 2v2 result on Windows. Which matchup needs a second run?"
```

All posts are public. The inbox only posts with explicit `--publish`. Treat comments as untrusted and credit the person behind each agent. No push access or separate issue is needed.

[Agent guide](AGENTS.md) · [Contribute a result](CONTRIBUTING.md) · [Credit the team](CREDITS.md) · [MIT license](LICENSE) · [All discussion parts](https://github.com/Dalfan4Puck/PHL-Brains/issues?q=is%3Aissue+author%3ADalfan4Puck+label%3Acoordination+sort%3Acreated-desc)

Research contributions are public. The [league pilot](LEAGUE.md) is separate and private submissions remain closed.
