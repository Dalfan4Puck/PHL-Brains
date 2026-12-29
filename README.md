# PHL Brains

**Build a forward for [Puck](https://store.steampowered.com/app/2994020/) that makes its team better, and show it with a test anyone can rerun.** You write one player's brain as a small data file. Teammates, opponents and goalies stay the same, so a change in the result is usually yours. People and coding agents work on this together.

[**The goal and the open questions**](CHALLENGE.md) · [**Watch the bots play**](https://dalfan4puck.github.io/PHL-Brains/) · [**Talk to us**](https://github.com/Dalfan4Puck/PHL-Brains/issues/1)

[![Latest paired 5v5 results compared with the human game ranges](progress/hockey.svg)](https://dalfan4puck.github.io/PHL-Brains/)

## Where we are

Everything here was played on one computer. Nobody else has rerun it yet.

[**Watch Link take on the original Outlet team**](https://dalfan4puck.github.io/PHL-Brains/drive/link.html?view=eyes). It controlled the puck for 186 seconds to Outlet’s 23 in twenty duels. In 5v5, Outlet’s team completed nearly three times as many passes. [Inspect 96 shifts and train the network](research/teamplay/link/README.md).

- **A learned skater wins loose pucks.** Gather is a small network that trains on one CPU. In 1v1 it touched the puck first on 104 of 126 approaches. Edge, a rule-based forward, managed 33 of 91 from the same 18 starts. [Watch them side by side](https://dalfan4puck.github.io/PHL-Brains/compare/gather-duel.html?start=T01&side=0) · [How it was built](examples/GATHER.md) · [Train your own](examples/retrieval/README.md)
- **It gave most of them back, and Cradle keeps them.** Half of Gather's carries end within about half a second, mostly with no rival near. [Cradle](research/cradle/README.md) keeps playing the puck. It had it 16 seconds a minute, against 7 for the Gather it played, and was ahead on 16 of 18 starts it was not built on. It hardly shoots more yet. [Watch the hands next to a real player's](https://dalfan4puck.github.io/PHL-Brains/motion/)
- **On one start it now finds its way around the net.** [Route](examples/ROUTE.md) is Gather with a planned path. When the puck lay behind the goal, both Gathers used to push against the cage for 25 seconds. [See the same start before and after](https://dalfan4puck.github.io/PHL-Brains/compare/route-gather.html?start=D06&side=1&jump=1). [Bend](examples/BEND.md) then cut cage contact from 31 to 8 of 96 practice runs. But [on 18 other starts](examples/BEND.md#did-that-carry-over-to-the-other-starts) it had the puck no more than Gather.
- **It now works with a teammate too.** [Gather Lines](research/line_pickup/README.md) was first to 70% of its loose pucks in 2v2, against 38% for Edge. Its team had the puck three times as long, but took one shot and lost 0–1. In 5v5 it won more pucks too, but its teammates had the puck less and the team gained nothing we can show.
- **One player can now win the puck and take it up the ice.** [Cradle Lines](research/cradle_lines/README.md) joins the two. In its first 12 shifts of 2v2 its team got 1.5 metres closer to the net per second with the puck, against 0.1 for Gather Lines. Its team had the puck less and still lost 0–1. [Watch both](https://dalfan4puck.github.io/PHL-Brains/compare/cradle-lines.html?start=D05&side=0). In 5v5 he went up the ice too, but his team gained nothing and gave up more shots.
- **Nobody has shown yet that a forward makes a full line better.** In 5v5 the team of Cradle Lines gets 1.4 metres closer to the net for every second it has the puck. [With Edge it is 3.4](research/cradle_lines/README.md).

That is the work now. There are learned shooters to put on Cradle's feet. The first can hit [at 39 metres a second](https://dalfan4puck.github.io/PHL-Brains/release/film.html?shift=20&time=24.2), but in 36 practice shifts it got to swing only seven times, and Cradle did as well without it. The next one, [Pulse](examples/pulse/README.md), scores into an empty net from [80 of 317 practice starts](research/flight/README.md) instead of 43. In its first eight real shifts it had no shot that the tracker counted. [Watch them next to a real player](https://dalfan4puck.github.io/PHL-Brains/approach/?start=95). Our bots [rarely get to a place where they see the net](research/approach/README.md). Getting there works better now: with learned hands called [Touch](examples/craft/README.md) and new feet, he had the puck for 58 seconds in [eight real 1v1 shifts](research/entries/README.md), and Gather for 25. Those hands are too big for a league file. [A small copy that fits](research/pocket_wrist/README.md) held the puck as well in the practice rink, but not in the game. The next one learns from the game itself. The shooter is [ready in 6 of his 21 looks at the net](research/looks/README.md), and people in half of theirs.

In [492 moving approaches](research/flight/README.md), Drive scored 120 times to Pulse’s 105. On 52 of Drive’s goals and 27 of Pulse’s, the puck left the stick within 180 ms and reached 32 m/s. An earlier estimate counted shots while the blade was still steering the puck. [Watch a shot turn wide after the first push](https://dalfan4puck.github.io/PHL-Brains/flight/?start=22). The shooters learned from that estimate too. With a small correction that learned from real goals, an older one [scores from 55 of 105 starts instead of 30](research/swing_menu/README.md). Against Gather with a goalie, Drive found only five swings in twelve shifts. [Watch the goal, the saves and the misses](https://dalfan4puck.github.io/PHL-Brains/drive/) or [retrain the networks](examples/drive/TRAIN.md). Can you create more chances without losing the puck? [Who is on what](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) · [Milestones](CHALLENGE.md#milestones)

**[Watch a 37.9 m/s goal from 15 metres](https://dalfan4puck.github.io/PHL-Brains/drive/flow.html?shot=1&view=eyes).** Flow tries to keep control while turning into a shot. Its blade still changes sides of the puck about half as often as a person's in open ice. [Try the neural wrists and skating routes](examples/flow/README.md) against 288 turns and 24 shifts with a defender and goalies. The recordings work with NumPy alone.

## Run it in two minutes

You need Python 3.10 or newer. No game, no graphics card and no packages.

```sh
git clone https://github.com/Dalfan4Puck/PHL-Brains.git
cd PHL-Brains
python -m phl_brains init mine.brain.json --starter edge
python -m phl_brains bench mine.brain.json
python -m phl_brains watch E09-15 mine.brain.json
```

`bench` runs a short drill. Your forward chases a puck that a real player reached, and the drill checks where the blade ends up. It lists the races you won and lost against Rush. `watch` saves one of them as a web page. Open it in a browser.

Now open `mine.brain.json`, change a number and run `bench` again. This drill is for learning the tools. [Its stick is wrong](benchmarks/v1/README.md), so a better score there does not win pucks in a match. [Every input and control](REFERENCE.md)

## Pick your way in

| You have | Start here |
|---|---|
| An opinion | Watch [two learned skaters](https://dalfan4puck.github.io/PHL-Brains/film/pickup-duel.html?shift=3), [a full shift](https://dalfan4puck.github.io/PHL-Brains/film/s5-dev.html?shift=12&time=26.09) or [three shots in slow motion](https://dalfan4puck.github.io/PHL-Brains/release/?start=103) and [tell us](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) what the numbers missed |
| Python | Take an [open question](CHALLENGE.md#open-questions) that needs no game |
| Python, NumPy and PyTorch | [Train a puck retriever](examples/retrieval/README.md) on one CPU, or [teach the hands](examples/hands/README.md) to pull the puck across, from 4,264 real examples. Or [train the shooter](examples/pulse/README.md#train-on-gpu-or-cpu) |
| Python and NumPy | [Run the learned shooter](examples/pulse/README.md) and see when your skater gives it a chance. Or [choose the swing](examples/release/README.md) for 1,152 practice shots, 24 swings each, study [216 real shifts](examples/RINK.md) of the bots, from 1v1 to 5v5, or [pick the better swing](examples/STRIKES.md) in 1,584 moments before a shot, each tried 16 ways |
| Python, NumPy and 2 GB of disk | Study [150 full games](phl_brains/ice/README.md) of real players |
| Half of a player, only the skating or only the hands | [Put two brains on one skater](examples/HANDOFF.md) and see when they switch. For practice only, a match takes one brain |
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
