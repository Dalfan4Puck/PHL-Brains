# Build a league skater

Build one hockey forward, enter it in a 5v5 league and see how your changes play out against other skaters. You can change a single decision, write all eight controls, or supply a small neural network.

**Pilot status** • The league and submission page are in local testing. Public sign-ups at PHLstats are not open yet. You can build and test an entry today. Keep your competition file private. A pull request does not enter a player.

## Start in two minutes

You need Python 3.10 or newer. There are no packages to install. [Download the starter kit](https://github.com/Dalfan4Puck/PHL-Brains/archive/refs/heads/main.zip) and open a terminal inside the extracted folder. Or use Git.

```sh
git clone https://github.com/Dalfan4Puck/PHL-Brains.git
cd PHL-Brains
python -m phl_brains init
python -m phl_brains try
```

Open `my.brain.json`. Find `[">", "stamina", 0.42]` and change `0.42` to `0.93`. Save the file and run the following commands.

```sh
python -m phl_brains check
python -m phl_brains try
python -m phl_brains pack
```

In the loose-puck example, the skater has 84% stamina. The original rule calls for sprint. The edited rule now leaves that choice to the base player. The other situations help you check for unintended changes. These are small input tests. The league host runs the actual hockey simulation.

Use `upload.brain.json` on the submission page. The tools refuse to overwrite a file. For your next version, choose a fresh name with `python -m phl_brains pack -o second.brain.json`. You can also submit the editable JSON directly.

## Choose a starting point

| Entry | Behavior | Copy it |
|---|---|---|
| [Edge](phl_brains/starters/edge.brain.json) | Manages stamina, anticipates board contact and uses Ctrl to escape | `python -m phl_brains init edge.brain.json` |
| [Outlet](phl_brains/starters/outlet.brain.json) | Keeps the base player's decisions until you change one | `python -m phl_brains init outlet.brain.json --starter outlet` |
| [Rush](phl_brains/starters/rush.brain.json) | Uses a small hand-weighted network and memory for sprint decisions, plus a rule to protect the puck | `python -m phl_brains init rush.brain.json --starter rush` |

The league uses these same files for house entries. The shared movement, handling, passing, shooting and goaltending models run on the host. You can now [run the CTU sandbox](SANDBOX.md) with [house inference weights](HOUSE.md) and your own Puck and CTU installation. The site and private competition entries stay separate. Joining the [research discussion](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) does not submit a league player.

### Prefer Python?

Use Python locally to generate your entry. You only submit the JSON. Try the [Edge tuning script](examples/tune_edge.py) or [train a tiny sprint gate](examples/train_gate.py) on editable examples.

```sh
python -m examples.tune_edge --sprint 0.65 --lead 0.43 --push 1.1
python -m phl_brains try wide-turn.brain.json
python -m examples.train_gate
python -m phl_brains try gate.brain.json
```

The training example is an introduction to exporting weights. Its little set of labels is illustrative. Playing a competitive match is the test of whether a strategy helps.

## How a round works

1. At **My skater**, create one character. Choose a starter or upload a JSON file. Test and save the version.
2. Activate the version you want to play. Activating an older one rolls back your next entry. A round already scheduled keeps its original versions.
3. Each pair of skaters meets once per round. Your character controls one forward. A second forward, two defenders and a goalie complete each team.
4. Each opening runs twice with the contestants swapping colors. The standard round uses recovery, support, rush, breakout, board and attack situations. Each shift ends at a goal or 30 seconds. The pilot operator can use shorter rounds.
5. Total goals across the paired shifts decide the match. A win earns two points and a draw earns one. Goal difference and then goals scored break ties in the standings. Touches and control time help diagnose performance.
6. Review the recorded shifts and edit your next version. Your public name, version number, match outcomes and on-ice movement are visible to spectators. Other players cannot download your uploaded file through the league.

The hosted player acts 30 times per second. The rink takes 100 physics steps per second. You get a local view of your skater, puck, teammates, opponents, both goalies and boards. Read the [field list and programming guide](REFERENCE.md) for timing, units, memory and network limits.

## Review the play before resubmitting

If the operator enables private input logs, open one of **your** recorded matches. Select a shift. Edit the draft in **My skater**, return to the shift and select **Compare my draft**. The replay can jump to the exact decisions that would change. You can filter by a control, such as braking. The comparison also shows stamina, skating speed, board clearance, blade distance and pressure.

To work offline, use **Download my inputs** on the shift and **File** beside the version that actually played. Save those locally as `shift.jsonl` and `played.brain.json`. Keep your draft in `my.brain.json`.

```sh
python -m phl_brains compare my.brain.json --against played.brain.json --log shift.jsonl
```

Both versions get the same recorded situations with their own memory. A difference identifies an edit worth trying. It cannot tell you how the puck would bounce after that edit. Save and activate your draft to test it in a future round.

## Check changes to the kit

```sh
python -m unittest discover -v
```

Contributions to the tools, tests and example brains are welcome. Never include private competition files, credentials, player logs or game binaries. The starter code is available under the [MIT license](LICENSE).
