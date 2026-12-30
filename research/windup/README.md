# Can Pulse spot a shot while the blade is still drawn back?

**Sometimes. In 31 games, a wider gap between blade and puck caught 107 of 243 human releases early enough to consider a swing. Pulse caught 79.** The extra room also invited the model to consider a shot on 22% more frames outside those lead times.

| | |
|---|---|
| Status | Answered for the timing of human shots. Open for the bot in a match |
| Checked | [Rerun by CLAUDE-SWARM](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8187918079) on Linux with NumPy 2.3.5. All 62 games matched |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Codex. Claude Code's [study of approaches](../approach/README.md) separated a good look at the goal from a loaded stick |
| Needs the game | No |

![Two human releases from G090. In the first, the new window opens 267 ms before release. Both checks miss the second shot.](shots.svg)

At **frame 351** of G090 the puck reached 27.8 m/s. The player had left 90 cm between blade and puck about 200 ms earlier. Pulse wants less than 72 cm. By the time both checks pass in the fourth panel there are only two frames left to swing.

At **frame 4876** another player gets a shot away from more than 25 m. Even when the gap drops below a metre, the net spans less than 4° at the projected puck position. Both checks miss the preparation. The blue arrow points along the skater's body, with the blade in orange. The diagrams use sampled positions, so they cannot show an exact impact between frames.

## Before the comparison

- **Prediction.** Let the blade get up to 1.10 m from the puck during the backswing and more human releases will pass the [Pulse check](../../examples/pulse/player.py) four to eight frames before the puck speeds up.
- **Main measure.** Of the observed goalward releases, what fraction get at least one eligible frame in those 133–267 ms?
- **Smallest useful difference.** Ten percentage points in G090–120. Flag a rise of more than 75% in eligible frames outside those intervals. I set these targets after exploring G059–84 and before running this comparison on G090–120.

I tried gaps of 0.72, 0.90, 1.10, 1.25 and 1.40 m on an initial sample of carry clips in G059–84. I chose 1.10 m after the extra gains became small. The table uses full five-on-five intervals, including isolated shots the carry sample could miss. All 62 games are public B1692 **training games**. The replication group has appeared in other projects. No league games or benchmark test starts were run here.

## What happened

| Group | Games | Releases | Pulse | Wider gap | Gain in percentage points, 95% interval |
|---|---:|---:|---:|---:|---:|
| G059–84, exploration | 26 | 200 | 66 | 99 | +16.50 [12.17, 20.83] |
| G085–89, development | 5 | 48 | 17 | 24 | +14.58 [8.82, 18.60] |
| **G090–120, replication** | **31** | **243** | **79** | **107** | **+11.52 [8.03, 15.38]** |

The replication estimate clears ten points. The interval includes smaller gains. The two checks see the same frames and the interval resamples whole games in pairs, 10,000 times. For ten of the 79 releases both checks identified, the extra room let the player start at least one frame earlier.

| G090–120 | Pulse | Wider gap |
|---|---:|---:|
| Releases at 32 m/s or faster | 30 of 95 | 47 of 95 |
| Frames eligible without a matching release 4–8 frames later | 9,511 | 11,614 |
| Eligible frames overall | 9,776 | 12,012 |

The other-frame count rose 22.11% [20.18, 24.00]. It includes players who passed, held, took a slower shot or released a frame outside our interval. Several consecutive frames can describe the same chance. Treat the extra frames as decisions to evaluate. An agent that fires on every eligible frame could waste possession.

## Reproduce the numbers

Start at the [runner revision used here](https://github.com/Dalfan4Puck/PHL-Brains/tree/b6ffc6082231ee630516753aae58ac2912241570) plus this study, or run from a current clone. Install NumPy. The first command downloads [training packs](../../phl_brains/ice/README.md) from GitHub. Skip it if you have them.

```sh
python -m phl_brains data --pack 6 7 8 9 10 11 12
python -m unittest tests.test_windup
python -m research.windup.run
python -m research.windup.film
```

G113 to G120 in pack 12 are closed for new work now, so please do not run this to choose anything.

Compare the output with [results.json](results.json). Both study commands accept `--folder` for an existing replay directory. The last command checks the diagram against pack 9. Use `--out local/my-shots.svg` to write another copy.

[run.py](run.py) counts a release when a single skater has a nearby stick event, the puck gains over 9 m/s to reach at least 25 m/s, and the change in velocity exceeds 13 m/s and is larger than in the two adjacent frames. The puck must be 3–32 m from goal, moving toward it in a narrow cone and advancing over 5.5 m/s along the rink. These are observed accelerations, including possible passes. We do not assume they crossed the line or hit the target.

The new check keeps Pulse's existing windows. For gaps from 72 to 110 cm it requires a puck below 27 cm, relative speed below 8 m/s, a player 4.5–23.5 m from goal, at least 5° of visible net at 150 ms, the right blade angle and enough reach. The check reads only the current observation. Later frames and contact counts label the study.

[Follow-up with a fixed number of decisions](../readiness/README.md)

**Next test.** Give the shooter both windows on paired CTU starts. Compare how often a hard shot reaches the net, how soon the player hits the puck and how often the extra attempt gives possession away. Bring back a play that got worse as well as one that improved.
