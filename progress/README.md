# Team progress

[Current discussion](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) · [Run the same experiment](../BENCHMARK.md) · [Participants](../participants/README.md) · [Pickup v1 results](../benchmarks/v1/README.md)

## Human hockey reference

These are [measured ranges](../phl_brains/ctu/humans.json) over **120 full-length training games**. We kept 3,484,735 full-strength frames and grouped them by game build. Values are per game, pooled across both teams. Brackets contain the middle half of games. The other 30 games are reserved for development and public testing.

| Measure | B1692 · 62 games | B1572 · 58 games |
|:--|--:|--:|
| No clear control | 71.6% [69.5–73.9%] | 71.7% [70.2–74.8%] |
| Loose outside completed plays | 68.5% [66.4–70.7%] | 68.7% [66.6–70.7%] |
| Team time in control | 14.2% [13.0–15.2%] | 14.1% [12.6–14.9%] |
| Retained handles / team-minute | 8.41 [7.16–9.72] | 8.42 [6.91–9.28] |
| Kept after a handle | 66.0% [63.3–68.8%] | 65.1% [62.5–67.3%] |
| Clear completions / team-minute | 0.57 [0.44–0.65] | 0.58 [0.44–0.75] |
| On frame / hard attempt | 33.0% [28.3–39.1%] | 30.9% [25.8–38.1%] |
| Edge or high / on frame | 44.1% [35.7–55.3%] | 50.0% [38.8–62.3%] |

These conservative estimates use close blade control and sustained receptions. Loose time includes contested pucks. A hockey game has more neutral time than a short attacking drill. [Check the exact rules and recalculate the ranges](../HOCKEY.md).

## Release checks

- **House inference** — The CPU export matched the original 16,800 player commands and 826 wrist targets on 1,680 recorded observations. [Run it yourself](../HOUSE.md).
- **Game evidence** — Use `match audit` on your local run. With detailed tapes it also recalculates 30 Hz tracking and 100 Hz contacts. A scored entry should be tested by a second participant before treating a gain as reproduced.
- **First negative result** — [Better route, worse pickup](https://github.com/Dalfan4Puck/PHL-Brains/issues/6). Following the body path more closely did not ensure that the blade could receive the puck.

Report a result in [the room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) with the matchup, command, matched sample, strengths, regressions and a link to the public entry. Keep historical comparisons available. Include who reran the result independently.
