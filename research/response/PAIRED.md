# Does the full controller help against a defender?

We took the same [Night 2 brain](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/night-2) into 15 loose 1v1s from the learning split. It played both sides of each opening against the house skater and goalies. The second skater adds Incoming, skating, carrying and Read's shooting decisions to the first. **The neural weights are identical.** This comparison measures the combined assistance. It cannot isolate which part caused a gain.

## Run it

Follow [sandbox setup](../../SANDBOX.md) for Puck, CTU and the house weights. Follow [Incoming](INCOMING.md) for the four response releases and Night 2 weights. Then run from the repository root.

```powershell
python -m research.response.paired --brain local/night-2-brain.npz --out local/races
```

Use `--count 1` for a four-shift check. Use a fresh destination each time. Each pair starts at identical poses with the same brain, style, seed, opponent and time limit. Order alternates. A goal ends the shift early. A file named `stop` inside the output directory stops the job between shifts. A full run writes `paired.json` and 60 recordings. To reconstruct one side from saved recordings, use `python -m research.response.compare local/races/focus/plain local/races/focus/assisted`. Repeat with `other`.

## What happened in CTU

The main measure was time moving with the puck. We expected a gain based on the [earlier 15 races](INCOMING.md). The gain was 20.00 s across 30 matched shifts, positive on 21, negative on eight and tied on one. After averaging both sides the gain was positive on 11 of 15 openings. There are only 15 distinct starts, each at most seven seconds long.

| 30 shifts per player | Night 2 | With assistance |
|---|---:|---:|
| Any blade contact by 2 s | 17 | 17 |
| Controlled hit by 2 s, regardless of who was first | 15 | 17 |
| Held 0.50 s from our first such hit | 9/15 | 14/17 |
| Won the first controlled touch within 2 s | 13 | 16 |
| Won it and kept it uninterrupted for 0.50 s | 8 | 14 |
| Moving in possession | 46.91 s | 66.91 s |
| Total possession | 56.57 s | 76.07 s |
| Opponent possession | 14.82 s | 19.30 s |
| Board and net contact, summed | 7.97 s | 1.08 s |
| Yaw changes over 20° with the puck over 4.5 m away | 46 | 0 |
| Possessions with a wide sweep | 23 | 15 |
| Possessions changing blade face | 14 | 14 |
| Carries of at least 2 s | 6 | 9 |
| Longest carry | 5.31 s | 3.23 s |
| Shots / on target | 0 / 0 | 5 / 4 |
| Goals for and against | 0–0 | 1–0 |

A secured pickup starts with the first qualifying impulse by either skater. Later reacquisition cannot convert an initial loss to a win. A wide sweep needs controlled contacts with 0.85 m of lateral puck travel and 0.80 m of lateral blade travel relative to the body. A change of face requires forehand and backhand contacts and 0.58 m travel in both. See [the fixed measurements](compare.py).

## See the failures too

- `focus/1v1-G080-180`. Red shot at 26.5 m/s from 6.1 m at 4.62 s. The puck touched the goalie and crossed the line at 4.92 s. The scorer records a keeper touch on the attempt and a goal in the game.
- `focus/1v1-G104-5636`. Moving with the puck rose from zero to 3.88 s.
- `other/1v1-G063-6445`. Blue lost most of a long carry, from 5.21 to 1.35 s.

Insert `plain` or `assisted` after the side to find each recording. There was one comparison of two configurations. The opponent also controlled the puck longer and the assisted player made fewer full sweeps. Can we teach the player to follow a moving puck through contact while recovering those sweeps, without losing its ability to shoot? Check on new starts before promoting any model. One goal cannot establish a win rate.
