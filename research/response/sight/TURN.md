# Can a skater keep moving through the first touch?

The most useful clip to inspect is **G104-5636, red**. Race gets there at 4.86 s, then turns into the wall and almost stops. Wall gets there at 5.23 s, takes the puck on the backhand and switches to the forehand. It keeps control for the remaining 1.77 s. From that catch to the horn its speed stays above 4.2 m/s. Compare the bad turn as well as the clean one.

This is an experimental controller for one skater on a local rink. It combines the Pupil B network, the Read wrist and shot planner, learned skating and contact estimates, and a physics forecast. The house plays the other skater and both goalies. The default league brain is unchanged.

## Reproduce a comparison

Use your own [offline CTU installation](../../../SANDBOX.md), NumPy and CPU PyTorch. Check out the `turn-sync` tag. From the repository root, use a new output folder for each run. The first command fetches numeric models. No server or GPU is needed for play.

```powershell
foreach ($tag in "response-2","joint-1","read-1","turn-sync") {
  gh release download $tag -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response --skip-existing
}
python -m unittest tests.test_response_turn -q
python -m research.response.sight.turn_test race --out local/race
python -m research.response.sight.turn_test wall --out local/wall
python -m research.response.sight.turn_report local/race local/wall
```

For a quick check add `--count 1` to both play commands. For the additional eight starts add `--boards` to both and change the output paths. The report checks for matching starts and seeds. Open `response.json`, `score.json` and `tape.npz` in each shift folder for the decision stream and the 100 Hz measurements. Time fields in the report use ticks, 100 per second.

| Mode | What changes from the previous row |
|---|---|
| `edge` | Edge with Read. The existing approach considers 72 skating actions, with two continuations each. |
| `sync` | Four small networks compare supported movement choices on the incoming puck. The prior choice must have a comparable estimate. The shot setup stays with Read. |
| `race` | The half-second skating projection now considers where a free puck could be reached over roughly four seconds. It replans at every decision. |
| `wall` | Learn how much space to leave beside the puck and which approaches lead to continued moving control. |
| `guard` | Apply that wall estimate only when the free-flight condition holds. The observed opponent and goalie blades matter. |

## Local practice results

The prediction was that learning what happens after contact would extend moving possession. We also checked whether a narrow pickup gain cost shots, controlled changes of face, or speed. All rows in the first table use the same 15 loose-puck starts, both seats, seven seconds or a goal. One shift can have several possession runs. A hold requires half a second from the first controlled impulse. Moving control requires at least 4 m/s. The first-second column sums moving control in the next 100 ticks, including recoveries and zero for a miss. Face changes require travel by both puck and blade, with opposite faces making controlled contact. See [the scorer](../compare.py).

| Mode | Touched | Held | First second | Moving | Total control | Their control | Face changes | Shots on target / shots | Goals for–against |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Edge | 28 | 20 | 18.13 s | 59.72 s | 76.27 s | 11.23 s | 22 | 1 / 2 | 1–0 |
| Sync | 28 | 20 | 18.82 s | 64.46 s | 80.04 s | 8.31 s | 16 | 1 / 2 | 1–0 |
| Race | 28 | 19 | 18.68 s | 71.54 s | 85.60 s | 10.22 s | 17 | 1 / 3 | 0–0 |
| Wall | 29 | 21 | 19.92 s | 70.55 s | 87.69 s | 12.98 s | 24 | 0 / 3 | 0–0 |
| Guard | 28 | 20 | 19.20 s | 72.84 s | 87.08 s | 13.21 s | 26 | 0 / 3 | 0–0 |

Race wins time on the chase and loses a goal. Edge and Sync played 208.27 s and the other three played 210 s. Red at G064-7571 scored on a 33.4 m/s shot with Edge and Sync. With Race the skater kept carrying behind the net. Backhand contact increased from 6.02 s with Race to 10.44 s with Wall. Large wrist jumps over 20° went from eight to ten. These short development shifts do not establish a win rate.

The follow-up uses every other 1v1 practice opening with the puck under 3.5 m from the boards. There are eight starts, both sides, six seconds each.

| Mode | Held | First second | Moving | Total control | Their control | Shots on target / shots | Goals for–against |
|---|---:|---:|---:|---:|---:|---:|---:|
| Race | 4 | 5.68 s | 21.69 s | 29.68 s | 4.48 s | 0 / 2 | 0–0 |
| Wall | 8 | 5.51 s | 17.41 s | 28.82 s | 6.00 s | 1 / 2 | 0–0 |
| Guard | 6 | 5.80 s | 25.08 s | 32.15 s | 4.25 s | 1 / 2 | 0–0 |

Wall took more first touches into a sustained hold but lost moving possession. For an example watch blue at G082-12045. The opponent's blade was already next to the puck. The wall prediction assumed it could keep travelling freely. Guard is a follow-up on these same development starts. It regained 7.67 s of moving possession at the cost of two first holds. Treat it as an exploratory change.

**Longer play exposed a failure.** On D01 with both skaters changed and both house goalies in place, the two Guard skaters combined controlled the puck for 7.30 of 30 seconds, red for only 1.28 s. In the previous Carrier recording they combined for 10.36 s. Guard had two shots on target from four attempts and no goals. One shift with both policies changed is an illustration. Improving a seven-second pickup drill alone is insufficient.

Two earlier turn pilots changed 155 and 47 decisions on the 30 shifts respectively. Both lost the G064-7571 goal. One compared supported actions to unscored alternatives. A separate field mismatch put sideways velocity where the skating model expected stamina. We discarded those models and now test the same position in both training and online coordinates, for both hands and both teams.

## Refit from public data

Get the [public training arrays](../../replays.py) G001 through G048 under `local/arrays`. The new training stages use G001–G040 outside reserved windows, with every eighth game used for validation. G047 and G048 supply an additional movement drill. Keep local refits separate from the reference weights.

```powershell
gh release download sight-1 -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response --skip-existing
python -m research.response.sight.starts local/arrays local/response/practice_offer1.npz 48
python -m research.response.sight.turn_roll local/response local/turn-blocks 1660
python -m research.response.sight.fit_turn local/response local/turn-blocks local/new-turn.npz 1660 cpu
python -m research.response.sight.rail_samples local/arrays local/rail-samples.npz
python -m research.response.sight.fit_wall local/rail-samples.npz local/new-wall.npz local/new-lane.npz
python -m research.response.sight.turn_test practice --out local/turn-practice
```

The first 1,660 sampled situations included three invalid skater starts against the goal frame. The remaining 1,657 each had ten CTU branches. Only the initial eight skating decisions varied. The wrist saw the actual blade and puck in each branch. A block is accepted only after the simulator verifies its tick count. Completed blocks can be reused. If interrupted partway through a block, move that incomplete directory aside and rerun. The reference fit used CPU and reproduced all ten numeric arrays exactly from the retained trials.

The practice drill compares continuing the original feet with choosing a movement under the same wrist. The model changed 59 of 120 entries. Holds rose from 59 to 63. Moving control rose from 53.72 to 55.73 s. A second run counted the same holds and 53.75 to 55.66 s. Small differences between native runs are possible.

The wall models use 64,081 observations from human games. The approach model learns from 3,170 moving pickups, with another 426 in the validation games. Its mean absolute error on body clearance was 0.63 m vs 0.89 m for a constant median. This is a conditional estimate from successful players. It does not guarantee that steering to that position will make a particular play work.

To play a local refit, copy the model folder to a fresh directory, substitute `new-turn.npz`, `new-wall.npz` and `new-lane.npz` under the names `turn-sync.npz`, `wall-1.npz` and `lane1.npz` there, then pass `--weights <directory> --refit`. Only use models you trust. The normal loader checks the published file sizes, digests, tensor names and shapes.

The next question is how to reach shooting position without throwing away the defensive read or the backhand pickup. Report the same starts, both seats, goals and lost plays when trying an alternative.
