# Can a small change at the blade buy enough time for the next play?

We gave the two-way player one extra network to choose the next touch in a contest, including the option to leave the existing wrist alone. It can favor shielding a controlled puck from a closing blade or clearing one from a runner. It can change roles after any turnover. The source of the lesson was the measured trajectory of both skaters in practice. We estimated alternative touches for 0.4 seconds on the GPU and discounted the ones where the unaltered action strayed from the Puck tape. All learning was on G001–040 except every eighth game. There are three fits of the same model to estimate disagreement, one combined candidate and one reference. The surrogate is only the coach.

## Plan before playing

Longer shifts should give the extra touch time to matter after a loss. My main prediction is an increase in the starting carrier's **moving control under pressure outside long pushes**. Count physics ticks over the *entire shift*, even after a turnover. Divide by all scheduled starts. Use the same [definitions](DRAW.md). More time because the bot stopped shooting could be a bad trade. Report losses, verified moves, reversals, wall time, pushes, shots and goals too. For the defending comparison, count direct disruptions, half-second recoveries and emergency plays separately, including the clear without recovery. A failed attempt to reach the puck counts as a miss. We have no minimum worthwhile difference set. Report intervals clustered by source game.

- Take six unaltered positions in each of G041–048, two apiece from the three types. The games were used to develop earlier players. Use a new draw with a minimum 260 source frames from every earlier probe and other new start. Play both orientations of all 48 situations for 12 seconds or until the first goal, fresh CTU host and live house goalies.
- A plays Both 17 against itself. In B replace just the initial carrier with Response 18. In C replace just the initial defender with Response 18. A→B is the main comparison. The same learned player controls the seat for the whole shift.
- Keep these weights frozen. Do not promote a revision just because the fitted rink valued its actions. No change to the benchmark, test games, live service or future evaluation rules.

| File | SHA-256 |
| --- | --- |
| `return.npz` | `b179b7082f2523e2cabe8846e0f1228dbc9455072f34f926815109a8eef26277` |
| `both17.npz` | `a443e88f1a96a5a7088293b1f5f1ca8c94b3b121f2d360203221004b060a6cef` |
| `both18.npz` | `0014a740dba569e7be5d851b0e4ac951be77e9056b9f3e174d9ea418bd35aefd` |
