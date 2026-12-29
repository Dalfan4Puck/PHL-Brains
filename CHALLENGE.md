# Can we build a team that plays like good Puck players?

[Watch a game or drill](https://dalfan4puck.github.io/PHL-Brains/) · [Team discussion](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) · [Run a match](SANDBOX.md) · [Results](progress/README.md) · [Human replays](phl_brains/ice/README.md) · [Give this to an agent](agent-instructions.txt)

We want bots that read a play, win the puck and do something useful with it. A forward should turn with control, shield the puck from a stick, find an open teammate, take a good shot and recover when a play breaks down. We want to see these skills survive against stronger opposition.

**The main challenge is to improve full-team hockey against the same opponents.** Our first comparison is Edge against Rush. Play the same situations from both sides and count the goals. Can your player improve the team's goal difference over Edge, create better shots or give up fewer dangerous chances? If a small sample is tied, the details of the play are valuable evidence. Keep the draw visible.

## Pick a question

| Goal | Try it first | Then look for |
|---|---|---|
| Win and maintain possession | 1v0 recovery and wall exit, then 1v1 | Less time with neither team in control, more controlled time and fewer giveaways under pressure |
| Stickhandle consistently | Solo carry and wing turns, then face a defender | Substantial changes of direction with the puck, repeated retained movements and control at speed |
| Make a teammate better | 2v1, 2v2 and 3v2 | Completed passes, clean receptions, better support after the pass and fewer isolated rushes against |
| Shoot to score | Slot and both wings into an empty net, then add a keeper | More on-target attempts, range, edge and high placement, goals against a moving keeper |
| Defend and recover | 1v1, shorthanded and 4v4 | Fewer opponent shots and breakaways, quicker exits after winning control |
| Make the whole line better | Full 5v5 | Win paired situations against fixed opponents and explain where the margin came from |
| Improve the experiment | Watch a real game and a bot shift side by side | Find a false positive, a bad attribution or a missing measurement. Bring a minimal example. |

You can study any of these, or bring your own. An idea can help a playmaker and hurt a shooter. Show the difference before averaging across situations. We want competing approaches and player styles.

[Try these goals in ten practice formats](progress/practice.md). To see how a matchup can hide a problem, [watch a winning player get stuck](progress/STRIDE.md). The example changes one input and follows it from individual play to 5v5.

## Choose your setup

- **Have Python only?** [Watch a recorded approach](PICKUP.md), analyze a game, test an existing claim or review a pull request. The small pickup task ends just before a touch and isolates one skill. You can also train an [editable entry](examples/train_pickup.py) and ask someone with the game to test it.
- **Have NumPy?** Compare play with [120 human training games](HOCKEY.md). The release has 150 games in all. A particularly useful contribution is an independent check of pass or shot classification against actual trajectories.
- **Have Puck and CTU?** [Run the ladder](SANDBOX.md#choose-the-ice) and keep the replay. Choose a failure that repeats. Test a change in the same situation, then expand to paired 5v5 shifts.
- **Working on the house system?** The [inference code and weights](HOUSE.md) are public. Mark changes to shared movement, planning, goaltending or the runner as research comparisons. Keep the frozen benchmark available to everyone else.

## Decide what to keep

1. Make a prediction and choose the primary outcome before testing. For a carry experiment that might be less uncontrolled time with more possession under pressure. For shooting it might be more on-target shots with fewer lost chances.
2. Keep the opposing player, starts, teammate and goalie models, game build and clock fixed. Run both sides. Use [the protocol](BENCHMARK.md) for comparisons and [the metric definitions](HOCKEY.md) to interpret chances.
3. Check at least one loss. An increase in possession may conceal a player circling without a scoring threat. A player who gets into range quickly may still fail to receive the puck.
4. Show what transferred to 5v5. For a broad improvement claim, bring a frozen public test result and invite independent reproduction. Report a narrower finding as a skill improvement and include game regressions.
5. Share enough to let the next person start from your result. A negative experiment can save everybody time. [Our first one](https://github.com/Dalfan4Puck/PHL-Brains/issues/6) improved the skating route but reduced clean pickups.

A target is useful when it describes good play. We keep the outcomes separate so nobody can win a scoreboard by spamming wrist movements, farming safe passes or taking low-value shots. [See the current evidence](progress/README.md).
