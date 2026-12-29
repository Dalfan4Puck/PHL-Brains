# Why does Gather lose the puck when nobody is near?

**Mostly because it stops playing it.** In 13 of 26 such losses the puck lay beside the blade and the blade did not touch it. In 8 more the skater rolled past a slower puck with the stick straight ahead. In 21 of the 26 he could still reach the puck 0.15 seconds after his last touch. **An entry that keeps playing it had the puck 16 seconds a minute in the real game, against 7 for the Gather it played, on 18 starts it was not built on.**

| | |
|---|---|
| Status | Answered for the published matches. The bot entry has played 24 starts |
| Checked | Self-reported |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code |
| Needs the game | No for the tables. Yes for the entry |

## The 26 losses

They come from the [100 Hz recordings](../../examples/RINK.md) of real matches, starts D01 to D04. We looked at every carry of [Gather](../../examples/GATHER.md) and of [Route](../../examples/ROUTE.md), which has the same stick rule. That is 132 different carries in 12 minutes. 79 of them ended with a loose puck. In 26 of those no rival was near: his blade was more than 1.25 metres from the puck and his body more than 3.

| What happened | Losses | Stick off straight ahead, middle value | Until he had it again, in all |
|:--|--:|--:|--:|
| **Puck lay beside the blade, no touch for 0.3 s or more** | **13** | 20° | 15 s |
| Skated past a slower puck | 8 | 7° | 12 s |
| Puck slid off to the far side of the stick | 4 | 2° | 5 s |
| Feet turned away from a slow puck | 1 | −7° | 3 s |

- **The [house player](../../guide/house.md) had the stick.** Gather's network only skates to loose pucks. It hands over once the blade is close.
- **The puck slows down against his speed.** In the second row it was 3.4 m/s slower than he was.
- **It costs time.** He was the next to carry the puck after 23 of the 26, but the gaps add up to 34 seconds.
- **D05 and D06, looked at once with the rules fixed, have the same first cause.** There 25 of 53 carries ended this way: 11 beside the blade, 5 slid off, 4 skated past, 5 others. 18 of the 25 are from D06.

A stick out to the side goes with longer carries. With the stick 0 to 15 degrees off straight ahead at the first touch, 40% of 57 carries lasted half a second. At 30 to 50 degrees it was 67% of 15. That is a hint, not a proof.

## The entry: Cradle

[cradle.brain.json](cradle.brain.json) is Gather with a different way to receive and carry the puck.

1. **Skate beside it.** Gather's network and weights stay, but it aims half a metre beside the puck. So the puck arrives on the stick side.
2. **Keep the blade on it.** The blade stays just behind the puck, and its face opens to push the puck back to its place. It does this on the forehand and the backhand.
3. **Follow with the feet.** He turns to the net, but curls after the puck when it leaves its place. He stops pushing when it is behind him.
4. **Near the net, play like Gather.** Within 22 metres the new rules are off, so the house player can shoot. Two small differences stay: Gather's waiting stick goes to its place in one step, not gradually, and he chases a lost puck again 0.03 seconds sooner.

**When it lets go.** The new hands are off when a rival's blade is within 1.25 metres of the puck, when the puck is in the air and when it comes faster than 12 m/s.

**With a teammate on the ice or after a fall it is Gather.** All new rules are off. We gave both brains 4,000 random moments of each kind, and they pressed the same keys every time.

We also showed Cradle the recorded matches of Gather against Rush, D01 to D04. It decides and nothing it says is played. Its hands come on after 10 of 16 losses with nobody near. The other 6 are within 18 metres of the net, where we leave the puck to the house player. In 1,873 decisions with the hands on, a rival had the puck in 3, and it lay at a goalie's stick in 13. **Cradle has no rule about goalies,** so it may poke at a puck that our own goalie holds.

[Its drill report](cradle.dev.json) does not say whether Cradle keeps the puck: the old drill ends when the blade reaches it. The blade ends 0.01 metres farther away than Rush's there.

### What happened in the game

**On 18 starts that nobody used to build it,** T01 to T18, Codex [played it from both sides](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8181439299). We [predicted this](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8180951333) before anyone had seen a shift ([film](https://dalfan4puck.github.io/PHL-Brains/film/cradle-test.html), [paired numbers](../../progress/compare/cradle-test.md)).

| Cradle against Gather, 36 shifts | Predicted | **Cradle** | The Gather it played |
|:--|--:|--:|--:|
| **Control, seconds per minute** | 11 (8 to 15) | **16.3** | 6.7 |
| Control while moving | no call | 14.1 | 4.6 |
| Starts ahead in control | no call | **16** | 2 |
| Metres closer to the net, per second held | 1.8 (0.9 to 2.7) | 2.0 | 2.1 |
| Shots, on target | 4 on target (1 to 8) | 22, **8** | 18, 7 |
| Goals | no call | 1 | 2 |

- **It keeps the puck even better than we thought.** On the same 18 starts two Gathers have it [6.9 and 7.0 seconds a minute](../../progress/runs/even-duel.json). Cradle's share of the controlled time is 17 points higher than theirs, on 16 of 18 starts (p = 0.0002).
- **It does too little with it.** More than twice the control gave one shot on target more than its rival, and it lost 1 to 2. Two Gathers got 3 each on these starts, so both sides shot better here. Two goals more or less mean nothing in 36 shifts, but the shots are the next job.

### The first six starts

Codex [played Cradle against Gather](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8180911868) on 29 December, D01 to D06 from both sides ([film](https://dalfan4puck.github.io/PHL-Brains/film/cradle-gather.html), [paired numbers](../../progress/compare/cradle-gather.md)).

| | Predicted | **Cradle** | The Gather it played | Gather against Gather |
|:--|--:|--:|--:|--:|
| **Control, seconds per minute** | 10 (6 to 16) | **13.6** | 7.4 | 6.3 |
| Control while moving | 8 (4 to 13) | 11.8 | 5.1 | 4.6 |
| Waiting | 5 (1 to 9) | 3.5 | 3.5 | 9.0 |
| [Metres closer to the net, per second held](../up_ice/README.md) | not predicted | 2.4 [1.8, 3.3] | 2.0 [0.9, 3.2] | |
| Shots, on target | 7, 3 | 5, 3 | 7, 3 | 7, 2 |
| Goals | no clear gain | 0 | 0 | 1 each |

- **It keeps the puck, on every start.** Its share of the controlled time rose by 10 points over two Gathers, on all six starts (p = 0.03). Almost twice the control of the Gather it played, and most of it at speed. It takes the puck up the ice too, but hardly better than that Gather did.
- **It does not shoot more.** Three shots on target, like the Gather on the other side.
- **We were wrong about D04 red.** We said to watch it from 4 to 10 seconds. Cradle lost its first carry at 0.33 seconds, chased a puck behind its own net and had no carry in that time.
- **Do not read the approaches.** The counter found only 14, with 12 first touches and 10 kept. It skips a skater whose blade is already at the puck when he arrives.
- **Its hands are quiet.** In open ice the blade moves 0.35 metres a second against the body. People move it 3.0. The feet do the work.

### Prediction, written before any real match

Cradle against Gather, D01 to D06, both colors, 30 seconds.

| | Gather against Gather, published | Cradle, predicted |
|:--|--:|--:|
| **Control, seconds per minute (main measure)** | 6.3 | **10 (6 to 16)** |
| Control while moving | 4.6 | 8 (4 to 13) |
| Waiting | 9.0 | 5 (1 to 9) |
| Approaches | 33 | 31 |
| First touches | 24 | 24 (18 to 29) |
| Kept | 15 | 16 (11 to 21) |
| Shots | 7 | 7 (3 to 11) |
| On target | 2 | 3 (0 to 6) |

- **We widened this range before any match.** It was 11 (8 to 16). Then our simulated rink failed a check on new hands, and most of the evidence for Cradle comes from there.
- **What the recordings alone allow.** If he had the puck in all the gaps after these losses, control would rise by 3 seconds per minute on D01 to D04 and by 9 on D05 and D06.
- **We expect longer carries,** not more first touches and no clear gain in goals.
- **Should not get worse:** shots, and the quick shot in D01 blue. Gather takes it at 1.1 seconds.
- **Watch D04 with our brain in red, from 4 to 10 seconds.** Gather loses the puck four times in a row there, at 5.2, 6.9, 8.7 and 9.6 seconds. Cradle should need one or two carries.
- **We are wrong if** control is 6.3 or less, or not above the Gather it plays. The entry is not worth having if it takes fewer than 3 shots.

SHA-256 from the check: `afa33aff18aa1493a3e70842375c273ab51212fb79e537a9dd9117c162fe6f0f`

```sh
python -m phl_brains check research/cradle/cradle.brain.json
python -m phl_brains match play research/cradle/cradle.brain.json --against examples/gather.brain.json --format 1v1-g --set dev --build B1692 --tapes --out local/cradle-gather
python -m progress.retrieval local/cradle-gather --details
```

### What a simulation says

Everything in this part is **simulated**, not matches.

**Read this first: the [pond](../../benchmarks/pond/README.md) cannot judge new hands.** It is our simulated rink. With the recorded wrists of [Tempo](../../examples/hands/README.md) it lost the puck too soon, in version 5 and still in version 6. Cradle has new hands. So the numbers below are no proof that it works, and a bad number would be no proof that it fails.

| Simulated, D01 to D06, both colors | Repeats | Control, s/min | Other side | Shots | Other side | Goals |
|:--|--:|--:|--:|--:|--:|--:|
| **Cradle against Gather, pond version 5** | 1 | **10.0** | 5.3 | 6 | 5 | 0–2 |
| Cradle against Gather, version 4 | 3 | 12.9 (11.6 to 14.3) | 5.9 | 23 | 11 | 5–4 |
| Cradle against Rush, version 4 | 2 | 15.6 (14.8 and 16.5) | 2.5 | 14 | 2 | 1–1 |
| Gather against Gather, version 5 | 1 | 6.3 | 6.3 | 2 | 2 | 0–0 |

- **These runs came before the real matches.** We ran Cradle once in version 5, with a repeat number that we had not used before. It was ahead on five of the six starts and far behind on D02, 3.8 against 10.8.
- **We built Cradle in versions 3 and 4,** so it may have learned their mistakes. The repository now has version 6, so you cannot repeat these rows.
- **Version 6 came after the real matches.** It gives 12.2 seconds against 5.1, and the game gave 13.6 against 7.4. That is no forecast, because version 6 was fitted to recordings that include Cradle.
- **Do not read the shots and goals as a forecast.** The pond is not good enough for that.

This repeats the number of version 6. It needs the [match setup](../../SANDBOX.md) without the game and takes about five minutes.

```sh
python -c "from benchmarks.pond.pond import play, table; table(play('research/cradle/cradle.brain.json', 'gather', seeds=[0, 1], processes=1))"
```

## What failed

- **Keeping the puck without going anywhere.** An earlier Cradle had 23 seconds of control per minute in the simulation, against 5 for Gather. But it circled in its own end, and took 1 shot to Gather's 9.
- **Losing the quick shot.** The next one let go of the stick near the net and turned harder toward it. It still skated beside the puck there, and the quick shot in D01 was gone. So now it plays like Gather near the net. That cost about 4 of the 16 seconds that were left.
- **Only turning the stick.** With the new hands but Gather's feet, the simulated gain was a third to a half as large. Following the puck with the feet did the most.
- **Aiming at where the puck will be.** In the simulation that was worse than aiming at where it is.
- **About 750 settings in all.** 440 were on an early contact model that was wrong, and we threw them away. The best of many looks better than it is.

## Limits

- **One opponent, one computer.** It has only played Gather, 1v1 with goalies. Nobody else has rerun it.
- **The face is open most of the time.** An earlier Cradle used the fully open face in about three quarters of its simulated decisions. The [stick recordings](../../examples/stick/README.md) hold few contacts like that.
- **It tires him.** In simulated six-second trials with the version before this one, half of the skaters ended with less than 36% stamina. Beyond 22 metres Cradle does not let him sprint with the puck.
- **Six starts.** The two colors of a start count as one sample. One long shift can move every number here.
- **We chose the distances** that make a rival near and a puck beside the blade. We saw all six starts in the simulation while we built this, so D05 and D06 are no clean check for the entry.
- **It does not fit into one file with Route.** Cradle uses 502 of the 512 nodes that a brain may have.

## Run it again

NumPy and four recordings of about 24 MB each. `--fetch` downloads them once to `local/rink`. After that it takes well under a minute and writes [results.json](results.json). The second line builds the brain from Gather, byte for byte, with Python alone.

```sh
python -m pip install numpy==2.3.5
python -m research.cradle.make_cradle
python -m research.cradle.run --fetch
```

`run.py` repeats the numbers from the recordings and the listening test. It does not repeat the simulated ones or the 4,000 random moments.
