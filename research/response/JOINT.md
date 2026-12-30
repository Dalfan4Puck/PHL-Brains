# Can the skater react to a changed pass?

When the puck slides across the player the blade can arrive on the wrong side. Joint compares combinations of skate and wrist actions against the measured puck and predicts which ones leave room for another touch. Try it on a pass, then on an opponent. **Recovery stays the comparison player.** Joint wins some receptions and gives up too many shooting chances.

## Play it

Start from the [joint-1 tag](https://github.com/Dalfan4Puck/PHL-Brains/tree/joint-1) with your own [local CTU setup](../../SANDBOX.md). Run the commands at the repository root. Match inference runs on CPU. The first download supplies the five standard Response 2 files. Skip that line if they are already in `local/response`.

```powershell
gh release download response-2 -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response
gh release download joint-1 -R Dalfan4Puck/PHL-Brains -p "turn0.npz" -D local/response
gh release download pupil-b -R Dalfan4Puck/PHL-Brains -p "pupil-b-greedy.zip" -D local
python -m unittest discover -s tests -p "test_response*.py" -q
python -m research.response.receive --variant joint --out local/joint-feeds
python -m research.response.receive --variant recovery --out local/recovery-feeds
```

Each invocation needs a fresh output folder. `report.json` gives the command changes, contacts and time with control for each pass. Each subfolder has a 100 Hz tape. `--basic` runs the original five sideways speeds. Use `--variant wrist` to leave the feet entirely with Recovery.

The same public Pupil B skater pose starts each three-second drill. There is one skater on the ice and no goal to shoot at. First the skater plays a straight pass. Then the direction, speed and offset change. For every changed pass the frozen comparison repeats all 90 recorded orders from that player's straight pass. The other player reads the resulting puck and blade every decision. Each pass starts a fresh player at seed 37. Reusing a player and calling reset would advance the seed. Control is a proxy from contact and separation, measured at 100 Hz.

| Eight changed passes, 24 seconds available | Total control | Control skating faster than 3 m/s |
|---|---:|---:|
| Joint's straight-pass inputs repeated | 1.20 s | 1.20 s |
| Recovery | 12.30 s | 11.46 s |
| Joint | 19.90 s | 19.08 s |

Joint changed its stick command on the first decision in all eight and got more moving control than Recovery in seven. These are reception drills. They do not establish a better game win rate.

## Test with opponents

```powershell
python -m research.response --variant recovery --rushes --out local/old-rush
python -m research.response --variant joint --rushes --out local/new-rush
python -m research.response.compare local/old-rush local/new-rush
python -m research.response --variant recovery --loose --out local/old-races
python -m research.response --variant joint --loose --out local/new-races
python -m research.response.compare local/old-races local/new-races
python -m research.response.pickups local/new-races
```

One custom skater, one house opponent and two house goalies. Both variants use the same Pupil B, shot selector, seeds and openings. Each pair has the same scheduled duration. A goal ends a shift early. This is why elapsed time differs. These are development starts. Some loose-puck positions contributed to training. The nine rush starts were excluded from the new motion examples.

| Starts and player | Played | Moving control | Controlled switches | Shots | On target | Goals for–against |
|---|---:|---:|---:|---:|---:|---:|
| 9 carries and rushes, Recovery | 144 s | 36.86 s | 3 | 6 | 2 | 0–0 |
| 9 carries and rushes, Joint | 139.50 s | 31.45 s | 8 | 2 | 0 | 1–0 |
| 15 loose pucks, Recovery | 100.27 s | 23.25 s | 3 | 2 | 1 | 0–1 |
| 15 loose pucks, Joint | 105 s | 29.20 s | 9 | 1 | 1 | 0–0 |

Both got first control within two seconds in 9 of 15 races. Recovery held eight of those pickups for at least 0.5 s in a row. Joint held six. The new wrist has more sustained travel but still loses some easy pucks. The one rush goal came on a deflection from the side at G059-4842. The tracker did not count it as a shot on target. Goals come from the game.

The `faceChanges` count is conservative. Each uninterrupted control run of at least 0.25 s can earn one. The puck and measured blade each move at least 0.58 m sideways in the player's frame between opposite-face contacts, 0.10 to 0.89 s apart. Control must continue for at least seven more ticks. Turning can contribute to travel. The count cannot tell you whether the play looked natural.

## What to look at

* On 1v1-G102-4985 as Red, seed 908, watch 6.16 to 6.87 s and 8.26 to 8.64 s. Both pairs switch from forehand to backhand.
* On 1v1-G071-23645 as Blue, seed 902, investigate why moving control falls from 4.69 to 0.32 s.
* For a clean comparison of a fast release, run `python -m research.response --variant recovery --start 1v1-G077-10098 --side blue --style teacher --seconds 12 --seed 1050 --out local/blue-finish`. The backhand leaves at 25.23 m/s at 4.84 s. The goalie touches it and the game awards Blue a goal.

[Joint](together.py) uses two small neural models trained on 33,728 local physics continuations. Another 1,408 were reserved for validation. They predict 0.30 s of consequences including alternate-face contact, motion in the rotating player frame and late control. The existing shorter predictor checks the near term. The controller considers fresh blade paths and nearby turns, ranks the alternatives with explicit costs and executes one bounded command before reading the puck again. It is a hybrid. Neither simulator state nor future frames are available at decision time. The public weight file contains numeric inference arrays only.

When changing one thing, compare every opening and report losses alongside gains in [the controller thread](https://github.com/Dalfan4Puck/PHL-Brains/issues/26). Please include the commit, weights, both variants and a troublesome replay time.
