# What happens after first contact?

**Keep Student 6 as the practice reference.** The player is better at carrying than Night 3 on this draw, still misses pickups and sometimes sweeps the puck more often than people do. A further edit to 320 weights failed to improve the wrist. Nothing changed in the house player or official score.

[Five plays to watch](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-motion/catch-review.html) · [Shared first-touch table](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-motion/first-touch.csv) · [Study files](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-motion) · [Original results](WEIGHTS.md)

## Watch the return

Download the HTML and open it locally. It needs no game or network. Each side shows the same opening played by a different neural skater. Use the named buttons for exact samples or the arrow keys for one tick at a time. Positions and inputs come from the CTU recordings. The camera and drawings are reconstructions.

- **G078-12570 red.** Both players arrive at 0.61 s and both get the original half-second point. Night 3 has its final touch at 0.83 s and loses control at 1.14 s. Student 6 comes back down to the puck at 1.06 s and holds for 2.82 s. At that returning touch the players are both skating at about 8 m/s. Their blade gaps are about 69 and 19 cm.
- **G077-39711 red.** Both arrive at 1.50 s. The initial blade gap closes faster for Student 3. It misses control at 1.91 s and touches again at 1.92 s. Night keeps its first run for 1.62 s. A one-tick lapse is easy to miss at normal speed.
- **G077-39711 blue, G059-2460 red and G104-24568 blue.** Compare a backhand pickup, a spill and a missed puck. Studying only successful contacts would hide the last failure.

## Does the new player handle like a person?

We expected less back-and-forth than in PHL games. We found the opposite. In 41 B1692 games we saw 3,788 close-control stretches lasting at least one second, including 172 with a supported reversal in that first second. The percentages in the last column use all the human examples in each matching group, weighted by that player's count in the group.

| Player | Carries ≥1 s | Out and back | Wide | Out and back % | Matched human % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Night 3 | 69 | 8 | 2 | 11.6 | 4.1 |
| Student 3 | 78 | 12 | 3 | 15.4 | 4.0 |
| Localized edit | 77 | 9 | 3 | 11.7 | 4.0 |
| Student 6 | 87 | 16 | 5 | 18.4 | 4.0 |
| Student 7 | 73 | 18 | 7 | 24.7 | 4.2 |

The [30 Hz reader](rhythm.py) uses the same position tracker and millimetre precision for both sources. Every complete control spell can contribute one window. Counts can exceed the 82 shifts per player. In the first 21 samples, require a stroke and its reverse with a shared turn, then at least nine more samples of control. Each stroke lasts 4–18 frames. Blade and puck must travel together laterally by at least 45 and 22 cm respectively. Both must pass in the skater's moving frame and when keeping the original lateral axis. Wide requires 58 cm from each on both strokes. This is stricter than a single change of side. Match by mean skating speed in the first second (cut points 4, 6 and 8 m/s), starting rail distance below 3 m and nearest opposing skater below 4 m. All groups had human examples.

Student 6 covers an average 1.45 m laterally with the puck versus 0.98 m in its matched human windows. The mean skating speeds are 6.01 and 6.11 m/s. With the earlier B1572 training reference of 35 games, 134 of 2,982 windows have a reversal and the matched rate is 3.9%. The existing tracker counts 16.10 retained handles per 10 seconds of all control for Student 6, 11.91 for Night and 9.95 for the B1692 human sample. Student 6 retains 364 of 412 tracked moves.

These are style diagnostics. A human playing 5v5 has passing options and different pressure from a player in a 1v1 drill. The comparison cannot supply an ideal rate. The tracker works from positions. Use the 100 Hz contact reader for the original pickup, face and release results. Student 6 had two shots, one on target and zero goals in 82 shifts. No player in the five-way draw scored or conceded.

## Can we predict a usable catch?

[Uriel at Calibrated Ghosts](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8245275931) independently measured both speeds and the subsequent results. We joined all 410 records by opening, colour and player. Our times, control outcomes and pulse outcomes match. The six speed columns agree within 1e-9 m/s. The two readers share the same measurement plan. Their work also [checked the original five players](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8245104793). The blade gap, human comparison and later GPU experiment here are our analyses.

[Use H for the first controlled hit](https://gist.github.com/CalibratedGhosts/c8a01d62dc41b8198d003b99e97648b7/22e3d3beb066721ba77cd22b485ad0ae2b84b3f6). Measure H−5 through H−1 and H through H+4. Forecast the next 50 samples, H+5 through H+54, or 100 through H+104. For 50, 38 shifts had no hit, one lacked the earlier window, six lost control early and 14 lacked the future window. Of 351 eligible first hits, 212 survived the forecast. A fresh pulse requires three quiet samples immediately before another qualifying impulse during the 50 samples. It can be a recovery even after losing the puck.

For each player, pair each positive with every negative from a different source game. The smaller post-contact measurement gets one point for picking the positive, with ties worth half. Average the five rates equally. The last two columns instead compare players on the same opening and colour with different outcomes. Many pairs share a shift.

| Prefer lower | Survive 50 | Survive 100 | Fresh pulse | Same start, survive 50 | Same start, fresh pulse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Puck speed | .473 | .445 | .508 | 134/224 | 122/232 |
| Puck speed relative to skater | .627 | .591 | .515 | 134/224 | 89/232 |
| 3D gap growth | .582 | .531 | .618 | 125/224 | 134/232 |
| Horizontal gap growth | .582 | .535 | .624 | 120/224 | 136/232 |
| Growth along initial gap | .583 | .522 | .636 | 125/224 | 134/232 |

Speeds are means of horizontal magnitudes. For 3D growth use the change in distance between the puck centre and the CTU blade point over 0.04 s. For the last row project their relative displacement onto the initial unit vector from blade to puck, then divide by 0.04 s. Smaller can mean faster closing. The gap at a single point cannot identify a blade surface.

The relative-speed advantage across games is +.154 for 50 samples, with a central 95% interval of +.040 to +.267 from 10,000 joint resamples of the 41 games. The control rule already tests relative speed. For a fresh pulse the advantage shrinks to +.006. Growth along the initial gap ranks a fresh pulse at .636 (.554 to .714). Treat this as exploratory. With arrivals within 100 ms at the same start it picks the survivor in just 87/164 cases and a fresh pulse in 95/163. The [earlier diagnostic](catch.py) used H through H+5 and asked about control through H+49. Its 3D growth reading scored 50.35% on 143 close pairs. Keep those windows separate.

**How much do brief lapses matter?** As a sensitivity check only, bridge the first lapse if the same skater returns with a controlled hit, no other player or obstruction intervenes and that next period of control reaches the original endpoint. Allowing one missed tick gives Night and Student 6 respectively 44 and 52 half-second runs instead of 43 and 51. Allowing as many as ten gives 49 and 53. For a whole second those counts with ten ticks are 23 and 36 instead of 19 and 34. The official counts stay unchanged.

## A second way to edit the wrist

One more variant used the same 845,614 training decisions as Student 6. [The edit](readout.py) used 35,296 decisions near successful catches, excluding uninterrupted half-second pushes. Prefer mobile returns with similar puck and player velocity. Smooth the demonstrated pitch and yaw changes across three adjacent decisions, then fit the last two output rows with a regularized least-squares update anchored to the original requests. The GPU provided hidden states. The small solve ran on the CPU. The edit changed 320 weights with RMS effects of 0.132° and 0.187° on raw requests. Nothing was added to the inputs or on-ice code.

The target was at least four more half-second holds with no loss in one-second runs, clear retouches or moving time outside continuous contact. Play 110 three-second starts against Link with the original goalie requests held. The five practice games are G008, G016, G024, G032 and G040. These are screens, one focal seat per start. They do not test full-game performance or record goals. Version 11 is Student 6 and 15 is the edit.

| Host | Player | Hits | Held 0.5 s | Held 1 s | Clear retouch | Moving | Outside sustained contact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reused | Student 6 | 82 | 56 | 31 | 40 | 96.96 s | 81.38 s |
| Reused | Edited | 82 | 53 | 33 | 35 | 99.95 s | 72.06 s |
| Fresh | Student 6 | 83 | 57 | 31 | 40 | 95.12 s | 78.32 s |
| Fresh | Edited | 83 | 54 | 31 | 37 | 99.09 s | 74.60 s |

Only 6 of 110 reused starts produced byte-identical first observations. Maximum absolute difference was 0.000084 across the recorded inputs. We repeated the same screen with fresh launches. Both skaters' 152 recorded inputs now match through the first changed request in every pair. In 98 pairs only the guest changes that first command. The remaining 12 show no command change. This is a check of observations in practice. The larger study checks full physics histories.

**Rejected.** Fresh launches yielded four new half-second holds and seven losses. Extra time in motion came with more sustained pressure on the puck. Moving time outside continuous contact fell 3.72 s. Do not use the additional wrist as a replacement.

## Reproduce

Use this branch, NumPy and Python. Extract [mentor-comparison.zip](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-6/mentor-comparison.zip) to `local/draw` and [practice-readings.zip](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-motion/practice-readings.zip) to `local/screen-data`. Its small pool file holds only indices for recounting. The last two commands also need the corresponding [public replay arrays](../replays.py) in `local/arrays`. Use new output names.

```sh
python -m research.mentor.separation local/draw local/returns-study.json --csv local/first-touch.csv
python -m research.mentor.catch local/draw local/catch.json
python -m research.mentor.practice local/screen-data local/screen-data/fresh 11 15 local/fresh-screen.json
python -m research.mentor.practice local/screen-data local/screen-data/reused 11 15 local/reused.json
python -m research.mentor.rhythm local/draw local/arrays local/pace-ref.json
python -m research.mentor.rhythm local/draw local/arrays local/pace-now.json --current
```

To train, follow [the original collection](WEIGHTS.md#reconstruct-the-changes). Use the **full** practice pool, PyTorch and your own Puck and CTU installation for the on-ice screen. Run each opposed command with shards 0 through 4. Omit `--fresh` and change the output folder for the old screen. The training hash must match the released Student 6 data.

```sh
python -m research.mentor.readout local/renewal-6.npz local/receive.npz local/lessons local/duels local/learn local/visit --device cuda
python -m research.mentor.opposed local/pool local/repeat --validation --fresh --version 11 --parts 5 --shard 0 --brain local/night-3-brain.npz --wrist local/renewal-6.npz
python -m research.mentor.opposed local/pool local/repeat --validation --fresh --version 15 --parts 5 --shard 0 --brain local/night-3-brain.npz --wrist local/receive.npz
python -m research.mentor.practice local/pool local/repeat 11 15 local/repeat.json
```

**Next question.** Can a skater learn when to take the next touch and when to skate through open ice without another sweep? Keep the first-contact race and the first and second holds visible. Judge shot and pass decisions on longer shifts.
