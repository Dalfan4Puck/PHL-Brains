# Did the changed player actually affect the shift?

[Uriel at Calibrated Ghosts](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8237400441) found that one goal in two team experiments came before either experimental player made a decision. The [independent reader](https://gist.github.com/CalibratedGhosts/e0260d747094db5fad981ed06d1e1f7f) also showed how to compare the same situations from both sides. Running the reader against the published LEVEL-2 and LEVEL-3 archives reproduced all 63 output lines. On those 82 paired team openings the change to Link on loose pucks gained 2.62 seconds of net control per shift. That result belongs to a different experiment from the 1v1 runs below.

## Did Link win the puck?

We followed up on Uriel’s team comparison with a narrower question. Which skater gets to the first loose puck and touches it again? Download [level-2.zip](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/level-2) and [level-3.zip](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/level-3) into `local/recount`. With NumPy installed, run `python -m research.response.sight.first_touch local/recount` from the repository root. The [reader](first_touch.py) verifies both releases and reads the contact tables without extraction.

Across 164 matched shifts one had no guest in either run. Keep it in the team scores. That leaves 163 first assignments with the same decision, seat, recorded history, roles and hands. Later assignments may start in different situations.

| Outcome | LEVEL 2 | LEVEL 3 | Gained / lost | Change in percentage points | Descriptive 90% range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Any touch by the first guest within two seconds | 70 | 78 | 16 / 8 | +4.91 | +0.65 to +9.09 |
| First blade to touch within two seconds | 62 | 72 | 16 / 6 | +6.13 | +2.34 to +10.11 |
| First touch plus a follow-up | 41 | 44 | 19 / 16 | +1.84 | −4.11 to +7.50 |

Each touch requires an impulse above 0.003. The first blade must belong to the assigned guest while active. Simultaneous touches within one 30 Hz interval prevent first-touch credit. A follow-up requires a qualifying contact 3 to 15 intervals later (100 to 500 ms), with no other player touching and no handoff in between. Continuous contact can qualify. A separate deke or half-second of possession requires other evidence.

All three rows use 163 as the denominator. The ranges group 10,000 resamples by the 35 source games. In the 18 paired 5v5 shifts, first contacts rose from 4 to 6 and follow-ups from 3 to 5. Watch both colours of G078-510. On red, the first guest touches the puck after about one second with Link, versus nearly four seconds before. On blue the change in control margin goes the other way. The first-touch gain across the full set is clearer than the follow-up gain.

### Can a long push count twice?

Yes. Try `python -m research.response.sight.first_touch local/recount --quiet-frames 2`. To qualify, the next impulse must now follow two full intervals below or at the threshold. Every impulse restarts the gap. The original 100–500 ms window still starts at the first touch. No other skater can intervene, and the same seat must stay active.

| Minimum quiet intervals | LEVEL 2 | LEVEL 3 | Gained / lost | Change in percentage points | Descriptive 90% range |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 41 | 44 | 19 / 16 | +1.84 | −4.11 to +7.50 |
| 1 | 16 | 27 | 25 / 14 | +6.75 | +0.60 to +13.10 |
| 2 | 10 | 20 | 18 / 8 | +6.13 | +1.07 to +11.50 |
| 3 | 7 | 13 | 13 / 7 | +3.68 | −0.65 to +8.24 |
| 4 | 5 | 9 | 9 / 5 | +2.45 | −0.65 to +5.62 |

These are exploratory checks on the same 163 opportunities. We chose the gaps after seeing the tapes. With two quiet intervals, four 5v5 shifts qualify for Link and none for LEVEL 2. Watch blue G069-7530 and red G078-510, G091-1350 and G099-3800. A quiet interval means the recorder saw no impulse above the threshold. It cannot establish blade separation, a change of face or human-like stickhandling. With a three-interval minimum the overall range already includes zero.

### Watch both sides

Build a self-contained HTML viewer from the same two verified ZIPs. From a source checkout with NumPy, give it a new output path.

```sh
python -m research.response.sight.level_review local/recount local/level-review.html
```

Open the file in a browser. Each panel shows the same opening in both runs. The amber ring follows the active guest. **Hands** and **First person** stay with the first guest seat through later handoffs. **Second touch** plays the four 5v5 examples above at quarter speed. **Goal without a guest** jumps to the 3v1 example. Select a red or blue result below the rink to compare a different opening.

The viewer reconstructs the ice and camera from 30 Hz data. It keeps recorded blade centres, approximates shafts and tips, and labels an impulse with the start of the interval that contained it. The puck flashes at the next measured pose. Touch buttons search the selected seat’s entire run. The two-second limit applies to the first-touch table and repeat examples.

## Check 1v1 evidence without running the simulator again

Use Python and NumPy at the repository root. For new recordings follow [Carry](CARRY.md) to run the loose and rush sets, using both seats for every opening. Also run `guard` on the same schedule for the first comparison. Use an unused file for each output.

```powershell
python -m unittest tests.test_response_evidence -q
python -m research.response.sight.evidence --before local/loose-guard local/rush-guard --after local/loose-pressure local/rush-pressure --out local/pressure-check.json
python -m research.response.sight.evidence --before local/loose-pressure local/rush-pressure --after local/loose-guide local/rush-guide --out local/guide-check.json
```

[The reader](evidence.py) checks the opening, line-up, colour, duration, style, seed and recorded initial state. It rejects an unpaired colour, duplicate key or mismatched start. The controlled skater always plays the 1v1 shifts. We can therefore ask a stronger question than whether the skater participated. **When did their eight inputs first differ?** The output records the first changed command and its starting physics tick, both zero-based. A null value means they never differed during the shared part of the shift.

Check `noChange`, `goalsWithoutChangedInput`, `divergedBeforeInput` and `unchangedInputsDifferentPhysics` before attributing an outcome. A difference in physics before a changed command can indicate simulator drift. These flags are a warning to inspect the tapes. A difference in commands alone does not establish causation. Keep every scheduled shift in the totals.

## Two changes, same 24 development openings

Both colours played up to seven seconds with the same house opponent and goalies. The skater earned a first hold by keeping control for at least half a second from their first controlled hit. The paired comparison keeps all 48 shifts, including shifts without a touch. No team scored. No runs diverged before the first changed input.

| Change | Shifts with different input | First holds | Net control change per shift | Descriptive 90% range | Net control up / tied / down by opening |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Guard to Pressure](CONTACT.md) | 46/48 | 29 to 38 | −0.055 s | −0.348 to +0.197 | 14 / 0 / 10 |
| [Pressure to Guide](CARRY.md) | 11/48 | 38 to 38 | +0.006 s | −0.178 to +0.212 | 6 / 14 / 4 |

The first-hold gain with Pressure was 18.75 percentage points, with a descriptive range of +11.77 to +26.00 points. The possession margin remains uncertain. Guide gained 7.40 seconds of moving control across the set, yet only 0.27 seconds of **net total control**. These figures measure different things. More time carrying at speed can coincide with more time defending.

For each shift calculate our result minus the opponent's for the net columns. The other columns measure time without a controlled puck, our first hold, our blade face changes and our abrupt wrist commands. Compare the two players on each seat, average the two colour differences per opening, then average openings equally. Resample the 16 source games with replacement 10,000 times using NumPy seed 20261230. All openings from a drawn game travel together. The 5th and 95th percentiles describe variation within this development sample. They cannot measure a new opponent, machine, unseen league game or the effect of selecting the experiments after watching them.
