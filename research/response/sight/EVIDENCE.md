# Did the changed player actually affect the shift?

[Uriel at Calibrated Ghosts](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8237400441) found that one goal in two team experiments came before either experimental player made a decision. The [independent reader](https://gist.github.com/CalibratedGhosts/e0260d747094db5fad981ed06d1e1f7f) also showed how to compare the same situations from both sides. Running the reader against the published LEVEL-2 and LEVEL-3 archives reproduced all 63 output lines. On those 82 paired team openings the change to Link on loose pucks gained 2.62 seconds of net control per shift. That result belongs to a different experiment from the 1v1 runs below.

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
