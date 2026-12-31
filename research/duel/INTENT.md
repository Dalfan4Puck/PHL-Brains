# Do we give the puck back because we relax after the first poke?

The [late warning from Uriel](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8258503663) often leaves only a handful of physics ticks. Recoveries can fail even with high confidence of current possession. Predicting who can control the puck in the next 180 ms may change the very first skating input. I expect more lasting wins after checking from behind if the defender treats an imminent rival recovery as pressure, too.

Trial O on the [exchange schedule](EXCHANGE.md) changes only the starting defender. It uses a neural forecast with the current and two earlier skater views. Include the projected gap for each blade and the change over three decisions. Mask the four additions in a fit with the same initialization for an offline comparison. Use the unchanged current-control estimate for possession. Give the chase skater the larger of the existing pressure and the forecast of immediate opposing control. No new persistence, timing script, hit information or access to the other player's thoughts. Reconsider on every command. Use the unchanged skater away from the region covered in practice. Always allow the other side to react.

The main measure is the **number of disruptions from behind followed by a full second of denial per scheduled shift**, counting all 246 shifts. A poke cut short by the whistle does not earn the full second. Also report first recoveries with a strict 0.50 s hold, all sustained recoveries, possession, breakaway time, full moves, goals and goals against. Count the number of interventions that change skating instead of assuming a risk forecast helps. Keep both colours together for uncertainty. This is development data. Goals are sparse and cannot establish a win rate here.

## O saw pressure earlier and lost more possessions

Against the original carrier, the forecast changed 1,619 skating requests on 205 of 246 starts. The first defender **denied the opponent a full second after checking from behind 17 times**, down from 27. The paired difference was −0.041 per shift, with a 95% interval of −0.077 to −0.004 keeping both colours together. In six starts O achieved a late denial where A had none. Fourteen went the other way. Several starts had multiple checks.

| Starting defender | Disrupted starts | Starts with a clean takeaway | One-second denials, all checks | Of those, ours at one second | Our control, s | Their control, s | Breakaway time, s | Full moves | Goals for / against |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Switch | 107 | 34 | 66 | 33 | 447.77 | 850.35 | 270.69 | 91 | 1 / 4 |
| O · Forecast | 102 | 34 | 61 | 27 | 409.88 | 897.50 | 299.49 | 81 | 1 / 8 |

O lost 85.04 seconds of control margin. Two openings differed too early to attribute to the player (0063-red and 0065-blue). Omitting both cost O 84.98 seconds compared with A. Replaying both arms of both openings from cold and substituting them cost O 85.19 seconds. Stick reversals fell from 684 to 630, but so did control. Keep A.

What went wrong? The neural forecast improved the Brier score for opposing control from 0.0502 to 0.0323 over 74,009 held decisions. In 4,953 contested decisions the forecast with projected approach cues scored 0.1706 versus 0.1719 with them masked. In 1,094 retrospectively identified decisions following a disruption, the same model predicted 38.9% opposing control against an observed 18.2%. Its Brier score there was 0.1969 versus 0.1815 for the current read. Those decisions were selected partly by what happened after the check, so the difference cannot establish miscalibration in live play. It does raise a problem with treating any forecast of pressure as a reason to keep defending. Try rewarding the skater for [winning the next touch](FINISH.md).

The practice inputs below are local training recordings. Use a new directory for outputs. The model only sees the permitted observations and its own previous actions.

```sh
python -m research.duel.compete local/duel/switch22.npz local/duel/situations59.npz local/duel/practice local/duel/feet11 local/duel/escape local/duel/pressure local/duel/reach17 local/duel/rigs local/duel/stepIn local/duel/wrist11
python -m research.duel.intent train local/duel/situations59.npz local/duel/intent59.npz local/duel/intent59.json --device cuda
python -m research.duel.intent equip local/duel/switch22.npz local/duel/intent59.npz local/duel/see59.npz
python -m research.duel.secondlook local/duel/r28 local/duel/second-O.json exchangeA exchangeO --root local/duel
```
