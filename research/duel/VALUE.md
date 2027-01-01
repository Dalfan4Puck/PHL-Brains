# Does the stride itself improve the route?

The [pickup learner](ARRIVE.md) aimed for the difference between
average and winning paths. It never changed an action. If the
difference is small compared with the actual effect of a single
button, leaving the skater alone can always be the nearest
choice. Yet that small difference may still tell us which side
offers the best chance of control.

## Before the next fit

Use one network to estimate the physical effect of a stride
and a second to predict **the value of a metre of movement**
in each direction. The inputs to both are player observations.
This tests a direction even when the size of the stroke and the
size of the difference between average paths disagree.

- Predict travel on [the first practices](CATCHUP.md), updates
  19–144, and freeze the four trajectory forecasts.
- On updates 145–320 of that same run, predict how the trajectory
  changes if we alter one key group at a time. Centre each change
  at the mean under the actual randomized probabilities for that
  group. These probabilities, and the recorded keys, are training
  data only.
- Learn a value for each axis of displacement after 0.2, 0.4 and
  0.6 seconds. Estimate both the average outcome of a state and
  the contribution from the sampled deviations. Use the 0.75 s
  pursuit objective with an extra 0.6 per second of our control
  and half the original credit for proximity without rival control.
  A clear that stops a beaten rush can still help even when the
  checker cannot catch the puck.
- For each alternative compare the value of its predicted movement
  with that of the ordinary movement. Prefer a change only if the
  average gain, less 0.60 times the spread across the four fits,
  exceeds 0.015. No experimental action on the wrist.
- Check the new choices on the separate 96-update sparring run
  with seed 593447, ordinary contact credit and new random draws.
  That run shares games and training starts. Its outcomes have
  informed earlier studies. No matches or reserved practice games
  contribute to either fit.

Expect more possession margin under pressure, with a separate
check of each problem. During a chase use the original
[catch-up rules](CATCHUP.md). For a loose puck use the original
[arrival rules](ARRIVE.md). Keep the same minimum of 250 supported
decisions in each and the same independent practice requirements.
Report all choices and the cost on the opposing side even if the
other problem fails. Test only the qualifying part in new shifts.
No deployment or change to the house player.

## The route model can see the stride, but cannot choose it reliably

The first forecast saw 92,018 choices. The value model saw a
further 110,998 and 41,461. The contact practice supplied 4,605
tapes (three missing), with 62,299 eligible choices. Here are
the two checks on those practices.

| Check | Pursuit | Loose race |
| --- | ---: | ---: |
| Decisions | 11,604 | 15,776 |
| Position error at 0.60 s coasting | 86.1 cm | 85.8 cm |
| With the chosen stride | 32.4 cm | 31.8 cm |
| Puck prediction error at 0.60 s | 120.1 cm | 68.0 cm |
| Suggestions to change | 14 | 95 |
| Supported changes | 8 | 23 |
| Estimated change in own time | −60 ms | −106 ms |
| Estimated change in rival time | +25 ms | +98 ms |
| Estimated change in margin | −85 ms | −191 ms |
| 95% interval, margin | −353 to +206 ms | −442 to +18 ms |
| Change in original practice reward | −0.113 | +0.061 |

The estimates cover only the small supported subsets and are
corrected separately. They need not add exactly. Both margins
include zero within the interval. These are decisions in previous
practice, **not** match results. The suggested changes were all to
drive keys, with no turns. Both checks are far short of the agreed
250 supported changes. CPU and CUDA chose the same actions.
No skater was exported. The forecast knows much more about
where the skater will be than where the puck will be.

```sh
python -m research.duel.stridepath rally63 18 144 path261a.npz
python -m research.duel.stridepath rally63 144 272 path261b.npz
python -m research.duel.stridepath rally63 272 320 path261v.npz
python -m research.duel.stridepath poke73 0 96 other273.npz
python -m research.duel.stridevalue path261a.npz path261b.npz path261v.npz other273.npz value273.json value273.npz --device cuda
```
