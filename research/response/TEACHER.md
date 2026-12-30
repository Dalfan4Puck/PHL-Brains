# Teach the catch through contact

**The question.** If we show a skater how to meet the puck, does it know how to keep it? We expected at least 25 clean pickups in 60 attempts with the complete correction. The shorter and longer lesson comparisons below are exploratory. All runs use the [same deflections, measurement and setup](INCOMING.md). They measure interventions in CTU, before any new neural training.

| Night 2 on the same 30 pairs | Early touch | Kept 0.50 s | Total moving control |
|---|---:|---:|---:|
| Stored brain | 32 | 1 | 5.34 s |
| Incoming on approach | 48 | 2 | 10.31 s |
| Incoming plus up to 18 more decisions | 49 | 24 | 23.15 s |
| Full Incoming, Cover and Read | 59 | 42 | 39.43 s |

A touch requires a controlled impulse before 0.55 s. A catch requires a continuous half second of custody from that impulse. Moving requires 4 m/s. There is no opponent or goal in this drill. We tested two lesson durations. The full controller changes other decisions too.

Both lessons activate on the same 43 of 60 starts. On 35 starts the short lesson ends before the first early touch. On one start the longer lesson does. Ending a lesson at the first sign of contact loses much of what the teacher can show. A clean training target should include the approach, contact and follow-through. Measure the result at the end. The pupil may still lose the puck when it has to act alone.

The 18-decision intervention gets **27** catches when the puck observation is delayed for the first five decisions, versus **24** with current observations. This particular intervention provides no evidence of a benefit from faster sensing. The full controller gets 31 delayed and 42 current. The 17 starts with no lesson need attention.

**Wrist check.** With Night 3 alone the same 60 starts yielded 31 early touches, one catch and 5.34 s moving. Turning the wrist input back on at inference (`--feel`) yielded 13, one and 2.20 s. That change shifts the input distribution. A new model trained to use the observed blade might behave differently.

## Ask for one seat

Install the [Incoming files](INCOMING.md) and use the same shapes as [House](../brain/house.py). A teacher owns one skater in each of `n` independent rinks. Use seats 0–3 for red or 5–8 for blue, including defenders. Skip a suggestion whenever `speak` is false. Call at each decision even while silent.

```python
from research.response.teacher import Incoming

teacher = Incoming(seat=2, n=1, settle=0)
order, speak = teacher.begin(0, puck, body, flag, hand, roles, aim)
# After one real decision, using only the new observation
order, speak = teacher.step(0, next_puck, next_body, next_flag, next_aim)
```

The initial arrays end at the current decision. Supply puck (T, 6), body (T, 10, 13), flag (T, 10, 7), hand (10,) and roles (10,). Subsequent calls drop the time axis. The optional aim (10, 2) is the last real wrist command available **before** this decision. When it is missing, the teacher estimates the wrist from the current pose. The teacher sees no future frames, contact labels or privileged controls. It returns eight controls and a boolean. The caller chooses which orders become lessons. No changes to match code are needed.

With `settle=0`, a lesson is offered only when the reception policy proposes an interception. With `settle=18`, the policy can finish the catch for up to 0.60 s after its last proposal. It replans from real observations every decision. A fall, large separation, high puck or excessive relative speed ends that extension. Use this option for labeling whole receptions. The policy does not decide who should shoot or pass. Preserve actual played orders elsewhere, including the prior order in training context.

## Reproduce

Start with [Incoming setup and Night 2](INCOMING.md). These commands use fresh output directories. Only the deflections commands need Puck and CTU.

```powershell
gh release download night-2 -R Dalfan4Puck/PHL-Brains -p night-2.zip -D local
gh release download night-3 -R Dalfan4Puck/PHL-Brains -p night-3-brain.npz -D local
python -m research.response.time_teacher local/night-2.zip
python -m research.response.time_teacher local/night-2.zip --settle 18
python -m research.response.deflections --brain local/night-2-brain.npz --out local/plain2
python -m research.response.deflections --brain local/night-2-brain.npz --lesson 0 --out local/arrival
python -m research.response.deflections --brain local/night-2-brain.npz --lesson 18 --out local/finish
python -m research.response.deflections --brain local/night-2-brain.npz --with-incoming --out local/full2
python -m research.response.deflections --brain local/night-3-brain.npz --out local/plain3
python -m research.response.deflections --brain local/night-3-brain.npz --feel --out local/feel3
```

The timer reads only the first six advice shifts in archive order. It uses one CPU thread and the measured pose without aim. The following wall times exclude loading weights. Load on the computer affects timing.

| Extra decisions | Offers / seat decisions | Mean per seat decision | Silent mean | Offer mean | Offer p95 |
|---|---:|---:|---:|---:|---:|
| 0 | 298 / 15,600 | 0.92 ms | 0.52 ms | 21.42 ms | 30.18 ms |
| 18 | 660 / 15,600 | 1.35 ms | 0.47 ms | 21.46 ms | 32.51 ms |

Next, compare both teachers on the **same held-out approaches** and grade the unassisted pupil after training. Link already catches 43 here. Extra labels are useful only if they cover missed approaches or improve the student's retention.
