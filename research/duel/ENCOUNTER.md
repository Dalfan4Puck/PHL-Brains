# Can the puck carrier beat an adapting defender?

In [one replayed challenge](ANSWER.md), even a corrected read
a tenth of a second before an interruption failed to prevent it.
In the [older 49-response lesson](TIGHT.md) player choices were
short fixed offsets at close range. Start earlier. Use a neural
estimate of both moving blades and a live response that bends
with the opponent. Keep the underlying skater in charge of
every stride. Either player can change roles on the ice.

## Prediction before collecting

A defender trained to choose between leaving the stroke alone,
pulling the puck into control and driving through to knock it clear
should gain possession margin against the unchanged carrier.
Then a carrier that practices against that defender should protect
more of the **same carry** than one trained only against the
original. The primary carrier outcome is time before the current
unbroken hold ends, capped at one second. Measure this from the
decision and only for holds already underway. Keep all attempted
starts, missed estimates and the score visible. Never use post-hoc
ownership, contacts, the other player's current commands or future
positions in a policy.

Both roles must improve overall control margin against the opponent
they trained to face, without more goals against or a drop in goal
difference. Also require no loss of moving control and no extra
rapid reversals. Require at least ten changes and no loss of clean
recoveries or combined late recoveries and safe clears for a defender.
Require no loss in the original carry for the protection choice.
Report absolute times, loose play, attack, danger, switches of face,
long pushes, opposite responses and goals. Keep both repeats.
A new player needs the whole [development draw](EXCHANGE.md)
with reacting goalies before any match claim.

## Practice design

Use the same 3,400 training openings and separation by game as
[the wrist study](PATHS.md). The usual multiples of seven are
reserved for checking. Both skaters independently use the original
[Switch](EXCHANGE.md) player. Each also runs the neural possession
observer, the [other stick predictor](ANTICIPATE.md) and a
[model of the response to their own stick commands](REACH.md).
These extra estimates cannot change the ordinary skater's inputs
when the new decision is declined. Start the experiment at the first
common opportunity. The players need not agree on who has it.
Replay three choices for each skater against all three replies and
repeat the unchanged pairing in random order. Keep the previous
commands, restore recurrent states and check physics alignment.
Use fixed goalie inputs in practice only.

Fit on both players' separate observations. For learning who will
answer a change use predictions made while withholding complete
training games. Never pick a move on the basis of what that particular
rival actually did in the same recording. The held games cannot be
used to fit either policy or choose the training length.

## How the players answer

On the first common opportunity within 52 decisions, replay
the 45 decisions from that point or to a goal. For each decision
allow a player reading a carry to try curved pulls to either side.
A skater reading a rival carry can draw the puck away from the
rival and in toward the body, or swing through to clear it.
The skater is free to decline in either role. A learned prediction
of the blade position after each candidate input guides the
gesture. Update the aim every decision using a forecast of the
rival blade and the observed puck. Keep an initial direction while
turning. Limit pitch and yaw acceleration, avoid immediate roll
reversals, and ease back to the ordinary skater over five decisions.
A reversal of possession can end the move early.

Train three policies with the same architecture, seeds and
decision cost. The checker learns when to use either option
against the ordinary carrier. One carrier learns against the
ordinary checker. The other also learns against the predicted
checker for that actual position. For each training row, predict
this check using a model trained on games outside that row's fold.
Give the reply 80% weight and the unchanged checker 20%.
On the held games face the same checker trained on all fitting
games. Never optimize for the choice of the other player on the
basis of seeing a held outcome. Require a longer original hold
against that checker than with the unchanged carrier and the
ordinary-opponent lesson. A longer hold can't excuse giving up
overall control, goals or movement.

An additional margin estimate uses the identical games with each
change in isolation after the other player has chosen a response.
Include both skaters even if they disagree on possession. Group
by source game. Measurements of contact, actual ownership and
the progress of a previous hold are labels only.

```sh
python -m research.duel.contestice NIGHT3.npz renewal-6.npz switch22.npz switch22.npz response29.npz tip130.npz eye27.npz matrix181 tight38.npz close17.npz learn.npz wide55.npz --record 3 --parts 40 --shard 0
```

Use every shard from 0 to 39. One run on the first three
positions before collecting verified the response layout.
Only one gave an opportunity on every repeat. Reject any table
whose repeated control differs by more than eight percentage
points for either seat or if the score or prior ownership differs.

## A first look at the choices

On training game 6, frame 13434, the original carry lasted the
full second with no intervention. The first two proposed pulls
ended it after just two and four ticks. On one the first yaw
request differed from ordinary play by 14.82 degrees. That could
easily move the blade past the puck.

For collection change the carrier's proposals. Work around the
skater's current neural request and allow up to 24% of the usual
pitch and yaw step on either side before acceleration limits.
When the blade is already within 44 cm, leave the roll choice to
the original player, subject to the same reversal guard. Keep the
checking sweep available at its full rate. In a second run of
the same training position, the first yaw differences became
4.08 degrees. Both pulls against the original checker still lost,
at eight and 19 ticks. All 20 attempts, including the repeats, were
scoreless. Keep the ordinary response in every comparison.

```sh
python -m research.duel.trycheck challenge.html pilot/practice-00/case-1844
python -m research.duel.duelnet matrix181 fit181.json fit181.npz --device cuda
```

For the chart, pass any recorded training case that begins with
the two independent readings in agreement with the incoming carry.
Use `--batch 1 --count 3 --record 3` without partitioning in
a new trial directory for the specific example above. This example
is from the pilot, separate from the main training collection.
The held practice checks and the development draw are separate.
The chart covers all nine responses and can show both the original
hold and overall possession margin.

## Replaying the same challenge twice

These are three selected practice examples from the fitting
games. In the first 55 training encounters collected with an
opportunity, 43 had a stable carry and agreeing reads. Select
an emergency clear and two instances of a longer hold and a better
control margin against a check. Record all nine responses again
on fresh ice. Show results of both attempts. The earlier score
comes from the first comparison, the film from the second.
Small variations in the reset can change a late outcome.

* **G033, frame 10466.** An emergency sweep ends Blue's carry
  after 0.07 s instead of 0.31 s in both runs. Blue loses 1.14 and
  1.08 s in net control against the original. Red does not
  regain possession on that clear. Changing the carrier too can
  give Red an opportunity to win it.
* **G001, frame 13075.** Try the positive pull against Clear.
  The original hold against this check was 0.19 s on both runs.
  With the pull it reached 0.58 and 0.59 s. Control margin improved
  by 0.47 and 0.70 s.
* **G011, frame 34460.** Try the negative pull against Clear.
  Holding the puck for 0.37 s longer gave a gain of 1.24 s in net
  control. On repeat, the 0.11 s longer hold gave **no** margin gain.

These choices were tried explicitly. They tell us about the moves
available to learn. The skater still has to select one without
knowing what the opposing player will do.

To repeat, take the same collection command without partitioning.
Set `--record 1 --batch 1 --count 1` with `--start 1000` for
trial 2764, `--start 1324` for 2643, and `--start 1360` for 1392.
Use three separate fresh output paths.

```sh
python -m research.duel.trycheck plays.html clear/practice-00/case-2764 protect/practice-00/case-2643 repeat/practice-00/case-1392 --reference matrix181
```

## An additional check on the same replies

Before testing the held games, add [one shared model](RESIST.md)
for the two roles. Use the same recorded responses. The following
single training command saves separate reports. Each file of
weights contains only the choices passing its own requirements.
The original, check and carrier lessons do not use the extra
model. A preview with `--preview` always skips the held games
and saves no playable weights.

```sh
python -m research.duel.duelnet matrix181 fit181.json fit181.npz --device cuda --resist shared195.json shared195.npz
```

If the checker passes, an example for a one-role test is

```sh
python -m research.duel.wristduel switch22.npz fit181.npz response29.npz tip130.npz eye27.npz check-only.npz check
```

The two carrier variants are `straight` and `protect`. Give at
most one per player. The shared variant takes `shared195.npz`
with `hold`, `challenge` or both. A skater that reads the wrong
role can still make the wrong play. There is no joint signal
to start a move in a match.

## One real decision against a moving rival

We attempted 3,400 openings. The players reached a complete
set of replies 1,650 times. Of 1,362 that passed the repeat
and approach checks, 1,183 were for fitting and **179** for
comparison on five reserved practice games. In each of the 179
challenges score both seats once, changing only that seat's
policy against its opponent's chosen response. This gives 358
decisions, including ones where a player reads the wrong role.
The matched ordinary opponent has zero total margin because
the seats are symmetric. A selection that issued the original
command would count as a request only. Every nonzero option in
these tables actually changed an input, across both partitions.

| Our decision | Against | Edits | Own s | Rival s | Neither s | Moving outside pushes s | Clean | Late win or clear | Sharp reversals |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Ordinary | 0 | 168.95 | 168.95 | 199.10 | 141.12 | 15 | 5 | 89 |
| Check | Ordinary | 97 | 170.29 | 152.61 | 214.10 | 141.06 | 21 | 9 | 103 |
| Straight | Ordinary | 44 | 168.91 | 170.57 | 197.52 | 139.80 | 13 | 4 | 83 |
| Ordinary | Check | 0 | 152.61 | 170.29 | 214.10 | 126.10 | 14 | 3 | 91 |
| Straight | Check | 44 | 154.37 | 165.98 | 216.65 | 124.29 | 14 | 3 | 84 |
| Protect | Check | 50 | 148.52 | 163.90 | 224.58 | 118.58 | 13 | 3 | 82 |
| Ordinary repeat | Ordinary | 0 | 169.11 | 169.11 | 198.78 | 141.79 | 14 | 4 | 89 |

All listed outcomes are scoreless. The new checker had 83
direct interruptions to 65. The difference in margin per seat
was +0.049 s, paired five-game interval +0.020 to +0.072 s.
But only 1.34 s of the total 17.68 s improvement came from
taking more possession. It lost moving time and had 14 extra
reversals. **Do not equip it.** The new carrier kept the original
puck against the check for 63.93 s instead of 63.39 for ordinary
and 63.81 for Straight. Its moving total was worse than both.
There were 117 changes of blade face on controlled contacts
with Protect against Check, 126 with Ordinary against Check.
These include contests with the other player, not just clean
stickhandling cycles. Neither attacking lesson qualifies.

See [shared decisions](RESIST.md), [human motions](CONTEST.md)
and [control after the reach](FOLLOWUP.md) on this same course.
All practice decisions condition on reaching the opportunity.
There is no match or independent test result here.
