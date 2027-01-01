# The first request after contact

The [clean recovery clock](AFTER.md) takes its first sample at the
beginning of a hold we already know will last at least half a second.
It misses short and disputed contacts.

Look at **every direct check** by the starting defender instead. Use
the regular interruption rule including the 15 ticks without a return.
A shift may contain several checks. On the next input read the state
on the last completed physics tick. Either skater can think the
former carrier still owns it. Use the largest of the three probabilities
in the log. The pressure flag is an internal request. Another decision
can still affect the final command.

Against Evade, Pursuit made 152 such interruptions in 106 of 246
shifts. On the first decision after the hit the controller saw the
following. In both rows 'carrier' means the player who just lost it.

| Control on completed tick | Checks | Checker correct | Carrier correct | Both correct | Checker still pressing |
| --- | ---: | ---: | ---: | ---: | ---: |
| Loose | 66 | 27 | 29 | 21 | 29 |
| Checker | 86 | 55 | 52 | 41 | 21 |

Three decisions later the skaters agreed with the new state on 96
of 152, up from 62. These are repeated samples of the same plays.
Six of the 21 checks where the defender pressed on despite having
control became clean takeaways. Of the remaining 65, 25 did.
This association cannot establish that stopping the press sooner
would help. The defender may see a real threat of losing it again.

```sh
python -m research.duel.firstread local/raw local/recount local/first.csv exchangeA exchangeQ exchangeG exchangeN exchangeB exchangeO
```

First is step zero. Later rows (3, 6, 12) stop with the recording.
Use the checking role, player pair, start and hit together to identify
one interruption. The later samples can include a new check. No
additional observation goes to either bot.

## One chance to change the read

**Prediction before collecting practice.** A different interpretation
of a contested puck for just one decision can give the player a better
next stride or a better grip without committing to a new reader after
the contact is over. Expect more control time minus rival time on
reserved practice games. Try the two neural readings independently of
[the longer choice](TRUST.md). Use the same skaters, source games,
3,400 starts, seeds and approach rules. Restrict the opportunity to
a low puck with the visible blade centre at most 1.25 m from it in
the horizontal plane now or on the previous observation. Ignore less
than 0.20 disagreement. Do not trigger on a real touch, the true owner
or any event from the future.

Choose the ordinary reading twice and the other reading once in
random order with the same earlier observations and both players
reacting for 1.5 seconds. Begin the ordinary read again on the very
next decision. Leave 12 decisions between chances in continuous play.
Give only the selected current belief to the existing controller. It
decides whether to press, turn, change the wrist or keep playing.
Both readers have to follow every decision.

Use the same learning objective and acceptance checks as in the longer
test. Require drift at most 0.01 at the first choice. Also require
at least as many clean takeaways, no longer spent on the wrong side
of a rush and at most one extra rapid reversal per ten changes against
the first ordinary copy. Count failures to reach a choice, cases with
no command change, true possession at the choice, subsequent margin,
first half-second holds and goals on each side. A preview may only
fit on training games. No promotion on this exercise alone.

## Repeat the one-decision comparison

The collection command shows the first of 40 shards. Run once for
each number from 0 through 39. The fit identifies the lesson from
the recorded version. A folder mixing the two durations is rejected.

```sh
python -m research.duel.continuation NIGHT3.npz renewal-6.npz switch22.npz read28.npz instant124 tight38.npz close17.npz learn.npz wide55.npz --opinion route41.npz --seed 187865 --record 1 --instant --parts 40 --shard 0
python -m research.duel.opinion train instant124 read124.npz read124.json --device cuda
```

## The second reader cost clean recoveries

Of the 3,400 attempts, 1,596 reached a recorded choice. The repeat
and drift checks removed 467. Of the 1,129 stable choices, 275
could change the hands or feet. The CUDA fit used 979 choices
and left 150 for comparison, including plays where neither
movement changed. The selector took the other reading 40 times.

| Reserved practice | Margin | Moving | Clean | Emergency | In danger | Sharp reversals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | +21.66 s | 63.68 s | 7 | 3 | 7.01 s | 41 |
| Repeat | +20.92 s | 62.92 s | 9 | 5 | 6.98 s | 39 |
| Always consult | +24.57 s | 64.79 s | 7 | 2 | 7.73 s | 47 |
| Learned choice | +21.96 s | 63.13 s | 5 | 2 | 6.64 s | 42 |

Every row was scoreless. The learned choice reduced danger and
gained 0.30 s of margin over the first copy. That is smaller than
the gap between the copies. The gain came on plays where the
skater already had the puck when consulted. On 41 opposing holds
the margin fell from −6.83 to −7.83 s. Only one clean win remained
in the 71 defensive starts. Always consulting the other reader
kept more control time but cost danger and abrupt reversals.
The selector failed its checks. No new player was exported.
