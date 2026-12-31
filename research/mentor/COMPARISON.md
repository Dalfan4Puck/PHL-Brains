# Can a direct weight edit improve pickup?

[The control task in Takehi et al.](https://rikiyat.github.io/blog/weight-space-programming/) motivated a test in our neural skater. We can correct one request on a recorded posture. Can the change help in games?

We fixed the following five players before drawing new 1v1s. The first three use the published Night 3 and a wrist from this study where indicated. All keep the same neural skating model and the regular house opposition. We run a new Puck process per seat under CTU.

| Folder | Description | SHA-256 of brain or wrist |
| --- | --- | --- |
| night | Night 3 | `fb1832c3a18d1c218560aa6cde111050a6fa1ce806e726191f0e87ed96550989` |
| learner3 | Student 3 | `740c08df6a61c597ef1ba0e89f803c08e7325f8b32a5cd2f529aa6e1ce6cb086` |
| reduced | Localized direct two-row edit to student 3 | `b79d5f306cef470e909ca99519a6db4f6f1031e77206c8d3a1b9a2a23a8efa48` |
| taught | Student 6, learned renewal | `4d0c9d6ec7353b404029b437721aec6f10b8ba5d8544d4c469873a9c69affae0` |
| aligned | Student 7, matched history and uninterrupted renewal labels | `fd2081a72a120f934a54126a37c783960c5222823c91cf989a7d05e4e02b1808` |

## What we already know

The unrestricted two-row edit harmed the 110 three-second validation drills, 54 to 41 first holds. It is excluded. The edit listed here uses the same Link target and an unlabelled estimate of how much other activations will be affected. It held 53 of 110 including 33 that lasted a full second compared with 27 for its parent. Student 6 held 56. Student 6 also played the earlier 82 seats where we identified the sustained contact issue and improved first holds from 43 to 51. Those numbers informed our expectations. Two clips in G049 and G051 were used directly for the weight edit. The original Night brain can have prior knowledge of the replay games. No closed test is involved.

## Decision before the draw

Use one new retrieval from every game in G059–084 and G090–104. Exclude starts within ten seconds of the stored learning starts and the last retrieval per game. Use the same cycle as [the previous round](REPLICATION.md) advanced by three positions with seed 69000 plus game number. Use 69000 plus the zero-based sorted index as the play seed. Each seat plays seven seconds on both colours for 82 shifts per policy. Keep all failures and disclose differences in physics before changed inputs. Calculate paired changes by game. For a mismatched prefix, also compare without affected seats.

- Primary comparison of the direct edit with its unedited parent, student 3. A useful pickup gain requires at least four more first holds, at least as many clear retouches in the first half second, no drop in strict crossings and no drop in moving control outside sustained contact of at least half a second.
- Training check against Night 3 for students 6 and 7 separately. Require four more first holds, at least as many clear retouches, more strict crossings, and at least as much moving time both in total and after excluding sustained contact. Report both. A direct comparison with the parent network is informative too.
- Secondary measures include first holds of one second, unambiguous backhand pickups, reach within the first two seconds, time at speed, goals and contact stretches. Any success here alone leaves the primary result unchanged. Passing a development check is not evidence of competitive game performance.
