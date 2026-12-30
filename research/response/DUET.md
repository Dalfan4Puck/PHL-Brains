# DUET-2 · Can a skater keep the puck and finish a play?

One common Night 2 team, two ways of helping it, the same [practice starts and decision rule](https://github.com/Dalfan4Puck/PHL-Brains/issues/26#issuecomment-8223755465) as BEGIN-1. No exam or league entries.

* **c** uses the common runner's house shot and pass assistance. A house player sees when it would begin a play and lends those commands for up to twelve decisions. Drives to the net are disabled.
* **d** uses [Read](READ.md) near the puck. The recurrent team acts once per decision. At most one reachable skater can use Read to adjust its feet, carry the puck or release a shot. The selection uses measured geometry and relative velocities, with continuity for a swing in reach. It receives no orders from the house player. Other seats retain their exact brain commands. The brain remembers what the skater actually did.

This tests a hybrid. A change in the skating line can change the next shot. The result measures the whole intervention and cannot isolate wrist accuracy. The main measure is the paired difference in shots on target for minus against. My prediction before starting is that c will generate more shots, and d will fail to earn a clear win on shots on target. Report both sides, including the costs in control and passes.

## Run locally

Follow the [Read setup](READ.md#reproduce-the-pair) through the weight downloads. Use this DUET-2 checkout, which also includes the common [HANDS runner](../brain/hands.py). You need a working offline CTU installation.

```sh
gh release download night-2 -R Dalfan4Puck/PHL-Brains -p "night-2-brain.npz" -D local
python -m unittest discover -s tests -p "test_response*.py" -q
python -m research.response.duet local/duet-2 --minutes 75
python -m research.response.duet local/duet-2 --table
```

Each start gives both arms its number as the seed. The first arm alternates. Rerun the same command to resume an interrupted run. To compare all four arms use `python -m research.brain.hands table local/begin-1 local/duet-2` with the corresponding BEGIN-1 results. Only shared starts count for a pair and fewer than 40 give no decision. Keep these starts out of training and tuning.

Each exported sheet includes `gave`, one row per decision with four skaters. Zero means the base brain, one a shot or pass, two other outside control. These mark who gave an order, even if the brain happened to agree. For d, `hybrid.npz` stays local next to its full tape. The audit checks the mask, seed, side and every unselected skater against the original orders. The packed archive contains only the common table, marks and numerical sheets.
