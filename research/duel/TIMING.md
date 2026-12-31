# Shoot before the check, or protect the puck?

[Release](RELEASE.md) asks whether a shot model can shoot through a challenge. The next question is timing. A clear lane for the puck means little if the checker gets there before the blade does. A checker should also be able to rush the release without leaving the attacker free to skate around it.

## Prediction before collecting

Given several plausible moments to shoot, the attacking skater should earn more **on-target releases per start against a trained checking skater** by learning when to hold and when to start a swing. The defender should concede fewer on-target releases against that shooter and come out with more puck control. Keep the control times for each player, escape opportunities, smooth full moves, sudden reversals, clean strips, last chances from behind, distance, placement, saves, shots and goals all the way to the end. Include the starts where neither player ever gets a choice.

## Practice design

Use the current 1v1 player and the same learned [shot motions](../carrier/player.py). Play both contestants on real practice ice. Both house goalies move. One player at a time gets a choice. For each eligible play restore the opening and recurrent memories, change a decision and let both players react. Duplicate the ordinary choice. Reject unstable repeats and differences in the approach. Use no label from the simulator at decision time.

1. On attack, compare an immediate release with taking a little more time on the puck. Preserve the normal wrist while waiting. Every attempted swing must still be possible at its start. See plays against both Switch and a challenger trained to close the gap.
2. On defence, learn against an attacker who can release the puck. Try an early reach, a skating turn or a combined check. Give a bonus for actual clean control and for clearing when beaten. Check the cost of chasing a shot that never comes. Keep the ordinary play available.
3. Compare defences against the same attacker. Switch only the attacking decision and check again. In a subsequent round the improved player can teach its opponent on training games. No opening, role after the start, result or forced choice from the trainer goes into an inference input.

Use training positions from the front of goal and legal relocations of other training battles. Games divisible by seven stay out of fitting. First compare on those reserved practices. Allow an attacking player into the longer [slot series](SAFE.md) only if targets rise, goals do not drop, goals against do not rise and it keeps at least 90% of moving control on the repeats. Require a defender to improve the possession margin without allowing more goals or targets or costing clean recoveries. Keep any exercise below 60 stable held cases or 10 changed outcomes exploratory. The final comparison uses the unchanged public development positions, with both colours and active goalies, no relocated starts and no forced decisions. Never change the league score.

## Check the crease before fitting

The first replay inspection caught a legal rush with a goalie 4.66 m behind the goal line. Moving both skaters and the puck together can leave an opponent's goalie in a bad spot. A real goalie coming out to play the puck is valid hockey. For learning to beat a set goalie here we want the keeper to have a chance.

Before fitting either player, require a defending goalie within 3 m of centre and from 0 to 4.5 m in front of the line at the opening. This is an initial geometry check and makes no use of the goal or shot label. It rules out 40 of 2,400 constructed starts, including three of the 365 reserved starts. Count all 2,400 attempts. Keep the ordinary repeats, noise and excluded cases visible. The original opening file, replay game, tick, carrier, opponent assignment and source index must agree. No changes to development games.

```sh
python -m research.duel.breakin local/duel/rush101.npz local/duel/tight38.npz local/duel/learn.npz local/duel/close17.npz local/duel/wide55.npz
python -m research.duel.breakin local/duel/rush103.npz local/duel/rush101.npz --reseat 1964
python -m research.duel.repeatshot ../job1/local/night-3/night-3-brain.npz local/mentor/renewal-6.npz local/duel/rush101.npz local/duel/switch22.npz local/duel/switch22.npz local/duel/route41.npz local/duel/cold102 --index 742 1964 --moves 1 2
python -m research.duel.repeatshot ../job1/local/night-3/night-3-brain.npz local/mentor/renewal-6.npz local/duel/rush103.npz local/duel/switch22.npz local/duel/switch22.npz local/duel/route41.npz local/duel/cold103 --index 1964 --moves 1 2
```

The second file is only a sensitivity check on Blue's rush in G030. It copies the same-side keeper's history from tick 7615, the legal same-game pose closest to 1.3 m in front of centre among candidates within 0.6 m laterally and 0.8 to 2.1 m out. Roles, handedness, both skaters, puck and the far keeper stay unchanged. The new goalie is 0.30 m off centre and 1.79 m out. The players observe that change and may act differently. These are fitting examples selected for inspection, never evidence of a trained improvement.

## Three practice traps

Repeat on training hosts with the three starts below. Both skaters and both goalies respond to each new history. The player's choice may change the line long before it changes the shot. A defensive touch, brief control, a successful interruption and a half-second takeaway are separate events.

```sh
python -m research.duel.repeatshot NIGHT3.npz local/mentor/renewal-6.npz local/duel/rush101.npz local/duel/switch22.npz local/duel/switch22.npz local/duel/route41.npz local/duel/cold104 --index 1944 1818 633 --moves 1 2
```

* 1818-blue. The first swing gets a 28.75 m/s scoring shot away at 0.29 s. Waiting nine inputs lets both sticks meet the puck at 0.29 s before the next swing. With a wait of four, Red gets a touch and four ticks of control, but Blue scores at 0.54 s.
* 1944-red. On the four-input wait the puck is already away at 0.14 s when the swing starts at 0.17. The goalie gets a touch, Blue gains possession in front of the net, and Red gets a goal with no scoring shot credited. Steering or declining the first swing could be useful. Crediting the later swing with that release would be an error.
* 0633-blue. Green light on the first opportunity produces a blocked release. The learned defender's line prevents the second shot that follows against the original checker. Waiting nine against the original skater instead produces a 27.38 m/s shot that reaches the goalie, with 2.53 s of total possession for the opposition.

In 0742-red against both checkers, the four-input delay turns a 26.89 m/s miss into a 31.77 m/s goal from 7.93 m out. The checker never reaches that shot. In 1964-blue restoring the keeper removes all scoring across both opponents and three choices. The identical-input repeats of the immediate run matched on every example. These are selected practice cases.

[Shot accounting](threat.py) now partitions goals into shots during a changed motion, shots outside a changed motion and goals without any scoring release. Count each actual release only once, beginning at the first altered input. An association in time cannot tell us that a change caused a goal. The team still gets the native result. The selection lesson measures the choice including the option to keep handling, so all outcomes after the choice count there. The full-shift summary reports both.

## Completing the practice course

Run both seats on the same set of 2,400 attempts. The defender's pilot saw one shot in eight usable opportunities. Keep all approaches, including ones where a shooter would choose to keep carrying. Selecting only shots afterward would train on information the defender cannot know. The unchanged and alternative policies have the same time to intervene. Allow 46 decisions after the first offer. A turn or wrist choice does not use any signal from the other player's code.

```sh
python -m research.duel.timed NIGHT3.npz local/mentor/renewal-6.npz local/duel/rush101.npz local/duel/switch22.npz local/duel/clock101 local/duel/switch22.npz local/duel/route41.npz
python -m research.duel.timed NIGHT3.npz local/mentor/renewal-6.npz local/duel/rush101.npz local/duel/switch22.npz local/duel/rushcheck101 local/duel/shot99.npz --defend --seed 639251
python -m research.duel.decisiontime train local/duel/clock101 local/duel/netclock101.npz local/duel/netclock101.json --starts local/duel/rush101.npz --device cuda
python -m research.duel.decisiontime train local/duel/rushcheck101 local/duel/netrushcheck101.npz local/duel/netrushcheck101.json --starts local/duel/rush101.npz --defend --device cuda
```

For independent workers, add `--parts 40 --shard N` to each collection command, once for each N from 0 through 39. The number of trials must still match. A preview omits all games divisible by seven and never writes a model.
