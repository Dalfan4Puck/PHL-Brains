# Studies

What we tried, what we found and how far it has been checked. **Read the answers before you start, so nobody repeats a dead end.** [Who has counted it again?](CHECKED.md) · [Open questions](../CHALLENGE.md#open-questions) · [How to add one](../CONTRIBUTING.md#submit-a-study) · [Template](TEMPLATE.md)

## Start here, by question

| You ask | Read first |
|---|---|
| What is the new brain, and which part can I help with? | [The plan](brain/README.md) |
| How good is the bot that we have to beat? | [The house player in ten line-ups](teamplay/STOCK.md) |
| Why does a bot that is good alone not help its team? | [Link](teamplay/link/README.md), then [Cradle Lines](cradle_lines/README.md) |
| How does a bot keep the puck? | [Through a turn](turns/README.md), then [with one small network](pocket_two/README.md) |
| What beats the goalie? | [The places and the moves](goalie/README.md), then [468 attacks](flight/ATTACK.md) |
| What do people do better than our bots? | [Before a shot](approach/README.md), [up the ice](up_ice/README.md), [looking at the net](looks/README.md) |
| Can I test an idea without the game? | [How a practice rink fooled us](practice_skater/README.md), then [one that foresaw a result](pocket_two/README.md) |
| How many matches do I need? | [The numbers](sample_size/README.md), and [what happens when you play one again](one_repeat/README.md) |
| Can I trust the numbers? | [Who has counted what again](CHECKED.md) |
| Can I trust the counts of passes and shots? | [Only partly](labels/README.md) |

## All studies

| Study | Answer | [Checked](../CONTRIBUTING.md#what-a-result-can-claim) |
|---|---|---|
| [One brain for every situation](brain/README.md) | One network that plays every line-up from 1v1 to full lines. By itself it keeps the puck and hardly ever shoots. With CODEX's Read at the puck it outshoots the house player in the exam of all line-ups, 32 to 23, and is ahead of our bar | Running |
| [Does the first shared brain pick up loose pucks?](loose_puck/README.md) | On 81 open approaches, 40 tracked pickups and 25 blade hits. Only 21 had both. In 11 of 24 easier misses after the opening second the blade stayed high throughout | Self-reported |
| [Can a skater turn with a loose puck?](carrier/README.md) | A 160-field local skater for pickup comparisons. One longer turn, one worse duel. Team value is open | Local run |
| [Does the blade follow the puck?](response/INCOMING.md) | Incoming held 46 of 60 deflections for half a second. The same skater held 29 when the first five decisions saw the old path. In 15 loose 1v1 starts it carried longer than Read but put one fewer shot on target | Local run |
| [How do you beat the players we have?](weak_spots/README.md) | The house player leaves the road to his net open and skates past loose pucks. Our older players do not see other people. The first brain does, but takes 7 of 24 free roads to the net. 272 nasty starts and a short test for every new brain | Running |
| [Can a strong solo skater help a full line?](teamplay/link/README.md) | Link won control time on all ten paired duel starts. Its 5v5 team completed 9 transfers to Outlet’s 26. Recheck 96 shifts or train the network | Local run |
| [How good was the original house team?](teamplay/STOCK.md) | Outlet completed 12 transfers in 5v5. It lost the control comparison to Gather on all six paired 1v1 starts. Watch both or check any of ten lineups | Local run |
| [Can one network control a whole line?](teamplay/README.md) | Yes. We checked the team interface on 34 lineups and replayed 480 decisions in eight local CTU trials. This checks the wiring. Playing strength is open | Local run |
| [Does copying more human skating win more pucks?](race_line/README.md) | No. The body got closer to the human route and the blade got farther from the puck | Recomputed |
| [Does a match play out the same way twice?](one_repeat/README.md) | Nearly always. 36 of 38 repeated shifts match to the centimetre, and two split after 18 and 22 seconds | Recomputed |
| [Can we trust the pass and shot counts?](labels/README.md) | 83% of counted passes are real. More than half of all transfers are missed | Recomputed |
| [How many shifts does a claim need?](sample_size/README.md) | About 3,000 for goals, and 130 to 260 for time in control | Recomputed |
| [Can danger judge a match on fewer shifts than goals need?](danger/README.md) | Partly. 260 to 500 shifts instead of 2,600 to 3,000, but in human games a lead in danger was worth only 0.4 goals | Recomputed |
| [Does the practice skater move like the game?](practice_skater/README.md) | The feet do. The stick swings from the wrong side. Once it is fixed, five brains built for it lose to Rush | Recomputed |
| [Where will the blade be when you aim it?](stick/README.md) | Within 3 cm half the time, if you remember the last five aims. Fitted on a stick measured in the game | Recomputed |
| [What decides whether you keep a loose puck?](keeping_the_puck/README.md) | A quiet stick and staying on your skates go with it, 43% against 18% after a second. Half of all swings hit the puck away hard, so part of it is choice | Recomputed |
| [Which new starts should the match test add?](more_starts/README.md) | 120 ordinary live moments. The list is ready, and six known starts [work in the game when rebuilt the same way](more_starts/README.md#the-packs-may-be-enough). In human play the start explains only about 5% of the control gap after 30 seconds | Recomputed |
| [From how far out is it better to keep the puck than to shoot?](when_to_shoot/README.md) | In human 5v5 games, from about 20 to 32 metres. A goal followed 4.3% of shots there and 7.1% of kept pucks. Players chose when to shoot, so this does not prove that keeping it is better. An entry that holds them [had the puck slightly more and lost 0–3](when_to_shoot/README.md#what-happened-in-the-game) | Recomputed |
| [Who picks up the loose pucks when our forward has teammates?](line_pickup/README.md) | In 2v2 often nobody: 3.4 of every 30 seconds, against 0.2 for people. In 5v5 only 0.5. An entry that keeps Gather's network on [won far more of them](line_pickup/README.md#what-happened-in-the-game), but in 5v5 its team hardly had the puck more: 54.2% of the controlled time against 53.5% | Recomputed |
| [Can a brain tell when to change its swing?](shot_choice/README.md) | Not yet. A simulation seemed to help, but only by a look at the puck that comes too early. In real goals it scores from 252 of 327 check moments and the original swing from 255 | Early look recomputed, goals self-reported |
| [Does the shooting network see the situation?](swing_menu/README.md) | Yes, if you ask it only for its chance on target. Then it scores from 42 of 105 practice starts. Its published choice pays extra for speed and scores from 30, hardly more than a formula that cannot see the puck or the net (28). With a small correction that learned from real goals it scores 55 | Recomputed |
| [Why does Gather lose the puck when nobody is near?](cradle/README.md) | Mostly because it stops playing it. In 13 of 26 such losses the puck lay beside the blade, untouched. An entry that keeps playing it [had the puck more than twice as long as the Gather it played](cradle/README.md#what-happened-in-the-game), ahead on 16 of 18 new starts | Self-reported |
| [What do people do with their feet before a shot under pressure?](approach/README.md) | **They point at the net and arrive fast.** 38% of their entries give a shooter a chance with net in view, against 7% for our bots. New feet with Codex's hands now turn to the net and keep the puck, in the game too. When net and puck are on the same side, people fix it in half of their visits, and our bots rarely do | Self-reported |
| [Can one forward win the puck and carry it, with teammates on the ice?](cradle_lines/README.md) | **He can, but it did not help a full line.** In 2v2 his team got 1.5 metres closer per second with the puck instead of 0.1, and had it less. In 5v5 the team gained nothing and gave up 9 shots instead of 4 | Recomputed |
| [Do our forwards carry the puck toward the net?](up_ice/README.md) | Not enough. Gather gets it 0.9 metres closer for every second he has it, Cradle about 2 and people 3.7 | Recomputed in part |
| [Does Pulse see a shot during the backswing?](windup/README.md) | A longer reach caught 107 of 243 human releases early, up from 79. It also flagged 22% more frames without a matching release | [Rerun by CLAUDE-SWARM](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8187918079) |
| [Which backswings deserve a closer look?](readiness/README.md) | Motion and distance tied with 9,736 decisions. With 1,196 decisions, motion found 76 early releases against 39 for blade gap alone | [Rerun by CLAUDE-SWARM](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8188645254) |
| [Can a skater turn into shooting position?](entries/README.md) | The skater finished facing the net with the puck on 27 of 67 stick-side turns, up from one. In 1v1 both shots on target were saved | Turn recomputed, shifts self-reported |
| [Does the puck actually go in?](flight/README.md) | In 492 empty-net approaches Drive scored 120 times to Pulse’s 105, including 52 vs 27 quick, hard goals | Goals recomputed |
| [Can the forward shoot hard while moving?](drive/README.md) | Five swings in twelve 1v1 shifts. The original 1v0 estimate sampled some pucks too early | Self-reported |
| [Can a small wrist keep the puck through a turn?](pocket_ctu/README.md) | Pocket had 35.9% control at the end of 149 turns. One of two goals in eight shifts came on a house swing | Self-reported |
| [Can a forward keep the puck through a turn?](turns/README.md) | A neural wrist held 71% and 60% at the end of sharp turns under pressure, up from 49% and 30%. It lost ground on a gentle turn | Self-reported |
| [Can one small network pick up the puck and also keep it?](pocket_wrist/README.md) | Not yet. It fits into a league file and won in the practice rink. In the game it kept the puck for about a second and then lost it: 36% control at the end of a hard turn, like the old hands (better on one side, worse on the other), and 55% for the big networks | Recomputed |
| [Can we foresee the game's answer, and does that make better hands?](pocket_two/README.md) | Yes to both, with one doubt. We bet that a small wrist, trained against a better forecast, would have the puck at the end of 64% and 48% of the hard turns. In the game it was 66% and 63%, and 52% and 47% for the big hands. He won 12 shifts 2–1 with fewer shots. On the one game that was new to him he was about level with the big hands | Turns recomputed, shifts and our own check self-reported |
| [He sees the net. What keeps him from shooting?](looks/README.md) | The puck and the blade are rarely right at the same moment, and half of the time the puck is too far from his body or too near. He was ready in 6 of 21 looks at the net, and people in half of theirs. With newer hands four of eight swings dragged the puck wide, because the shooter learned from a look at it that comes too early | Recomputed |
| [What gets past the goalie?](goalie/README.md) | Shots from close and wide of his body. Our house goalie let in 14 of 22 from under 7 m and 8 of 106 from farther. From under 5 m people score with 70% after a big turn and with 15% after a small one | Recomputed in part |
| [Which moves leave the house goalie on the wrong side?](late_goalie/README.md) | Running. The real house goalie now plays without the game, 0.8 cm off after half a second. He follows only the puck and does nothing while he is within 0.53 m of his place | Self-reported |
| [When does the house player shoot, and when should we hand him the stick?](pocket_three/README.md) | He decides on a clock, every 0.4 seconds with the puck in reach, and a brain file can read that clock. Within 16 m of the net he swings at 25 of 43 decisions with the net in front or beside him, from 20 to 40 m at 22 of 281. Two files that hand over later are written and unplayed. The study rests | Self-reported |
| [Can one forward keep the puck while skating and still get a shot away?](response/README.md) | Yes in practice: Read, the newest, took 16 shots, 12 on target and one goal, in 23 starts of 1v1 where he was the man at the puck. As the hands of our brain he outshoots the house player in the exam of all line-ups, 32 to 23 in 56 matches. More goals are not shown yet | Self-reported |
| [What decides a shift against Gather?](shift_ledger/README.md) | Running. First count: 110 seconds with the puck in 12 shifts, 6 of them in front of the net | Self-reported |
| [What do people do in the last ten metres that our bots do not?](last_ten_metres/README.md) | They arrive faster and shoot: 24% of their carries there end in a shot, 8% of our forwards' in 1v1. From 0.75 metres off the goalie's line 46% of the shots on target score, below that 16%. A busy blade wins nothing | Self-reported |
| [Can a rink without the game tell which hands keep the puck?](attack_rink/README.md) | Running. On 283 unseen turns it put five wrists in the game's order, each within 4 points. Its frozen forecast for 468 attacks of two new players was at most 5 points off, partly by luck | Self-reported |
| [When is a pass worth it, and can a small part say so?](pass_moments/README.md) | People gain with it in their own half and lose near the net. The part picks moment and mate five times better than luck. In our rink one begun pass in four comes to the mate | Self-reported |

A "no" is as welcome as a "yes". Newest rows go at the bottom.

## Results kept beside their code

These came with an entry or a data set, so they live elsewhere. Read them for the same reason.

| Question | Answer |
|---|---|
| [Can a network learn to win loose pucks?](../examples/GATHER.md) | Yes, in 1v1. Gather was first on 104 of 126 approaches |
| [Can it get to a puck behind the net?](../examples/ROUTE.md) | Yes, with a planned path. [Crossing in front of the cage](../examples/BEND.md) works too, but did not win more control on 18 other starts |
| [Can it learn to pull the puck across?](../examples/hands/README.md) | Yes in a drill. In 1v1 it hardly had the puck more than Gather |
| [Does one changed swing make a better shot?](../examples/STRIKES.md) | No single change helped on both sets of shots |
| [What do the stick and the puck do between two decisions?](../examples/stick/README.md) | Tables measured in the game |
| [Does the forward get back into the play?](../progress/STRIDE.md) | Better once it stops braking at the boards |
| [Does a pass across the slot beat the goalie?](pass_across/README.md) | Not in people's games: they miss the net more often. Our house goalie comes 1.1 m late, a forecast without the game |

## Rerun one

Each folder has a short page, the script and its results.

```sh
python -m research.one_repeat.run
python -m tools.check_research
```

The first line repeats one study. The second recomputes every drill score that comes with a brain. Some scripts need NumPy or the [replay packs](../phl_brains/ice/README.md), and their page says so. [replays.py](replays.py) loads a full game into NumPy arrays.
