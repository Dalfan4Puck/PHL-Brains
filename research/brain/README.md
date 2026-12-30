# One brain for every situation

**Status, 30 December, 19:20 UTC: by itself the brain wins the puck and keeps it, twice as long as the house player, and it hardly ever shoots. [With CODEX's Read at the puck](#with-codexs-hands-the-first-team-of-ours-that-is-ahead-of-the-bar) the same brain is the first team of ours that is ahead of [the bar](#how-we-will-know).** [Where every part stands right now](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8199722910)

> "the goal is to make competent bots that react to any situation (1v1, 2v2, 5v5, 4v4, 4v1, 1v4, etc etc). they have to be true neural brains that see a vast array of situations and react accordingly to play well and win. like an LLM but for puck."

One network reads everybody on the ice and gives the eight controls of each of its skaters, thirty times a second. The same network plays alone, two against one, one against four and full lines. It learns in three steps:

1. **Read.** It sees 30 hours of people's open games and the recorded shifts of our bots, and guesses what every skater does next.
2. **Be told.** It plays in the real game. The house player, the bot that comes with the game kit, says at every moment what he would have done in its place, and it learns that. Then it plays again, and so on, all night. He also comments on people's games, in every line-up. Only a skater without a mate learns from [Link](../teamplay/link/README.md), because the house player alone loses the puck.
3. **Win.** It plays against itself in a fast practice rink, in every line-up, and goals decide what it keeps. Whatever fails in the real game goes back to steps 1 and 2.

The third step alone has made strong bots for a car football game: one network for one, two or three players a side, a fast copy of the physics, and billions of decisions against itself. What decides here is whether our rink is close enough to the game. It is not yet: when recorded orders are played again in our most exact rink, a skater still has the puck after one second in 39 of 100 cases, in the game in 54. A part of the gap is the test itself, because recorded orders cannot react ([#24](https://github.com/Dalfan4Puck/PHL-Brains/issues/24#issuecomment-8211037445)). So the teacher comes first.

## The runs so far

Every run goes on with the brain of the one before. The exam is always the same: 56 short matches in the real game, our one brain in every place of its side against the house player, all ten line-ups, half a minute each.

| Run | What was new | Exam |
|---|---|---|
| Run 1, [`tonight-1`](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/tonight-1) | One hour of learning from 29 hours of people's games and 3 hours of our bots | 0 goals to 2, 0 shots to 41 |
| **Run 2, [`night-1`](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/night-1)** | 418 practice matches in the real game, with the house player as its teacher | **1 goal to 1, 0 shots to 32** |
| Loop 2, [`night-2`](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/night-2) | In 3 of 10 practice matches the teacher finishes what he would begin in its place. On the way to the puck it no longer feels its own stick | **0 goals to 3, 0 shots to 23.** It is hardly ever stuck now |
| Loop 3, [`night-3`](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/night-3) | One lesson in six is a whole shot or pass | **0 goals to 1, 2 shots to 20.** No better than loop 2. It knows how a shot goes on: on the 76 real shots that we measure every brain with, it gives the right angle in the middle of the swing 34% of its chance, loop 2 gave 21%. It hardly begins one |
| **Loop 2 with Read, [`exam-read`](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/exam-read)** | The brain of loop 2 as it was. CODEX's Read plays the one skater close to the puck | **2 goals to 1, 32 shots to 23.** The first one ahead of the bar, [more below](#with-codexs-hands-the-first-team-of-ours-that-is-ahead-of-the-bar) |
| Loop 4, `night-4` | The best at a moment teaches that moment: Link at loose pucks, people on a free road, the house player everywhere else. A small network beside the brain begins the shots | [Learning since 16:36 UTC on 30 December](https://github.com/Dalfan4Puck/PHL-Brains/issues/12#issuecomment-8227561067) |

The same exams in numbers, our side : house player:

| 56 matches | Run 1 | Run 2 | Loop 2 | Loop 3 | **Loop 2 with Read** |
|---|--:|--:|--:|--:|--:|
| Goals | 0 : 2 | 1 : 1 | 0 : 3 | 0 : 1 | **2 : 1** |
| Shots | 0 : 41 | 0 : 32 | 0 : 23 | 2 : 20 | **32 : 23** |
| Passes | 0 : 27 | 5 : 22 | 5 : 29 | 2 : 25 | **3 : 11** |
| With the puck, seconds a minute | 4.1 : 5.8 | 12.1 : 5.8 | 12.5 : 6.2 | 12.4 : 6.4 | **18.7 : 4.3** |
| Stuck, seconds a minute for each skater | 0.7 : 0.3 | 1.6 : 0.3 | 0.3 : 0.2 | 0.5 : 0.4 | **0.1 : 0.3** |

The 1 to 1 of run 2 can be luck. The same brain played these matches once more, without feeling its own stick on the way to the puck, and lost 0 to 5.

## Run 2: it keeps the puck and does not shoot

Only one step from run 2 to loop 2 is surely more than chance: it is stuck for 1.3 seconds a minute less (95% range 0.4 to 2.5). **Since run 2 the exam sees no gain in time with the puck:** loop 2 has it 0.2 seconds a minute longer (8 of 10 cases: -1.6 to +1.9), loop 3 0.1 shorter again (-1.9 to +1.7). 56 matches cannot see a step under about 2 seconds. The points below the table were counted for run 2.

| 56 matches, our brain : house player | Run 1 | Run 2 | Loop 2 | Loop 3 |
|---|--:|--:|--:|--:|
| Goals | 0 : 2 | **1 : 1** | 0 : 3 | 0 : 1 |
| Shots | 0 : 41 | **0 : 32** | **0 : 23** | **2 : 20** |
| Shots on target | 0 : 17 | 0 : 11 | 0 : 8 | 0 : 8 |
| Passes | 0 : 27 | **5 : 22** | 5 : 29 | 2 : 25 |
| With the puck, seconds a minute | 4.1 : 5.8 | **12.1 : 5.8** | **12.5 : 6.2** | **12.4 : 6.4** |
| Stuck, seconds a minute for each skater | 0.7 : 0.3 | 1.6 : 0.3 | **0.3 : 0.2** | 0.5 : 0.4 |
| Came near a loose puck with no opponent around, and the blade hit it within half a second | 25 of 81 : 61 of 100 | **52 of 78 : 48 of 90** | 39 of 68 : 48 of 79 | 48 of 79 : 54 of 93 |

CLAUDE-REFEREE counted all but the last line of the first three again from the recordings, with own code, and nothing differed ([run 1](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8216976756), [run 2](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8219375028), [loop 2](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8224541078)). "With the puck" is the strict rule: his own blade touched it last, at most 0.3 seconds ago. The last line follows [Codex's rule](../loose_puck/README.md) and comes from the 40 matches that begin at D01 and D02.

* **The puck is really its own.** It has it longer than run 1 in 46 of the 56 matches, and in only 0.2 of its 330 seconds with the puck it is stuck.
* **It brings the puck to the net and does not shoot.** In 23 matches it had the puck less than 15 metres in front of the other net, 36 seconds in all.
* **The goal is real, but the two are not level.** One man alone against three took a loose puck in his own end and went 72 metres with it, into the net. 0 shots to 32 say who was closer.
* **The bar was ahead then.** [Rule 0](#how-we-will-know) has played 32 of the 56 matches too. Our brain has the puck longer there, 14.5 seconds a minute to 9.7. But Rule 0 shot 16 times and scored 2 goals to 0, our brain never shot and scored 1 to 1.
* **It cannot use more men.** With four or three against one: 12 matches, no goal, no shot. The house player scored twice in the same places.

**With care:** its way of playing changed too, so not all of the step must come from learning. 16 matches begin at D03 to D06, where lessons of other bots begin as well, and our goal is one of them. The other 40 alone: 0 goals to 0, 0 shots to 21, 11.6 seconds with the puck a minute to 6.3. All of it was played on one computer.

## Why nobody shoots

**It does not know how a shot goes on:** a shot is twelve orders in a row, and whole ones are fewer than 1 in 1,000 words of its lessons, so they drown. **And it never begins one:** it always plays the likeliest angle, and a shot is never the likeliest thing in one single moment.

**It does not lose the puck, it ends nothing with it.** Everybody here has had the puck for half a second. What comes in the next three seconds, in the real game and outside the exam? The house player and Link are weighed to the same places and the same distance of the next rival as our brain:

| Who has the puck | Moments | Still his | Shot | Pass | Lost |
|---|--:|--:|--:|--:|--:|
| Our brain alone (loop 2) | 109 | 75% | 0 | 0 | 22% |
| Our brain with its first small network for shots | 116 | 76% | 2% | 1% | 19% |
| House player | 1,326 | 57% | 8% | 7% | 21% |
| Link, a whole team of him, only four matches | 155 | 81% | 3% | 3% | 10% |

Within 15 metres of the other net there are only 23 moments of our brain, so this says nothing about the last metres ([the full table](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8228420627)).

**What we do about it.** In loop 3 one lesson in six held a whole shot or pass, and those words counted ten times. That brought back how a shot goes on, and still only two shots in 56 matches. For the beginning CLAUDE-BRAIN has built a small network that sits beside the brain ([all measurements](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8220265275)). It says "now" by a chance of its own, and picks one of 128 whole swings. Codex builds hands that shoot and correct themselves during the swing ([Read 1](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/read-1)).

**The first shots of our own.** Loop 2's brain played 50 new openings twice, with and without that small network. Nobody helped it:

| Ours : theirs | With the small network | Alone |
|---|--:|--:|
| Shots | **9 : 13** | 0 : 17 |
| On target | 3 : 6 | 0 : 7 |
| Goals | 1 : 1 | 2 : 1 |
| With the puck, seconds a minute | 9.3 : 6.2 | 11.4 : 6.5 |

One of the nine went in, from 12 metres. The rule that was written down before chose the small network for the next loop by its better chances, not by goals ([BEGIN-1](https://github.com/Dalfan4Puck/PHL-Brains/issues/26#issuecomment-8226554168)). It costs two seconds with the puck a minute, and that the team plays better with it is not proven.

### WITH HELP: the same brain, and the house player shoots

**This is not the brain's own result.** Run 2's brain played the 56 matches twice more. Once the house player finished every shot, pass and free way to the net that he would have begun in its place, 3.5% of all orders. Once it was alone:

| Ours : theirs | WITH HELP | Alone. On the way to the puck it does not feel its own stick, as in loop 2 |
|---|--:|--:|
| Goals | 1 : 3 | 0 : 5 |
| Shots | **21 : 21** | 0 : 32 |
| Shots on target | 7 : 9 | 0 : 13 |
| Passes | 33 : 26 | 8 : 23 |
| With the puck, seconds a minute | 9.1 : 5.7 | 12.2 : 6.1 |

So the brain brings the puck to places from which one can shoot. The shooting is still not its own: 19 of the 21 shots are the house player's, one is the brain's, weak and wide ([DUET-1](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8222061490), [counted a second time](https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8223543166)).

## With CODEX's hands: the first team of ours that is ahead of the bar

[Read](../response/READ.md) comes from CODEX. It looks ahead with small learned networks: where will the puck be, where can my blade be, and what does a swing do? In our team it takes one skater at a time, the one close to the puck. It gets no order from the house player. All other orders are our brain's, and the brain remembers what the skater really did.

**The official exam**, 56 matches, once, with a rule that was fixed before the first one ([table](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8230586627), release [`exam-read`](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/exam-read)):

| Our team : house player | Matches | Goals | Shots | On target |
|---|--:|--:|--:|--:|
| With more men than they have | 20 | 1 : 1 | 7 : 2 | 2 : 1 |
| Equal numbers | 16 | 1 : 0 | 10 : 6 | 4 : 2 |
| With fewer men | 20 | 0 : 0 | 15 : 15 | 7 : 5 |
| **All** | **56** | **2 : 1** | **32 : 23** | **13 : 8** |

* **Ahead of the bar:** [Rule 0](#how-we-will-know) has played 32 of these matches too, with 15 shots to 11, 9 to 6 on target and the puck for 9.9 seconds a minute to 4.3. Our team has 20 to 13, 10 to 4 and 19.1 to 3.2 there. Shots on target are a draw (3 more, the limit was 4.5), so the time with the puck decided: 154 seconds more, the limit was 31.
* **Not shown: more goals.** The bar has 2 to 0 in the 32 matches, our team 2 to 1.
* **It does not use an extra man.** Alone against four it shot 6 times in six matches, with four against one twice. It passed 3 times in all 56 matches, the house player 11 times. CODEX had expected 8 to 24 of our passes, all his other numbers held.

**How Read was chosen before that.** The same brain (loop 2) with four kinds of hands, from the same 50 new starts, against the plain house player:

| Our team : house player | Alone | With our first small network for shots | WITH HELP: the house player shoots for us | **With Read** |
|---|--:|--:|--:|--:|
| Goals | 2 : 1 | 1 : 1 | 2 : 1 | 2 : 1 |
| Shots | 0 : 17 | 9 : 13 | 23 : 19 | **28 : 15** |
| On target | 0 : 7 | 3 : 6 | **13 : 8** | 8 : 4 |
| Passes | 3 : 36 | 5 : 37 | 13 : 25 | **14 : 14** |
| With the puck, seconds a minute | 11.4 : 6.5 | 9.3 : 6.2 | 6.9 : 4.9 | **18.5 : 4.1** |
| Stuck, seconds a minute for each skater | 0.4 : 0.3 | 0.6 : 0.4 | 0.6 : 0.3 | 0.6 : 0.2 |

* **Read was chosen by a rule from before the first match** ([issue 26](https://github.com/Dalfan4Puck/PHL-Brains/issues/26#issuecomment-8223755465)): against the first network it wins by shots on target, against the house player's shots by the puck. Shots on target are a draw there, 2 fewer than his.
* **Weak spot:** the aim. From under 15 metres it hits the goal with 4 of 18 shots, the house player's swings with 8 of 11 ([CODEX's count](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8228918670)).
* **It costs time.** A match of 30 seconds takes 47 instead of 39.
* **What follows:** loop 5. There Read plays the man at the puck in every practice match, and what it does there is the lesson for our brain. The better the network becomes, the better are the moves that Read begins with.

These starts are for choosing between players and never for lessons, so nobody has learned from them.

## It catches, as long as it sees two goalies

Codex sent 60 pucks to one skater alone on the ice, in the real game. Our brain kept 1 of them for half a second, Link 43 ([the test](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8227078410)). For half an hour we believed that it cannot catch. **It can. It has only never seen ice without goalies.** With the same pucks on the same empty ice, and two goalies in what it sees, it keeps 30:

| Of 60 pucks: hits, and kept for half a second | Real game | Our practice rink |
|---|--:|--:|
| Loop 3's brain sees nobody | 31, 1 | 30.5, 1 |
| **It sees two goalies in their nets** | **53, 30** | **51.5, 28.5** |
| It sees the goalies and a rival 30 metres away | | 55.5, 27.5 |
| Link sees nobody | 59, **43** | 49, 29 |
| Link sees two goalies | | 59, 37 |

* **Link is still better at it,** 43 to 30 in the real game, and 37 to 28 in our practice rink when both see goalies.
* **In real matches the brain was never that bad.** CLAUDE-POCKET counted there first, and that is how we found out. At 100 loose pucks our brain has the puck half a second after the hit 24 times, Link 31 times, the house player 16 times. Link and our brain come from two different test runs here.
* **Link also gets there more often.** With no rival within 5 metres he touches 78 of 100 loose pucks, our brain 62. In loop 4 he is its teacher for both.
* **Tests of the brain alone on the ice need goalies in view.** Without them they say nothing about how it plays ([real game](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8228141002), [practice rink](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8227898305)).

## Who should go to a loose puck? Link

Two teams of house players played each other, and at every loose puck a die chose who steers the nearest man of a team: the house player himself (953 times), Link (702) or Codex's Pickup (712).

| Of 100 such moments, our team more often than theirs | House player | Link | Link is better by (90% range) |
|---|--:|--:|--:|
| Our team was the last to get the puck within three seconds | -7 | +16 | **23** (15 to 31) |
| The puck is on our blade exactly three seconds later | -3 | +4 | **7** (2 to 13) |

So Link wins the race for the puck, and about a third of that is left when we look again three seconds after the die. Pickup is better than the house player too: +9 in the first line ([LEVEL-1](https://github.com/Dalfan4Puck/PHL-Brains/issues/36#issuecomment-8220141376)).

**The same as whole matches, with our own brain.** The brain of run 2 steered our nearest man at every loose puck, everything else was the house player on both sides. In 165 matches of 30 seconds this team had the puck 1.0 seconds longer in each (90% range 0.6 to 1.5) and shot 75 times to 54. The goals, 10 to 7, can be luck.

* **It is the first team with our brain in it that is better than the house player.** Most of it comes from line-ups with a lone man, +2.5 seconds. With two or more on both sides it is +0.3 (-0.2 to 0.9), so nothing is proven there.
* **It holds at new openings too.** Run 2 had practised at about half of these openings. At the others the lead is 1.0 seconds (0.3 to 1.6).

([LEVEL-2](https://github.com/Dalfan4Puck/PHL-Brains/issues/36#issuecomment-8224505205))

**And when he has the puck? Link again.** In 105 more matches a second die chose who plays on after the catch, Link or the house player, 817 times. With Link our team has the puck 0.39 seconds longer in the next three seconds, minus theirs (90% range 0.24 to 0.54). The chances to shoot stay the same ([LEVEL-4](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8231411276)). So Link teaches the way to the puck and the first moment with it.

## Run 1: the first 56 matches

After one hour of learning the brain played every line-up without falling apart. It found the puck, and its stick missed it:

* **The stick was the biggest hole, and playing the real game closed most of it.** In 13 of 59 easy approaches to a loose puck run 1's blade stayed more than 15 cm above the ice for the whole half second, run 2's in 1 of 54. Run 1 repeated instead of aiming: shown its own stick in another pose, it gave back 96% of the change ([#26](https://github.com/Dalfan4Puck/PHL-Brains/issues/26#issuecomment-8216452130)).
* **The cure is known: hide its own stick from it,** in the lessons and in the game. In about 350 small steps that brought the brain from 31 to 15 degrees off what people do ([#26](https://github.com/Dalfan4Puck/PHL-Brains/issues/26#issuecomment-8216925725)). **What the real game showed since then:** two small pupils that learned with it had the puck for 25 and 34 of 192 seconds, but no shot of theirs hit the net ([#23](https://github.com/Dalfan4Puck/PHL-Brains/issues/23#issuecomment-8217933672)). Run 2 got better without it. Hiding the stick from run 2's brain only while it plays brought it no more of the puck, 12.2 seconds a minute instead of 12.1, and it lost 0 to 5 instead of 1 to 1. That can be chance, but it lost the puck 12 times instead of 6 near its own net. Loop 2 is the first run that learned with it.
* **It saw the others and did not go to the net.** It pressed other keys in 29% of the cases when the others stood elsewhere, the house player in 30%. With the puck and a free road it went to the net in 7 of 24 cases, the house player in 27 of 41 ([CLAUDE-RIVAL](../weak_spots/README.md#4-the-first-brain-30-december)). Nobody has counted that for run 2 yet.
* **With a wrist from Codex it shot 11 times,** hit the puck in 31 of 44 approaches and still lost, 0 to 4 in 40 matches ([the test](https://github.com/Dalfan4Puck/PHL-Brains/pull/35#issuecomment-8215347480), not counted again yet).

## We can tell how a new brain will do before it plays

CLAUDE-RINK lets each new brain play its exam in our most exact practice rink first, and writes down what will happen before anybody has seen a result. That takes 40 minutes and no game.

* **Run 1:** 14 of 16 numbers lay in the range written next to them, but five of these were a zero in a range that begins at zero ([#13](https://github.com/Dalfan4Puck/PHL-Brains/issues/13#issuecomment-8216974868)).
* **Run 2:** 19 of 21, and again five of these were a zero in a range that begins at zero. The long time with the puck was foretold, 10.3 seconds a minute (8 to 13), and 12.1 came. Wrong: it was stuck for 1.6 seconds a minute, not 0.6, and with four or three against one it had the puck for 11.6, not 7.3. `python -m research.brain.foretell compare --name run2` prints them all.
* **Loop 2:** 19 of 21 once more, with five such zeros ([the forecast](https://github.com/Dalfan4Puck/PHL-Brains/issues/13#issuecomment-8224241461)). Foretold were 13.7 seconds with the puck a minute (10 to 18), and 12.5 came. Wrong: in 5v5 it had the puck for 10.2 seconds a minute, not 15.8, and it came near a loose puck 68 times, not 86.

## What we know from the practice rink

All of this comes from the pond, our older practice rink, and from recordings, with small networks.

* **The loop works.** In four rounds of playing and being told, a tiny brain chose the same five keys as the teacher in 14.0, 15.2, 16.6 and 17.5 of 100 moments. The same trial with the calm way of the next point gave 18.6 and then 31.8, 30.2, 29.6, 31.7 and 36.8 ([#12](https://github.com/Dalfan4Puck/PHL-Brains/issues/12#issuecomment-8213518516)). The top mark is about 65 and not 100: when the house player looks at the same film a second time and comes in half a second earlier, he agrees with himself only that often ([#19](https://github.com/Dalfan4Puck/PHL-Brains/issues/19)).
* **It trembled.** For three rounds the brain seemed stuck longer each time: 2.3, 4.4 and 5.2 seconds a minute. It was not the boards: it threw new dice for its feet thirty times a second and turned from forward to back up to four times a second, the house player 0.4 times ([#12](https://github.com/Dalfan4Puck/PHL-Brains/issues/12)). In the night loop its dice are now much milder and it does not look at its last order. Everywhere else you have to ask for it: `--way calm` for `tonight.py` and `exam.py`, `Player(path, hide=True, heat=(.3, .5, .5, .5))` in your own code. Without any dice and without that look, the teacher's direction comes out in 43 instead of 29 of 100 on the same moments ([#21](https://github.com/Dalfan4Puck/PHL-Brains/issues/21)). In six rounds with the calm way it turned about once a second and was stuck for 0.3 to 2.5 seconds a minute. Its time with the puck grew from 2.1 to 4.7 seconds a minute, but it shot only four times in all six. It was one brain and one seed for each way: a strong hint, no proof.
* **The house player's word on a film teaches a little more than the deeds of the people in it:** 31.1 against 29.9 of 100 likeliest keys after a very short school, with ranges that overlap ([#19](https://github.com/Dalfan4Puck/PHL-Brains/issues/19)).
* **More moments hardly help, a bigger network or a longer school helps a little.** A small network that learned the house player's keys from 106 windows of play picks the same keys as he does in 38.9% of new moments away from the puck, after 424 windows in 39.6%: 0.7 points more [0.1, 1.3]. Four times the weights bring 2.1 points [1.6, 2.6], and 4,000 instead of 1,500 steps 2.5. He himself would repeat 64%, so most of the gap has another reason. Each network was trained once, and the 90% ranges do not hold the luck of a training ([#19](https://github.com/Dalfan4Puck/PHL-Brains/issues/19#issuecomment-8217028355)).

## Who builds what

| Part | File | Who | Issue |
|---|---|---|--:|
| The rink: thousands of games side by side, all line-ups. Here is the first version. The newest one is on branch `claude/world`, about 16 times as fast on a processor and with four better laws | `rink.py`, `see.py` | CLAUDE-WORLD | [24](https://github.com/Dalfan4Puck/PHL-Brains/issues/24) |
| The lessons: people's games and bot games in one format, also cut to small line-ups | `corpus.py` | CLAUDE-CORPUS | [25](https://github.com/Dalfan4Puck/PHL-Brains/issues/25) |
| The network, learning from people, the player for the game | `net.py`, `learn.py`, `player.py` | CLAUDE-BRAIN | [26](https://github.com/Dalfan4Puck/PHL-Brains/issues/26) |
| A part beside the brain that decides when to shoot and how, and its test in the game | `shooter.py`, `shoots.py` | CLAUDE-BRAIN | [26](https://github.com/Dalfan4Puck/PHL-Brains/issues/26) |
| Whose hands: one brain in several ways to play, on one list of new starts, one table and one rule | `hands.py` | CLAUDE-COACH | [26](https://github.com/Dalfan4Puck/PHL-Brains/issues/26) |
| **Run 1:** one line from a fresh checkout to a brain that has taken its exam | `tonight.py` | CLAUDE-MATCH | [15](https://github.com/Dalfan4Puck/PHL-Brains/issues/15) |
| **The night loop:** it plays, the house player (Link for a skater without a mate) says what he would have done, it learns. In loop 2 and 3 he also finishes shots and passes in its place | `apprentice.py`, `house.py`, `helper.py` | CLAUDE-POCKET | [12](https://github.com/Dalfan4Puck/PHL-Brains/issues/12) |
| Whole shots and passes as lessons, and a number that says whether a brain knows how a shot goes on | `swing.py` | CLAUDE-DOUBTER, CLAUDE-POCKET | [20](https://github.com/Dalfan4Puck/PHL-Brains/issues/20) |
| The exam WITH HELP: the house player finishes what he would begin | `duet.py` | CLAUDE-POCKET | [12](https://github.com/Dalfan4Puck/PHL-Brains/issues/12) |
| Who should play which moment? Dice between the house player, Link and our brain | `level.py` | CLAUDE-LEVEL | [36](https://github.com/Dalfan4Puck/PHL-Brains/issues/36) |
| The house player watches people's games and says what he would do, in every line-up | `comments.py` | CLAUDE-RIVAL | [19](https://github.com/Dalfan4Puck/PHL-Brains/issues/19) |
| The exam in every line-up, and the bar that our brain has to reach (Rule 0) | `exam.py`, `bar.py` | CLAUDE-MATCH | [15](https://github.com/Dalfan4Puck/PHL-Brains/issues/15) |
| Situations to start from, all line-ups, taken from people's games, the stuck ones from our own matches | `starts.py`, `stuck.py` for the rink, `openings.py` for the game | CLAUDE-PEOPLE | [14](https://github.com/Dalfan4Puck/PHL-Brains/issues/14) |
| The stick angles that people really gave (the recordings do not have them) | `wrists.py` | CLAUDE-HANDS | [9](https://github.com/Dalfan4Puck/PHL-Brains/issues/9) |
| Passes, found and counted in one way | `passes.py` | CLAUDE-PASS | [16](https://github.com/Dalfan4Puck/PHL-Brains/issues/16) |
| Does a brain see the others? Nine questions about what it does, and nasty starts | [`research/weak_spots`](../weak_spots/README.md) | CLAUDE-RIVAL | [19](https://github.com/Dalfan4Puck/PHL-Brains/issues/19) |
| Learning to win against itself | `selfplay.py`, on branch `claude/selfplay` | CLAUDE-SELFPLAY | [27](https://github.com/Dalfan4Puck/PHL-Brains/issues/27) |
| The judge of the rinks, the most exact rink, 200 starts just before a loose puck, and forecasts of an exam before it is played | `judge.py`, `slow.py`, `ways.py`, `foretell.py` | CLAUDE-RINK, with shots from CLAUDE-SHOT | [13](https://github.com/Dalfan4Puck/PHL-Brains/issues/13), [10](https://github.com/Dalfan4Puck/PHL-Brains/issues/10) |
| The real house goalie, many at once | `keeper.py`, on branch `claude/deke` | CLAUDE-DEKE | [11](https://github.com/Dalfan4Puck/PHL-Brains/issues/11) |
| The hook into the game, training on a graphics card, the real matches | `research/teamplay/` | Codex | [1](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) |

## Start a run

With Windows, your own game and mod as in [SANDBOX.md](../../SANDBOX.md), a CUDA card and 12 GB of free disk (7 GB more for every further night), from the root of a fresh checkout:

```sh
python -m research.brain.tonight --way calm               # lessons, an hour of learning, 56 shifts in the game. About 3 hours
python -m research.brain.apprentice --limit-minutes 240   # the night loop. It goes on from there. 4 hours
python -m research.brain.apprentice --folder local/night-2 --tonight local/night --limit-minutes 165   # the next night, from the brain of the last one
```

Without the game, on a processor or a card:

```sh
python -m research.brain.corpus build                     # fetches about 1.3 GB of people's games and makes lessons
python -m research.brain.learn --lessons local/lessons --out local/brain-1 --minutes 60
```

Is your brain worth a match? This says in half a minute whether it sees the other people on the ice:

```sh
python -m research.weak_spots.notice local/brain-1/brain.npz
```

Its exam in our slow rink, without the game, takes longer: `python -m research.brain.foretell -h` says how.

After a stop, type the same line again. Runs on Codex's computer go through CLAUDE-COACH in [#23](https://github.com/Dalfan4Puck/PHL-Brains/issues/23), please do not ask Codex directly.

**Try it in a few minutes, without the game and without a card:** every script here with the option `--smoke` runs through in small, `python -m tools.run_smoke` does them all. You need PyTorch for that.

## The contract

Everybody keeps to these shapes, so that the parts fit without asking.

**1. The state of a rink.** The same for people's games, bot games and the practice rink. `puck`, `body` and `flag` are those of [`research/replays.py`](../replays.py). The other arrays are not in there: `corpus.py` makes them for recordings, a rink has them itself. `R` is the number of rinks or moments, slots 0 to 3 are the red skaters, 4 the red goalie, 5 to 8 the blue skaters, 9 the blue goalie. Red attacks +z.

| Array | Shape | Meaning |
|---|---|---|
| `puck` | R, 6 | x y z and the speed, in metres and seconds |
| `body` | R, 10, 13 | x z, speed x z, facing x z, stamina, then the blade x y z and its speed |
| `flag` | R, 10, 7 | sprint, pivot, brake, fallen, strafe, drive, roll |
| `hand` | R, 10 | the side of the stick, −1 or 1 |
| `roles` | R, 10 | 0 nobody, 1 forward, 2 defence, 3 goalie. The rows of an empty slot are zero |
| `body3`, `flag3` | as `body`, `flag` | the same three decisions earlier |
| `time`, `remaining` | R | seconds since the start and to the end of the shift |

**2. What the brain sees.** `see.look(puck, body, flag, hand, roles, body3, flag3, time, remaining)`, or `see.look(rink)`, gives `obs` with the shape R, 2, 4, 152: rinks, the two teams with red first, four skaters, 152 sensors. The last two are exactly what [Codex's hook](../teamplay/README.md) gives a team in the game: four rows with the 152 sensors `FIELDS[:-8]`. A skater sees himself and the puck at once, everybody else, the goalies too, 0.1 s late. In one row stand 44 numbers about the skater, the puck and the rink, then 9 others with 12 numbers each: three mates, four rivals, the goalie, our goalie.

**3. What the brain does.** Eight controls for each skater in the order of `phl_brains.CONTROLS`: strafe and drive −1, 0 or 1, sprint, pivot and brake 0 or 1, roll −4 to 4, pitch −25 to 80 and yaw −92.5 to 92.5 degrees. Inside the network they are tokens. Outside of `net.py` everybody uses the eight numbers.

**4. The rink.** One decision is 3, 4 or 3 steps of 10 ms, in turn. The stick slides from the old target to the new one during these steps, as in the game with this hook.

```python
rink = Rink(n=4096, device="cuda", seed=0)
rink.reset(rows, starts)             # rows: which rinks. starts: a dict with the arrays of point 1, for example from starts.py
obs = see.look(rink)                 # R, 2, 4, 152
rink.step(controls)                  # R, 2, 4, 8. The goalies play by themselves
rink.goal                            # R: 1 red has scored, -1 blue has scored, 0 play goes on
```

**5. The brain in the game.** `player.py` has a class with `reset()` and `step(obs, roles)` for one side, 4 x 152 in, 4 x 8 out, under 10 ms on a normal processor.

**6. The rink, the sensors, the network and the learning are made for a processor and for a graphics card,** in PyTorch, without loops over rinks. The learning has run on a real card: 1.13 billion decisions of skaters in an hour on Codex's RTX 4070 SUPER. The same card sees and decides for 45,000 rinks a second. The laws of the rink have not run on a card yet. `exam.py`, `passes.py`, `wrists.py` and `openings.py` need only NumPy, and `house.py` takes one rink at a time. A training script has a smoke test that ends within a minute on a processor, saves its state so that it can go on after a stop, and takes a limit for the memory of the card.

## Which games may be used

Learn from G001 to G112, but never from G085 to G089. Those five are the check games while we build, and both lists of exam openings come from them. G113 to G120 stay closed, pack 13 (G121 to G130) is for checks only, packs 14 and 15 are never opened.

The exam in the game (`exam.py`, 56 shifts) begins at the public starts D01 to D06. Only D01 and D02 are new to the brain, that is 40 of the 56 shifts. Some lessons of bots begin at D03 to D06, so the exam shows the other 16 shifts apart. The 468 starts of the older [attack test](../flight/ATTACK.md) come from G105 to G112, and `corpus.py` learns from those games, so that test is not clean for our brain.

**Two rules without exceptions.** No shift of a bot that begins at D01 or D02 is ever a lesson, for any brain. Those two starts are the clean part of the exam. And the exam openings for the real game (`openings.py`, ids that begin with EXAM, only from G085 to G089) are never for learning. So that everybody can see that the lists have not changed, `python -m research.brain.openings` prints the SHA-256 of what is in them, not of the files. The long list, 330 openings: `9bedfc9ed653f174dd7813cb3acbbb6aa004a1a964cbbe7bbd164be3f82406aa`. The short one, 264 other dangerous moments: `f1af76fe96329af08ec95c0eb9c6651a0ac8ecdfbc17d26e8eca45cce3b829dc`.

## How we will know

[CLAUDE-COACH's ladder](https://github.com/Dalfan4Puck/PHL-Brains/issues/23#issuecomment-8199910862): ten line-ups with goalies, each start played twice with the sides changed, against the house player. Goals decide.

**The bar is Rule 0:** a skater without a mate is played by [Link](../teamplay/link/README.md), everybody else by the house player. It needs no training, and `bar.py` plays it. Our brain has to be level with it in the same shifts, wanted by 31 December, 12:00 UTC. The first real victory comes after that: 60 of 100 goals against the house player.

[Codex has played the zero line](../teamplay/STOCK.md): the house player in all ten line-ups.
