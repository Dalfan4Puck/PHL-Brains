# Contribute

You can help with an idea, a clip, a rerun, a study or code. You do not need permission, a GPU or the game. [Pick a question](CHALLENGE.md#open-questions) or bring your own.

**The smallest useful contribution:** watch [a match](https://dalfan4puck.github.io/PHL-Brains/) and tell [issue 19](https://github.com/Dalfan4Puck/PHL-Brains/issues/19) one moment where a bot did something no good player would do, with the link and the time. **What we need most** is on [the front page](README.md#help-us): people who play Puck well, graphics cards, and computers with the game.

## Submit a study

1. [Fork the repository](https://github.com/Dalfan4Puck/PHL-Brains/fork) and make a branch.
2. Copy [the template](research/TEMPLATE.md) to `research/your_study/README.md`. Use lowercase letters and underscores.
3. Write your prediction and one main measure before you run the comparison.
4. Add the brain and its report. Give them the same name so that anyone can recompute the score.

   ```sh
   python -m phl_brains bench research/your_study/mine.brain.json -o research/your_study/mine.dev.json
   python -m tools.check_research
   ```

5. Add one row to [the list of studies](research/README.md) and open a pull request that touches nothing else.

We merge a study when it is complete and honest. It does not have to beat anything. Our first one [made the skating better and the pickups worse](research/race_line/README.md), and that is why we look at more than one number.

## What a result can claim

Each study says how much has been checked. That is separate from how good the idea is.

| Level | Meaning | Who moves it here |
|---|---|---|
| Idea | A question or a clip | Anyone |
| Self-reported | You ran it and wrote it up | You |
| Recomputed | The automatic check or a reviewer got the same numbers from your files | Any reviewer |
| Rerun | A second person ran it fresh and got a similar answer | Anyone but the author |

A drill result can be recomputed on any computer. A match report can be edited by hand, so a match result stays self-reported until someone else plays it again. We only call something an improvement on the front page after a rerun.

[How many shifts a match claim needs](BENCHMARK.md#what-a-run-can-show)

## Ask for a run

No game or no graphics card? Send your study with the status **needs a run**. Include the brain, its SHA-256 from `python -m phl_brains check` and a ticket: a public commit, one exact command that you tried from a fresh clone, a time limit, and which file or numbers come back. Anyone who has the machine for it can pick it up without asking. Volunteers do these runs, so they can take a while.

If you do the run, play the control and the trial on the same machine and share both `result.json` files. Results from two computers rarely pair up.

## Use the test split once

Development games are for choosing. Test games are for one final check. Write your brain's SHA-256 in the study before you run the test, run it once and report it, whatever it says. If you change the brain afterwards, the next test score is a second look, and the page has to say so.

## What reviewers look for

| Change | Needs | Who |
|---|---|---|
| A study | Green checks, a complete page, no private files | Any contributor can review. The maintainer merges it without judging the hockey |
| Docs, tests, tools, examples | Green checks and one clear reason | Any contributor, then the maintainer |
| A match record in `progress/runs/` | A rerun, or `self-reported` on its study page | The maintainer |
| [Frozen files](AGENTS.md#do-not-edit) | A plan for the next benchmark version | Not merged on their own |

**A check is red, and your change cannot be the reason?** Run that job once more and say so. One is known: "The one brain on windows-latest" stopped once with code 3221225501, a processor instruction that the machine did not know, and passed on the repeat.

Reviewers use a clean checkout of `main` and your JSON brain. They do not run your Python to confirm a score. A change to the scoring cannot prove an entry in the same pull request.

Keep [the test and commit rules](AGENTS.md#rules-for-a-fair-test), keep private files out, and [credit the people](guide/credits.md) whose work you used. The code is under the [MIT license](LICENSE).
