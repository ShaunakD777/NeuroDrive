---
description: Clear exactly one limitation task (L<phase>.<n>) - write its Brief, ask every decision at once, then do the whole task to its commit and stop
argument-hint: <limitation task id, e.g. L1.2>
---
Clear NeuroDrive limitation task **$ARGUMENTS** with the loop in `docs/WORKFLOW.md` §1. `<N>` below is
the phase in the ID (`L1.2` → `1`, `LV.3` → `V`). The task's files in `task-notes/limitations/` are
`phase-<N>/$ARGUMENTS-brief.md` and `phase-<N>/$ARGUMENTS-report.md`.

The command has two parts. **Part A** writes the Brief and asks you every decision in one go, then
waits. **Part B** starts as soon as you have answered, and carries the task through to its commit
without stopping again, except for the stops in "When Part B still stops" below.

## Where to start

- If the task is ✅, ◑ or ✗ in `docs/LIMITATIONS_CHECKLIST.md`, say so and stop.
- If its Brief exists and records "Decisions taken", or needs none, skip to Part B. If the task is ◐,
  continue from the point its Brief and `git log` show was reached, without redoing finished steps.
- If its Brief exists but decisions are still open, go to step A4.
- Otherwise start at Part A.

## Part A — Brief and decisions

1. **Read** only what the task needs: its row and its phase's section in
   `docs/LIMITATIONS_CHECKLIST.md`, the rules there, and the phase Brief
   `task-notes/limitations/phase-<N>-brief.md` if it exists. Then read the sources the row's "From"
   column names (only their limitations and the parts the task depends on), and the code and ADRs
   the task would touch.
2. **Check dependencies.** Every "Needs L<x>.<y>" of this task must have a verdict (✅ or ◑) in the
   checklist. If one does not, name it, say which task to run first, and stop. Also re-check
   against the code and newer studies that the limitation is still open. If later work already
   cleared it, say so with the proof, propose moving it to "Already cleared by later work", and stop.
3. **Write the Brief** with the template in `docs/WORKFLOW.md` §2, in the explanation style of
   `CLAUDE.md` §1 (plain language, every symbol defined, a worked example with small numbers,
   pseudocode as numbered steps, no code blocks). Start from the task's part of the phase Brief if
   there is one. Put at the top: the limitation, where it was stated, and the success criterion that
   decides the verdict. If the task runs a study, also give its study ID, the predictions to be
   written before any run, the seeds, the budget and the estimated run time. If the phase has no
   Brief yet, also write `task-notes/limitations/phase-<N>-brief.md` in the layout of
   `task-notes/limitations/phase-1-brief.md`, as `/limitation-brief <N>` would. Save the task Brief,
   add or update the phase's row in `task-notes/README.md`, and post the whole Brief in the chat.
4. **Collect every decision the task needs, and ask them all at once** with the AskUserQuestion
   tool (up to 4 questions per call; use more calls only if more are needed). Each question names
   the task and stands on its own. Each option says what it means and what it costs, and the
   recommended one comes first, marked "(Recommended)". The decisions are:
   - open decisions of the phase Brief that this task depends on;
   - any architectural choice not covered by `docs/ARCHITECTURE.md` or `docs/DECISIONS.md`
     (`CLAUDE.md` §3, rule 6);
   - any contract change, which needs an ADR and a version bump;
   - if the task's runs are estimated above 30 minutes in total: the run plan (runs, seeds, budget,
     estimated time) to approve, shorten or postpone;
   - creating the branch `limitations-phase-<N>`, if it does not exist yet.

   If the task needs no decision at all, say so in one line and go straight to Part B.
5. **Wait for the answers.** If the user answers in the chat instead, or chooses "Other", take the
   answer from there. If an answer is unclear, ask that one question again; do not guess.

## Part B — Do the task

6. **Record the decisions** under "Decisions taken" in the task Brief, with the date and, for each
   one, the option chosen and who chose it. Write an ADR in `docs/DECISIONS.md` for every
   architectural choice or contract change. Mark the task ◐ in `docs/LIMITATIONS_CHECKLIST.md`.
7. **Branch:** if `limitations-phase-<N>` does not exist, check that `main` is clean and up to date
   (`git status`, `git pull`) and create it from `main`. Otherwise switch to it. Never work on `main`
   or on a roadmap phase branch.
8. **Implement** only the files named in the Brief. Follow every rule in `CLAUDE.md` §3–5 and the
   checklist's rules:
   - old studies and Reports are never rewritten: a repeat is a new study with its own ID, and the
     old study gets only a dated line that links to it;
   - predictions are written into the new study's document before any run starts;
   - the study script is committed (`limitation $ARGUMENTS: study script`) before its runs start;
   - held-out tracks and roads are never used for training, tuning or choosing.
9. **Run** the task's experiments as approved in step 4. Never run a test suite beside a real
   training run. Record every run ID.
10. **Verify** in the tiers of `docs/WORKFLOW.md` §1a: while fixing, only the touched areas and
    `--lf`; the full Python suite **once** before the Report; for web changes `npm run test` and the
    affected Playwright specs (the full suite only when shared web code changed). Run suites on mains
    power with no NeuroDrive tab open. Show the commands and summarise the real output. Mark ☑ when
    implemented.
11. **Verdict.** Judge the task against the success criterion in its Brief:
    - ✅ cleared: built or tested, and its check passed (a result that stays the same still counts);
    - ◑ partly cleared: say exactly what remains;
    - ✗ tried, not cleared: say why.

    Write the verdict into the task's row with the date and the proof (study, numbers, commit). For
    a ◑ or ✗, also say what remains in "Verified on / notes".
12. **Report** (template `docs/WORKFLOW.md` §3), plain language, no code blocks, with the verdict and
    its proof at the top and the decisions taken listed. Walk through how the code maps to the maths
    and re-run the worked example. Save it as `phase-<N>/$ARGUMENTS-report.md`, update the phase's
    row in `task-notes/README.md`, and post the whole Report in the chat. Never stage `task-notes/`.
13. **Record:** a `docs/LEARNING_JOURNAL.md` entry titled "Limitation $ARGUMENTS — <title>"; new
    terms in `docs/GLOSSARY.md`; `CLAUDE.md` §6 if a command changed; a row in
    `docs/EXPERIMENT_PROTOCOL.md` §5 for a new study. Then commit on `limitations-phase-<N>`
    following `docs/WORKFLOW.md` §7: check `git status`, stage files by name, review the staged diff
    for secrets, message `limitation $ARGUMENTS: <summary>`. Do not push.
14. **Stop.** Name the next open task of the phase, but do not start it.

## When Part B still stops

These come from `CLAUDE.md` §3 and cannot be waived. Stop, report what happened, and ask:
- a check still fails after two fix attempts: give the diagnosis;
- the task turns out larger than its Brief: propose a split;
- a new decision appears that step 4 did not cover (a contract change, an architectural choice, or
  runs expected to take more than half again the approved time): ask it with AskUserQuestion, then
  carry on with the answer;
- the user asks a question: answer it fully first, then carry on.
