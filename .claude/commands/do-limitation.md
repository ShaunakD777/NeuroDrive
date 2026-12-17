---
description: Clear exactly one limitation task (L<phase>.<n>) with the full task loop, then stop
argument-hint: <limitation task id, e.g. L1.2>
---
Clear NeuroDrive limitation task **$ARGUMENTS** with the loop in `docs/WORKFLOW.md` §1. `<N>` below is
the phase in the ID (`L1.2` → `1`, `LV.3` → `V`).

1. **Read** only what the task needs: its row and its phase's section in
   `docs/LIMITATIONS_CHECKLIST.md`, the rules there, and the task's part of
   `task-notes/limitations/phase-<N>-brief.md`. If the phase has no Brief yet, stop and say that
   `/limitation-brief <N>` comes first. Then read the sources, code and ADRs the task names.
2. **Check before starting:**
   - every "Needs L<x>.<y>" of this task has a verdict (✅ or ◑) in the checklist; if not, name it
     and stop;
   - every decision in the phase Brief that this task depends on has been made by the user; if not,
     present it with the Brief's recommendation and stop;
   - the branch: if `limitations-phase-<N>` does not exist, check that `main` is clean and up to date
     (`git status`, `git pull`), then create it from `main`. If it exists, switch to it. Never work
     on `main` or on a roadmap phase branch.
3. **Brief** for this task: the task's part of the phase Brief, brought up to date (template
   `docs/WORKFLOW.md` §2). Post it in full in the chat. If the task is larger than described, needs
   a new architectural choice or changes a contract, stop after the Brief and ask (`CLAUDE.md` §3,
   rules 6 and 10).
4. **Implement** only the files named in the Brief. Mark the task ◐ in
   `docs/LIMITATIONS_CHECKLIST.md`. Follow every rule in `CLAUDE.md` §3–5, and the checklist's rules:
   - old studies and Reports are never rewritten: a repeat is a new study with its own ID, and the old
     study gets only a dated line that links to it;
   - predictions are written into the new study's document before any run starts;
   - the study script is committed (`limitation $ARGUMENTS: study script`) before its runs start;
   - held-out tracks and roads are never used for training, tuning or choosing;
   - a contract change needs an ADR and a version bump first.
5. **Run** the task's experiments, if any. If the total run time is estimated above 30 minutes, show
   the plan (runs, seeds, budget, time) and wait for a go-ahead. Never run a test suite beside a real
   training run. Record every run ID.
6. **Verify** in the tiers of `docs/WORKFLOW.md` §1a: while fixing, only the touched areas and
   `--lf`; the full Python suite **once** before the Report; for web changes `npm run test` and the
   affected Playwright specs (the full suite only when shared web code changed). Show the commands
   and summarise the real output. Mark ☑ when implemented. If a check still fails after two fix
   attempts, stop and report the diagnosis.
7. **Verdict.** Judge the task against the success criterion in the phase Brief:
   - ✅ cleared: built or tested, and its check passed (a result that stays the same still counts);
   - ◑ partly cleared: say exactly what remains;
   - ✗ tried, not cleared: say why.

   Write the verdict into the task's row with the date and the proof (study, numbers, commit). For a
   ◑ or ✗, also say what remains in "Verified on / notes".
8. **Report** (template `docs/WORKFLOW.md` §3), plain language, no code blocks, with the verdict and
   its proof at the top. Walk through how the code maps to the maths and re-run the worked example.
   Save it to `task-notes/limitations/phase-<N>/$ARGUMENTS-report.md`, update the phase's row in
   `task-notes/README.md`, and post the Report in full in the chat. Never stage `task-notes/`.
9. **Record:** a `docs/LEARNING_JOURNAL.md` entry titled "Limitation $ARGUMENTS — <title>"; new terms
   in `docs/GLOSSARY.md`; an ADR if a decision was made; `CLAUDE.md` §6 if a command changed; a row in
   `docs/EXPERIMENT_PROTOCOL.md` §5 for a new study. Then commit on `limitations-phase-<N>` following
   `docs/WORKFLOW.md` §7: check `git status`, stage files by name, review the staged diff for
   secrets, message `limitation $ARGUMENTS: <summary>`. Do not push.
10. **Stop.** Name the next open task of the phase, but do not start it.
