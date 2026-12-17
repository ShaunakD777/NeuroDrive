---
description: Write the Brief for one limitations phase and save it to task-notes/limitations/, without changing project files
argument-hint: <phase, e.g. 1, 12 or V>
---
Prepare the Brief for **limitations phase $ARGUMENTS** (the tasks `L$ARGUMENTS.<n>` in
`docs/LIMITATIONS_CHECKLIST.md`), and save it locally.

1. **Read** the phase's section of `docs/LIMITATIONS_CHECKLIST.md`, its rules and "How we clear a
   phase". Then read the sources its "From" column names: the Reports in `task-notes/phase-<N>/`
   (or `task-notes/visual/`) and the studies in `docs/studies/`. Read only their limitations,
   conclusions and the parts a task depends on. Then read the code and ADRs each task would touch.
2. **Re-check every task against the code and the newer studies.** For each one, say whether it is
   still open. One that later work already cleared moves to "Already cleared by later work", with
   the proof (file, study or commit). One that turns out larger than its row says gets a proposed
   split.
3. **Check dependencies.** List every "Needs L<x>.<y>" in the phase and whether that task has a
   verdict yet. If one is missing, propose an order or a deferral (⏸); do not plan around it
   silently.
4. **Write the Brief** in the layout of `task-notes/limitations/phase-1-brief.md`:
   - a link to "How this works" in the Phase 1 Brief (do not repeat it);
   - one table row per task: ID, limitation, from, what we do, how we will know it is cleared
     (a measurable success criterion), and the verdict we expect;
   - sections 1–8 of the Brief template in `docs/WORKFLOW.md` §2, for the phase as a whole;
   - for every task that runs a study: its proposed study ID (for example S1c), the predictions to be
     written before any run, the seeds, the budget, and the estimated run time;
   - "Decisions for you": every choice not covered by `docs/ARCHITECTURE.md` or `docs/DECISIONS.md`,
     each with options, trade-offs and a recommendation, and every contract change that would need an
     ADR and a version bump;
   - "Already cleared by later work" and "Left as they are, on purpose".

   Follow the explanation style of `CLAUDE.md` §1: plain language, every symbol defined, a worked
   example with small numbers, pseudocode as numbered steps, no code blocks.
5. **Save** it to `task-notes/limitations/phase-$ARGUMENTS-brief.md`. If that file already exists,
   update it: change only what the re-check or a decision changed, and say at the top what changed and
   when. Add or update the phase's row in `task-notes/README.md` under "Limitations cleared, phase by
   phase". The folder is ignored by git.
6. **Post** the whole Brief in the chat, identical to the saved file.

Do **not** create a branch, and do not create or edit any other file. Stop after the Brief.
