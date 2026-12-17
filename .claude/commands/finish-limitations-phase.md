---
description: Complete a limitations phase - check every verdict, write the phase Report, merge into main, tag, push after confirmation
argument-hint: <phase, e.g. 1, 12 or V>
---
Finish **limitations phase $ARGUMENTS** on the branch `limitations-phase-$ARGUMENTS`, following
`docs/WORKFLOW.md` §7 ("Per phase") with the differences below.

1. **Check completeness.** Every task `L$ARGUMENTS.<n>` in `docs/LIMITATIONS_CHECKLIST.md` has a
   verdict: ✅ cleared, ◑ partly cleared or ✗ tried, not cleared, each with its date and proof. A task
   left ⏸ (deferred) is allowed only if the user agreed to it and the reason is written in its row.
   Every task has its Report in `task-notes/limitations/phase-$ARGUMENTS/`. If anything is missing,
   list it and stop.
2. **Check health.** Check that the laptop is on mains power. Close other NeuroDrive tabs. Then run
   the full Python suite, Vitest and the **full** Playwright suite (`npx playwright test
   --workers=1`) if the phase changed anything in `web/`, and
   `uv run python -m pre_commit run --all-files`. All must pass. Run nothing else beside them.
3. **Check safety.** Run `git status` and review `git diff main...HEAD --stat`: no `runs/`, `data/`,
   databases, `.env` files, keys, large binaries or personal paths. Check that no older study's
   numbers or verdicts were rewritten: an old study may only have gained a dated link line.
4. **Write the phase Report** in `task-notes/limitations/phase-$ARGUMENTS-report.md`: one row per task
   with its verdict, proof and what remains; the new studies and what they changed in the project's
   conclusions; and what stays open. Use the explanation style of `CLAUDE.md` §1. Update the phase's
   row in `task-notes/README.md`. Post the Report in full in the chat.
5. **Update the docs:** in `docs/LIMITATIONS_CHECKLIST.md`, the phase's Overview row gets its counts
   (for example "✅ 6 · ◑ 1 · ✗ 1") and the tag `limitations-phase-$ARGUMENTS`; a phase summary in
   `docs/LEARNING_JOURNAL.md`; and, if a conclusion of `docs/studies/FINAL.md` changed, a dated note
   in it that links to the new study (the old text stays). Commit
   `docs: complete limitations phase $ARGUMENTS`.
6. **Merge and tag:** switch to `main`, pull, merge `limitations-phase-$ARGUMENTS` with a merge
   commit (no fast-forward), then create the annotated tag `limitations-phase-$ARGUMENTS` with a
   one-line summary of its verdicts.
7. **Confirm before pushing:** show the user exactly what will be pushed (`main`, the branch, the
   tag) and wait for a yes. Then push, and report the CI result on GitHub.

Do **not** create the next limitations branch: the user chooses which phase comes next. Never
force-push, never use `--no-verify`, never move or delete an existing tag.
