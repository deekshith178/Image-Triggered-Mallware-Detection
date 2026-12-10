---
name: stegoshield-progress
description: Continue work on this StegoShield project using plan.md and PROGRESS.md for context, and record verified outcomes after each task.
---

# StegoShield task workflow

Read only `PROGRESS.md` and `plan.md` in the project root to understand project status, scope, priorities, and remaining work. Do not scan the repository, read every source file, or repeat a whole-project audit for orientation. The latest dated progress entry takes precedence over historical entries.

Choose the next unblocked item from `plan.md`. Then read only the source files, tests, configuration, or evidence needed to implement and verify that item. Follow applicable agent instructions. Use narrow searches when a needed path is unknown; do not load the entire project.

After each completed task, and before stopping an incomplete task, update `PROGRESS.md` with:
- The date, task, changes, and relevant file paths.
- Commands actually run, observed results, and evidence paths, including test failures and skips.
- Remaining work, exact blockers, and the next executable step.

Keep the current status and `plan.md` checkboxes consistent. Distinguish implemented code, passing tests, and measured dataset results. Do not mark training, benchmarks, or deployment complete without their actual artifacts. Keep historical measurements explicitly dated; never infer that an old background job is still running.

Use the existing `PROGRESS.md` spelling; do not create duplicate progress files. Keep these two context files sufficient for the next agent to continue without reading other planning documents. Preserve the actual PNG script-payload scope and report missing weights or data honestly.
