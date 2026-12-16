# Academic project status

**Phase 01 · PASS · 16 December 2026**

Local branch `academic/web-data-mining` · Base `967613fe944d21ba6088d10629ec192a8893d8ff`

The local baseline is ready for review. The full backend suite passed 64 tests, including 55 unit and 9 integration tests. The CI selection covers 61 of the 64. TypeScript, 6 Vitest tests and the production build also passed. A real local scan completed, and the scorecard and three exports matched the original checkout under compatible dependencies.

[Decisions](DECISIONS.md) · [Verification commands, limitations and file inventory](phases/01.md) · [Python constraints](../../backend/constraints-py312.txt) · [Frontend lockfile](../../frontend/package-lock.json)

The handoff includes the local commit in an incremental Git bundle, a review patch, command logs, three screenshots and fixture exports. Use `git log -1 --format=%H -- docs/academic/phases/01.md` at this checkpoint for the phase commit. No remote run was triggered. Native Windows execution remains unverified.

**Next decision** — Review Phase 01 and explicitly authorize Phase 02 before beginning evidence separation. The two existing score displays differ on the same fixture. Preserve the distinction when interpreting screenshots. No research results exist yet.
