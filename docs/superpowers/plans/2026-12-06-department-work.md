# Department Work Implementation Plan

**Goal:** Give a server administrator a shared roster, a timeline by employee, and a form for project and non-project work.

**Architecture:** Store roster changes and manual task receipts in the existing PostgreSQL event store. Use WorkPlan snapshots for assignments and a reserved internal plan for work outside projects. Department routes require the server administrator role, and project reads and writes also use project authorization.

1. Add application tests for roster history, manual task dates and retry behavior. Add the department commands and the timeline read model.
2. Add server routes, role checks, and client calls. Verify ordinary accounts are rejected and project membership is respected.
3. Add the Hub tab, employee timeline, and dialogs for roster and task input. Verify selection and period against the Qt interface.
4. Run focused server, reporting, and Qt tests and update the repository graph.
