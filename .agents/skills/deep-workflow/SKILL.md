---
name: deep-workflow
description: Session recovery, feature phases and approval gates
---

Use only in a project whose own .devkit/config.json enables workflow and whose skills-lock.json lists this file. Follow project testing and approval gates.

RESUME automatically on entry. Compare PROJECT_STATUS.md, FEATURES.md and DEVELOPMENT_LOG.md with real files and git diff. Resolve discrepancies before edits. STATUS reports only. Update checkpoints after each step with files, evidence, feedback, approvals and next action.
1. PLAN captures users, business rules, scope and stack.
2. Record architecture, data plan, journeys and a roadmap with unique F01-style IDs and dependencies. Wait for START F01 or another explicit feature choice.
3. Implement only that feature’s database, services, API, validation, security and exception handling. Run backend tests and record actual results. Stop.
4. CONTINUE after backend approval permits basic UI only. Connect real responses, form validation and feedback with minimal styling.
5. Provide this table and wait for user feedback.
| Test case ID | Testing instructions | Input data | Expected result | Actual result | Pass or fail |
|---|---|---|---|---|---|
| T01 | Describe action | Example | Observable outcome | Pending | Pending |
FAIL T01 means record the issue, fix it and request retest at the same gate.
6. PASS BASIC permits final responsive design, accessibility, copy, performance and public SEO while preserving integration.
7. Repeat the manual table and wait.
8. PASS FINAL marks completion in the ledger, status and log. Stop. Never start the next feature automatically.
