---
name: deep-testing
description: Test planning, Pytest, API regression and UAT
---

Use only in a project whose own .devkit/config.json enables testing and whose skills-lock.json lists this file. Follow project testing and approval gates.

Turn each criterion into happy, boundary and denial cases. Start with a failing backend unit test. Use isolated Pytest fixtures for integration tests, check response schema, persisted effects and rollback. Run regressions and record actual commands, counts and failures. Provide user acceptance steps with input and expected outcome. Never mark an unperformed check passed.
