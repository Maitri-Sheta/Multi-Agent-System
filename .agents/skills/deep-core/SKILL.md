---
name: deep-core
description: Debugging, incremental changes and context management
---

Use only in a project whose own .devkit/config.json enables core and whose skills-lock.json lists this file. Follow project testing and approval gates.

Find the root cause first. Choose the smallest maintainable fix without a line cap. Reuse code and dependencies. Avoid whole-file rewrites, unrelated edits, renames and unjustified refactors. Read only relevant files and dependencies, skip unchanged rereads, limit terminal output and explanations, never repeat code unnecessarily. Preserve validation, security and correctness. Review the final diff.
Reproduce with one failing example. Trace the first divergence and test one hypothesis at a time. Add a regression test before the fix. Narrow searches to relevant directories. Summarize evidence and open questions before context runs low. Use installed RTK for concise output when available and verify unfiltered failures.
