# Parallel development

Use [docs/ROADMAP.md](docs/ROADMAP.md) for feature IDs, ownership and acceptance criteria.
Read [ARCHITECTURE.md](ARCHITECTURE.md) for the interfaces both developers use.
Verify the current branch and working tree before edits. Develop on the assigned
personal branch only. Never push directly to main. Leave commits, pushes and
merges to the developers unless they explicitly request them.

## Checkpoints on this laptop

- The root files PROJECT_STATUS.md, FEATURES.md and DEVELOPMENT_LOG.md belong to
  this clone. Never force-add them, publish their contents or store secrets in them.
- On START for an assigned ID, use the shared roadmap to add the matching feature
  to the local FEATURES.md if missing. Preserve earlier entries and approvals.
  Record the personal branch, feature ID, test evidence and next step locally.
- On RESUME compare the saved branch and feature with Git and the roadmap.
  Local checkpoints survive branch switches. When reviewing the other developer's
  branch, leave personal checkpoints alone. Return to the assigned branch before
  resuming implementation.
- During parallel work, leave the shared roadmap, interfaces, dependency pins
  and toolkit settings unchanged. Agree on changes first. The iteration lead
  applies shared edits once at integration. Keep custom instructions outside
  the managed block below.

## Reviews

Explain the AI decision, Python calculation and validation for the assigned
feature. Test with synthetic inputs and stubbed Groq responses. Report real
test commands, results and skipped checks. Keep raw uploads and API keys out of Git.
Share a short summary of the tests in the pull request. Both developers verify
the same combined revision before merging into main.
<!-- deep-devkit:start -->
# Deep DevKit
Only activate at this project root with its own matching .devkit/config.json and skills-lock.json. Ignore inherited activation in other projects. Never change global settings.
Automatically select only relevant installed skills from the lock by task. Read matching SKILL.md on demand. Respect local restrictions over skill suggestions. Stay inside this project.
Modules: core, planning, architecture, backend, frontend, testing, security, workflow. Stack: Streamlit / Python, CrewAI, Groq / FAISS vector index
Always read deep-workflow first. RESUME from status and actual changes. Never build a whole app at once. Only work on the authorized feature. Stop after backend, basic and final UI for explicit approvals. Save every checkpoint. Workflow: feature
Only the user tests the frontend manually. Never automate browser, frontend or visual checks. Give instructions and expected results and wait for feedback.
Find the root cause first. Choose the smallest maintainable fix without a line cap. Reuse code and dependencies. Avoid whole-file rewrites, unrelated edits, renames and unjustified refactors. Read only relevant files and dependencies, skip unchanged rereads, limit terminal output and explanations, never repeat code unnecessarily. Preserve validation, security and correctness. Review the final diff.
<!-- deep-devkit:end -->