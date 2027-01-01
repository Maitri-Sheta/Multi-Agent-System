---
name: deep-backend
description: Python APIs, Django, DRF, FastAPI, Flask and Celery
---

Use only in a project whose own .devkit/config.json enables backend and whose skills-lock.json lists this file. Follow project testing and approval gates.

Write the API contract first. Validate inputs at the boundary and enforce object permissions inside services. For Django use scoped querysets and DRF serializers. For FastAPI inject dependencies and keep blocking I/O off the event loop. For Flask use blueprints and application factories. Keep middleware cross-cutting. Version breaking changes, bound pagination and allowlist filters and search fields. Map exceptions to stable responses, rate limit and log request IDs. Enqueue idempotent Celery jobs after commit with bounded retries. Test valid, invalid and forbidden requests.
