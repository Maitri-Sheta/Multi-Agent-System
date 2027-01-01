---
name: deep-architecture
description: System design, service boundaries and API contracts
---

Use only in a project whose own .devkit/config.json enables architecture and whose skills-lock.json lists this file. Follow project testing and approval gates.

Trace the critical journey through components and data owners. Start with a modular monolith. Extract services only for demonstrated scaling or isolation needs. Specify request, response, authorization, errors and compatibility. Apply SOLID at changing boundaries, remove proven duplication and defer speculative abstractions. Record context, options, decision, load assumptions and reversal cost in an ADR.
