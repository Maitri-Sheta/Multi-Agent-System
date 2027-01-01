---
name: deep-security
description: Defensive review of application and API changes
---

Use only in a project whose own .devkit/config.json enables security and whose skills-lock.json lists this file. Follow project testing and approval gates.

Map trust boundaries and sensitive data. Check authentication, deny-by-default role and object authorization, vetted password hashing, session rotation and expiry. Validate server-side, parameterize queries and restrict origins. Keep secrets outside source and redact logs. Minimize retention. Review dependency advisories and OWASP guidance. Add negative tests for forbidden access and malformed data.
