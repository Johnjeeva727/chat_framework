## App Structure

This `app/` package is the reusable framework core.

- `api/`: FastAPI routes, request/response schemas, and HTTP-facing logic.
- `clients/`: example external service clients and project-specific integrations.
- `core/`: settings, dependency injection, middleware, and shared app wiring.
- `domain/`: business-facing abstractions such as agents, tools, memory, and RAG services.
- `infrastructure/`: concrete implementations for auth, DB, storage, vector stores, parsing, and secrets.
- `orchestration/`: graph assembly and execution nodes.

For a new project:

1. Add project-specific tools in `app/domain/tools/`.
2. Register them in `app/domain/tools/init.py`.
3. Add custom orchestration nodes if you need domain routing.
4. Keep framework services generic unless the change belongs to all projects.
