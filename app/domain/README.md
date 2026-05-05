## Domain Layer

This folder is where projects plug in behavior without rewriting the framework.

- `agents/`: orchestration-friendly agent abstractions.
- `tools/`: callable domain tools and registration hooks.
- `memory/`: session and user memory logic shared across projects.
- `rag/`: retrieval and grounding logic shared across projects.
- `services/`: higher-level domain services that coordinate framework features.

New-project rule of thumb:

- Put project-specific capabilities in `agents/`, `tools/`, and project services.
- Avoid hardcoding vendor or department names into shared framework code.

Example reference:

- `tools/example_document_lookup_tool.py` is intentionally example-only and shows how a tool can call a client and return structured data plus citations.
