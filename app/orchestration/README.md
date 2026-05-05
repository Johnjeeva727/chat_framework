## Orchestration

This folder contains the graph execution layer.

- `graph_builder.py`: the node registry for the runnable chat graph.
- `nodes/`: small focused node functions.

When adding a new project route:

1. Create a node in `nodes/`.
2. Keep the node small and explicit about what it writes into state.
3. Register the node in `graph_builder.py`.
4. Update routing only if the new route is part of the project contract.

Example reference:

- `nodes/example_document_node.py` shows a complete example-only flow:
  user message -> tool registry -> example tool -> example client -> answer/state update.
