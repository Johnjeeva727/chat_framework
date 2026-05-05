## Clients

Use this folder for outbound service integrations.

- Keep vendor-specific code here, not in framework orchestration or core settings.
- Start from `example_client.py`.
- If a project wants PeopleStrong, Remedy, Salesforce, ServiceNow, or any mock service, add a dedicated client module here.

Recommended pattern:

1. Read base URLs and secrets from generic settings.
2. Keep request/response normalization inside the client.
3. Return structured data that tools can expose to the rest of the framework.

Example reference:

- `example_document_client.py` is a deliberately tiny example-only client that demonstrates the shape of a reusable integration wrapper.
