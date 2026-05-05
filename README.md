# Enterprise Chatbot Framework

Reusable enterprise chatbot scaffold for teams that need orchestration, RAG, memory, auth, observability, caching, and ingestion without being locked to one domain.

## What This Repo Gives You

- FastAPI backend with orchestration and routing hooks
- Retrieval and grounding pipeline for enterprise knowledge sources
- Session and user memory foundations
- Authentication, caching, metrics, and startup lifecycle wiring
- Clean extension points for project-specific tools, clients, and nodes

## Quick Start

### 1. Clone and enter the project

```bash
git clone <repo-url>
cd enterprise-chatbot-framework
```

### 2. Create a virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Mac/Linux:

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment

Copy `.env.example` to `.env` and fill in the required values.

Important notes:

- `EXTERNAL_API_1_*` and `EXTERNAL_API_2_*` are generic integration slots.
- A project can use those slots for any live service or any mock service.
- Legacy vendor-style env names are still accepted as compatibility aliases during transition.

### 5. Run the app locally

```bash
uvicorn app.main:app --reload
```

Open:

- Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Health check: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

### 6. Run the UI locally

```bash
cd ui
npm install
npm run dev
```

Open:

- UI dev server: [http://127.0.0.1:5173](http://127.0.0.1:5173)

## Docker Option

If your team wants a containerized setup, this repo also supports Docker Compose.

### 1. Build the frontend assets

```bash
cd ui
npm install
npm run build
cd ..
```

### 2. Start the full stack

```bash
docker compose up --build
```

This starts:

- PostgreSQL
- Redis
- ChromaDB
- FastAPI backend

Use local runs when you want faster iteration, and Docker when you want a closer full-stack environment.

## Where New Projects Should Start

1. Add tools in `app/domain/tools/`.
2. Register them in `app/domain/tools/init.py`.
3. Add service clients in `app/clients/`.
4. Add or refine orchestration nodes in `app/orchestration/nodes/`.
5. Keep shared framework layers generic unless the change is useful across projects.

## Example Flow Included

This repo now includes an explicitly example-only orchestration slice:

- `app/clients/example_document_client.py`
- `app/domain/tools/example_document_lookup_tool.py`
- `app/orchestration/nodes/example_document_node.py`

It exists only as a reference implementation so a new team can see:

`message -> node -> tool -> client -> structured result -> answer`

Safe to delete or replace when starting a real project.
