# Architecture

## Current structure

The application is a single-process, single-replica FastAPI service running on
Python 3.11. The ASGI application is defined in `app/main.py` and served by
Uvicorn.

The composition root in `app/core/lifespan.py` creates one generation Provider
and, when explicitly enabled, an independent Embedding Provider, bounded
Embedding wrapper, SQLite vector store, Retriever, RAG service, Knowledge
service, and Prompt service. Chat and Knowledge share the same Retriever,
Embedding Provider, and vector store. Chat and Prompt HTTP handling share the
same Prompt service.

Upper layers depend on storage-neutral Knowledge and VectorStore contracts.
SQLite is confined to its adapters. Exact similarity search is bounded and
intended only for this single-process profile; multiple workers or replicas are
not supported.

Retrieval and managed Prompt selection are request-explicit. Retrieval runs
before Prompt resolution. Any classified retrieval or Prompt failure stops
before generation, with no silent fallback. A legacy `POST /agent/run` request
continues through AgentLoop and retains the exact one-field response.

Explicit production tools follow a separate bounded path:

```text
HTTP tools.enabled -> Runtime availability check -> request-local AgentLoop
  -> Chat preparation (history/RAG/Prompt evidence retained)
  -> Zhipu glm-5.3 function call -> ToolExecutor -> ToolRegistry
  -> allowlisted current-time or calculator tool
  -> correlated tool result -> final generation
```

Each `AgentLoop.run()` owns its local `AgentStateMachine`; the
application-scoped loop retains no active or most-recent execution state. Only
Application Composition can register tools. The bounded profile contains a
no-argument clock tool and an optional decimal calculator and excludes
arbitrary I/O, MCP, plugins, background execution, and user-defined schemas.

Optional conversation history is immutable, bounded, and owned by one
request. History-bearing requests bypass the shared AgentLoop and reach Chat
as an isolated message tuple, ordered between the resolved system message and
the current user turn. Neither Runtime nor Chat persists it, and no Session or
conversation identifier is introduced.

The dependency-free Frontend under `app/frontend/` consumes only same-origin
HTTP contracts. It owns ephemeral drafts, responsive presentation, explicit
Knowledge controls, citations, pending state, and sanitized failures. It does
not access Runtime, application state, Providers, stores, credentials, or
browser persistence. Streaming, WebSocket, and SSE remain outside this
contract.

Raw uploads are staged only under the controlled data root, removed after
ingestion, and never exposed as server paths. Persistent state consists of the
SQLite knowledge index and immutable Prompt versions.
