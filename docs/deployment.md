# Deployment

## Docker Compose

Build and start the development service:

```bash
docker compose up --build -d
```

The API is bound to `127.0.0.1:8000` and is not exposed on other host network
interfaces.

Check its status and stop it with:

```bash
docker compose ps
docker compose down
```

## OpenAI model selection

Set `OPENAGENT_PROVIDER=openai`, `OPENAI_API_KEY`, and
`OPENAGENT_OPENAI_MODEL` before starting the service. The example environment
file selects `gpt-4.1-mini`; select an ID your API project can use. The normal
Uvicorn process reads environment variables. Compose forwards the optional
`.env` file to its container, so the same model setting applies there.

The Java risk-report integration reads its configured OpenAgent directory's
`.env` and overlays process environment variables before using this loader.
A process setting therefore takes precedence over that file. Restart the
service after changing the model.

If the variable is absent, existing installations retain `gpt-5-mini`.
Set a model explicitly when migrating those installations. The configured
model must support the existing Chat Completions request fields.

## Bounded tools

Tools default off. The only approved profile is
`OPENAGENT_PROVIDER=zhipu` with `OPENAGENT_ZHIPU_MODEL=glm-5.3`. Set
`OPENAGENT_TOOLS_ENABLED=true` and a base-10
`OPENAGENT_TOOL_TIME_UTC_OFFSET_MINUTES` from `-840` through `840`. An invalid
value or any other Provider/model combination fails startup safely. The
existing `.env` forwarding carries these settings; no credential is placed in
the image or Compose file.

Set `OPENAGENT_CALCULATOR_ENABLED=true` to add the bounded decimal calculator
to the same server-owned allowlist. It defaults off, has no credential or
network dependency, and accepts only `+`, `-`, `*`, `/`, and parentheses.

Use `GET /capabilities` after startup to verify effective availability. The
fixed offset does not follow daylight-saving changes automatically; update it
and restart the single application instance when local policy changes.

## Optional Knowledge and Prompt profile

Knowledge and Prompt management are disabled by default. The supported profile
is one process, one worker, and one replica. Enable either capability only with
a writable controlled data directory:

```text
OPENAGENT_KNOWLEDGE_ENABLED=true
OPENAGENT_PROMPTS_ENABLED=true
OPENAGENT_DATA_DIR=/var/lib/openagent
```

Knowledge requires an independently configured Embedding Provider. Select
`openai` with a dedicated embedding credential or `ollama` without a
credential, and explicitly configure its base URL, model, returned dimension,
timeout, batch size, concurrency, and normalization. Generation credentials
are never reused implicitly for embeddings.

Compose mounts the named volume `openagent-data` at `/var/lib/openagent`.
Back up the volume while the application is stopped or while using an
operator-managed SQLite-consistent snapshot procedure. Do not copy individual
database files from a running instance. Raw source documents are not retained.

Startup fails closed for invalid data roots or incomplete Embedding profiles.
Fingerprint mismatch requires an explicit index rebuild; retrieval never falls
back to generation when the selected index is unavailable.

## Same-origin browser interface

The service exposes its internal Frontend at `/ui/` on the same loopback-bound
origin as the API. A browser-style HTML request to `/` receives a temporary
redirect; API callers retain the JSON root response. No CORS policy, second
origin, frontend build service, or public listener is required.

Drafts and bounded history exist only in the current page and request. Reloading
the page clears them. Knowledge controls reflect the configured server profile:
when Knowledge or its Embedding profile is unavailable, retrieval is disabled
instead of being silently removed. Existing authentication and CSRF boundaries
continue to apply to all browser calls.
