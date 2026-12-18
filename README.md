# AOS

Personal Agent Operating System API, built with FastAPI.

## Requirements

- Python 3.11
- Docker with Docker Compose (optional)

## Local development

Create and activate a virtual environment, then install the project and development
tools:

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install --requirement requirements-dev.lock
```

Start the API locally:

```bash
export OPENAGENT_PROVIDER=openai
export OPENAI_API_KEY=<provider-credential>
export OPENAGENT_OPENAI_MODEL=gpt-4.1-mini
uvicorn app.main:app --reload
```

The API is available at `http://localhost:8000`. Its health endpoint is
`http://localhost:8000/health`.

## Bounded production tool

The first production tool profile is available only for the exact Zhipu
`glm-5.3` selection. Enable it explicitly and choose a fixed local UTC offset
in minutes (Shanghai is `480`):

```text
OPENAGENT_PROVIDER=zhipu
OPENAGENT_ZHIPU_MODEL=glm-5.3
OPENAGENT_TOOLS_ENABLED=true
OPENAGENT_TOOL_TIME_UTC_OFFSET_MINUTES=480
OPENAGENT_CALCULATOR_ENABLED=true
```

The model may then call the server-owned `get_current_datetime` tool and, when
separately enabled, the bounded decimal `calculate` tool. Neither performs
network, filesystem, process, database, or environment access. The calculator
accepts only decimal literals, parentheses, and `+`, `-`, `*`, or `/`.
`GET /capabilities` reports the tools actually composed. A legacy
`{"input":"hello"}` request remains tool-free; explicit use is
`{"input":"What time is it?","tools":{"enabled":true}}`. If the deployment is
not capable, the request returns `503 tools_unavailable` without calling the
model or silently retrying as ordinary generation.

## Project blockers demo

From the checkout, run the synthetic project through the existing Agent loop:

```sh
python -m examples.project_blockers_demo
python -m examples.project_blockers_demo --scenario invalid_date
python -m examples.project_blockers_demo --scenario empty
python -m examples.project_blockers_demo --scenario timeout
```

The output shows the tool arguments, correlated tool result, and final answer.
The host selects the project, and the tool accepts only the two dates. The
default run uses a local model fixture. The demo is separate from the HTTP app
and uses synthetic tasks. With `OPENAI_API_KEY` set, pass `--live` to send the
synthetic success case to OpenAI. Set `OPENAGENT_DEMO_MODEL` to select another
tool-capable model for the demo.

## Provider profiles

Provider selection is explicit and fixed for the application lifetime. The
required selector has no implicit default:

```text
OPENAGENT_PROVIDER=openai
```

or:

```text
OPENAGENT_PROVIDER=ollama
```

The additional hosted selections are `deepseek`, `doubao`, `qwen`, and
`zhipu`. Each uses the bounded OpenAI-compatible Chat Completions subset,
requires its own credential and an explicit model, and never falls back to a
different Provider. Tools remain unsupported except for the separately
validated Zhipu `glm-5.3` profile described above. The calculator is an
optional member of that server-owned profile and remains disabled by default.

The hosted OpenAI profile uses `OPENAGENT_OPENAI_MODEL` to select the model
and requires `OPENAI_API_KEY`. Set the model to an ID available to your
OpenAI project and restart the service. For example:

```bash
export OPENAGENT_PROVIDER=openai
export OPENAI_API_KEY=<provider-credential>
export OPENAGENT_OPENAI_MODEL=gpt-4.1-mini
```

The endpoint is `https://api.openai.com/v1` with a 30-second timeout.
Missing model configuration retains the legacy `gpt-5-mini` value for existing
installations. New installations should set the model explicitly, as shown in
`.env.example`. Explicit empty values and model IDs containing whitespace or
control characters fail startup with a configuration error. The selected model
must accept this application's Chat Completions parameters, including
`temperature` and `max_tokens`. Provider access and quota are checked by the
actual inference request.

The host-local Ollama profile uses the tested non-streaming OpenAI-compatible
generation subset. Start and manage Ollama separately, ensure the selected model
is already available, and provide all inputs explicitly before starting
OpenAgent:

```bash
export OPENAGENT_PROVIDER=ollama
export OPENAGENT_OLLAMA_BASE_URL=http://127.0.0.1:11434/v1
export OPENAGENT_OLLAMA_MODEL=<installed-model-name>
export OPENAGENT_OLLAMA_TIMEOUT=30
uvicorn app.main:app --reload
```

The Ollama profile sends no Provider credential or Authorization header. It
does not discover endpoints or models, download models, fall back to OpenAI, or
support tools, streaming, or embeddings. Tool-enabled requests are rejected
before network dispatch.

This Sprint does not define container-to-host Ollama connectivity. The existing
Docker profile remains suitable for the hosted OpenAI selection only.

## Optional Knowledge, RAG, and managed Prompts

Knowledge and Prompt management are opt-in and use a bounded single-process
SQLite profile. Enable them independently with
`OPENAGENT_KNOWLEDGE_ENABLED=true` and
`OPENAGENT_PROMPTS_ENABLED=true`. Set `OPENAGENT_DATA_DIR` to a controlled,
writable directory. Knowledge also requires an explicit, independent Embedding
profile; see `.env.example` for the complete bounded inputs.

Only controlled `.txt` multipart uploads are accepted. Retrieval is enabled per
Agent request, and a managed Prompt is selected by opaque identifier with an
optional immutable version. Neither capability is applied implicitly. The
legacy request remains:

```json
{"input":"hello"}
```

and still returns exactly `{"output":"..."}`. Retrieval-enabled responses add
safe match metadata, while Prompt-enabled responses add only the resolved
Prompt identifier and version. Citations describe evidence supplied to the
model; they do not claim that generated text used it correctly.

## Conversational web interface

The dependency-free same-origin interface is served at `/ui/`. Browser
navigation to `/` redirects there only when the request explicitly prefers
HTML; API clients, wildcard requests, and JSON-capable requests retain the
legacy `{"message":"AOS API"}` response.

Conversation drafts are page-local and disappear on reload. Each follow-up
sends only a strictly validated, bounded set of prior user/assistant turns with
the current request; OpenAgent does not create server-side conversation state
or browser storage. The interface can explicitly enable the existing Knowledge
retrieval contract, manage bounded `.txt` documents, and display returned
citations. Retrieval remains off by default and never falls back silently when
unavailable.

## Quality checks

Run the tests and code-quality checks:

```bash
pytest
ruff check .
black --check .
```

Install and run all pre-commit hooks:

```bash
pre-commit install
pre-commit run --all-files
```

After changing dependencies in `pyproject.toml`, regenerate the Linux runtime lock
inside the same Python base image used by Docker, then regenerate the local
development lock:

```bash
docker run --rm --volume "$PWD:/src" --workdir /src python:3.11-slim \
  sh -c "pip install pip-tools && pip-compile --strip-extras \
  --output-file requirements.lock pyproject.toml"
pip-compile --strip-extras --extra dev --output-file requirements-dev.lock pyproject.toml
```

## Docker

The containerized MVP exposes an unauthenticated, provisional API on the local
machine only. Do not publish it to an untrusted network.

Copy the environment template, keep `OPENAGENT_PROVIDER=openai`, and set your
OpenAI credential in the local `.env` file:

```bash
cp .env.example .env
```

`.env` is ignored by both Git and the Docker build context. Never commit, print,
or copy its credential into the image or Compose file.

Validate the Compose definition without printing its rendered environment, then
build and start the API:

```bash
docker compose config --quiet
docker compose up --build --detach
```

The application intentionally fails startup when `OPENAGENT_PROVIDER` is absent
or unsupported, or when the selected OpenAI profile has no `OPENAI_API_KEY`.
After startup, wait for the service to become healthy:

```bash
docker compose ps
curl http://localhost:8000/health
```

Expected health response:

```json
{"status":"ok"}
```

Call the provisional Agent endpoint:

```bash
curl --request POST http://localhost:8000/agent/run \
  --header "Content-Type: application/json" \
  --data '{"input":"hello"}'
```

### Optional local operator authentication

Authentication is disabled by default. The supported MVP profile is one
process, one worker, one replica, and one local operator. To enable it, generate
a 32-byte unpadded base64url credential locally, compute its SHA-256 verifier,
and runtime-inject these values through the uncommitted `.env` file:

```text
OPENAGENT_AUTH_ENABLED=true
OPENAGENT_AUTH_VERIFIER='v1$sha256$<unpadded-base64url-digest>'
OPENAGENT_PUBLIC_ORIGIN=http://127.0.0.1:8000
```

Submit the original credential to `POST /auth/session`. A successful request
returns `204 No Content`; the browser manages the opaque `HttpOnly` Session
Cookie. All Sessions and brute-force state are process-local and are invalidated
on restart. The credential and verifier must not be placed in the image, Compose
file, logs, volumes, or committed files.

The only permitted non-local profile terminates HTTPS at a trusted ingress and
keeps the application port private. Public deployment, multiple workers, and
multiple replicas are not supported by this MVP profile.

Successful responses have this shape:

```json
{"output":"..."}
```

Inspect service logs and stop the local deployment:

```bash
docker compose logs api
docker compose down
```

Runtime failures use the sanitized HTTP error contract. Logs and responses must
not contain the credential, raw Provider errors, or stack traces.
