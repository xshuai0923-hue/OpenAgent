# API

## `GET /`

Returns basic API information for missing, wildcard, JSON-capable, or invalid
`Accept` headers.

```json
{"message": "AOS API"}
```

When `Accept` explicitly includes `text/html` with positive quality and does
not include `application/json` with positive quality, this route returns a
`307` redirect to `/ui/`.

## `GET /health`

Reports whether the API process is available.

```json
{"status": "ok"}
```

## `GET /capabilities`

Uses the authenticated read boundary and returns only composed public
capabilities. It never exposes Provider, model, endpoint, credentials, paths,
arguments, or tool results.

```json
{"tools":{"enabled":true,"names":["calculate","get_current_datetime"]}}
```

When tools are disabled, `enabled` is `false` and `names` is empty. Names are
sorted.

## `POST /agent/run`

The legacy request and response remain exact:

```json
{"input":"hello"}
```

```json
{"output":"..."}
```

Retrieval and managed Prompt selection are optional and explicit:

```json
{
  "input": "question",
  "retrieval": {"enabled": true, "top_k": 5},
  "prompt": {
    "prompt_id": "opaque-id",
    "version": null,
    "variables": {"audience": "operator"}
  }
}
```

Validated prior turns may be supplied with either capability:

```json
{
  "input": "What did I ask before?",
  "history": [
    {"role": "user", "content": "My project is Atlas."},
    {"role": "assistant", "content": "Understood."}
  ]
}
```

History defaults to an empty list. It accepts at most 20 messages and 64,000
characters total; each strict `user` or `assistant` message must contain 1 to
20,000 characters. Roles alternate from `user` and end with `assistant`.
Unknown fields or incomplete turns return `400 invalid_input` without invoking
the Runtime or Provider. History is request-owned and is never persisted by
the server.

An enabled retrieval response contains `performed`, a `matches` or
`no_matches` outcome, and ordered citations with only source display name,
chunk index, and finite score. A selected Prompt response contains only its
opaque identifier and resolved immutable version. Extension fields are omitted
when not selected.

Reserved Prompt variables are `question` and `context`; callers cannot
override them. Retrieval errors take precedence over Prompt errors, and neither
path silently falls back to ordinary generation.

The optional strict object `"tools":{"enabled":true}` enables the complete
server-owned tool allowlist for one request. Omission or `false` preserves the
legacy tool-free request. Clients cannot submit tool names, definitions,
arguments, code, endpoints, or credentials. Explicit use when the deployment
has no composed tool support returns HTTP 503 with code `tools_unavailable`
before generation; it never downgrades to a plain model request. The initial
allowlist contains only `get_current_datetime`.

When configured, `calculate` is added to that allowlist. It accepts only a
model-generated decimal expression using `+`, `-`, `*`, `/`, and parentheses.
Clients still enable the composed allowlist as a whole and cannot select an
individual tool name.

Provider message order is the resolved system message when present, validated
prior turns, then the current user message after optional retrieval and managed
Prompt formatting. Existing requests without history preserve their original
single-turn behavior.

## Knowledge routes

- `POST /knowledge/documents` accepts one bounded `.txt` multipart upload.
- `GET /knowledge/documents` lists indexed document metadata.
- `DELETE /knowledge/documents/{document_id}` removes one document.
- `POST /knowledge/search` performs bounded exact similarity search.
- `GET /knowledge/index/status` reports fingerprint and rebuild state.
- `POST /knowledge/index/rebuild` starts an explicit generation rebuild.

## Prompt routes

- `POST /prompts` creates a Prompt and immutable version 1.
- `GET /prompts` and `GET /prompts/{prompt_id}` list Prompt metadata.
- `POST /prompts/{prompt_id}/versions` adds an immutable version.
- `POST /prompts/{prompt_id}/activate` changes the active version.
- `POST /prompts/{prompt_id}/render` previews safe single-pass rendering.

All operational routes use the existing authentication and CSRF boundary when
authentication is enabled. Errors use the fixed sanitized two-field envelope.
