# OpenAI model selection

Accepted within the user's request to make the model configurable.

The OpenAI generation profile reads an optional deployment input named
`OPENAGENT_OPENAI_MODEL`. Configuration owns validation and returns the
existing provider deployment object. Composition passes its model to the
existing OpenAI provider, which serializes it in the Chat Completions request.

The variable accepts a nonblank model ID with surrounding whitespace removed.
Internal whitespace, ASCII control characters, and DEL are rejected with a
sanitized ConfigurationError naming the input. When the variable is absent,
the legacy `gpt-5-mini` default remains for backwards compatibility. The
example environment file selects `gpt-4.1-mini`. Operators choose a model
available to their API project.

Other provider profiles ignore this setting. Endpoint, credentials, timeout,
capability declarations, request schema and tool enablement retain their
existing contracts. Model selection is deployment-owned and requires restart.
Model access, quota and compatibility with temperature and max_tokens still
depend on the selected upstream model.

Validation covers missing, custom, blank and malformed values, selection
isolation across providers, and normal startup passing the selected model
through to the generation request. All checks use synthetic credentials and
substitute transport.
