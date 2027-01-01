# Inference server

`expertflow.server` exposes an ExpertFlow engine over HTTP using a **subset** of the OpenAI API. It is a research
server for local experiments and benchmarking, not a hardened production gateway. Everything outside the documented
subset is rejected with a structured HTTP 400 error that names the parameter; parameters are never silently ignored
(the only exception is `user`, which has no effect on generation).

## Install and start

```bash
pip install -e ".[server]"          # fastapi, uvicorn, pydantic; prometheus_client optional

# deterministic fake engine: no model, no GPU; useful to try the API and the benchmark tools
python -m expertflow.server --fake

# a real model (loads in the background; /ready turns 200 when the engine is loaded)
python -m expertflow.server --model Qwen/Qwen3-30B-A3B-Instruct-2507 --dtype bfloat16
```

From Python:

```python
from expertflow.api_types import EngineConfig
from expertflow.server import serve, create_app, ServerSettings

serve(EngineConfig(model="Qwen/Qwen3-30B-A3B-Instruct-2507"))          # blocking, 127.0.0.1:8000
app = create_app(my_engine, ServerSettings(max_queue=32))             # ASGI app for your own runner
```

`serve()` accepts an engine object, an `EngineConfig`, a dict of `EngineConfig` fields, a model id or a zero-argument
factory. `create_app(engine_or_factory, settings)` accepts an engine or a factory.

### Command line options

| Option | Default | Meaning |
|---|---|---|
| `--model` | | Hugging Face model id or local path |
| `--fake` | off | Serve the deterministic `FakeEngine` (model name `expertflow/fake-echo`) |
| `--revision`, `--dtype`, `--device`, `--max-batch-size`, `--max-seq-len`, `--trust-remote-code` | | Passed to `EngineConfig` |
| `--dispatch`, `--placement` | `auto`, `uniform` | MoE policies (`auto` resolves to the verified safe default `primary`) |
| `--host` | `127.0.0.1` | Bind address. Loopback by default |
| `--port` | `8000` | |
| `--api-key-file`, `--api-key` | none | Bearer token. Prefer the file or the `EXPERTFLOW_API_KEY` environment variable: `--api-key` is visible in the process list |
| `--insecure-no-auth` | off | Allow an unauthenticated server on a non-loopback address |
| `--served-model-name` | `--model` | Name reported by `/v1/models` and required in requests |
| `--max-concurrency` | `1` | Engine requests running at once. Raise only if the engine is thread safe |
| `--max-queue` | `64` | Requests waiting for a slot before new ones get 429 |
| `--request-timeout` | `600` | Seconds from arrival to last token before 504 |
| `--drain-timeout` | `30` | Graceful shutdown: seconds to let in-flight requests finish |
| `--default-max-tokens` | `256` | Used when a request omits `max_tokens` |

## Endpoints

| Method and path | Auth | Purpose |
|---|---|---|
| `GET /health` | never | Liveness: the process is up (200 `{"status":"ok"}`) |
| `GET /ready` | never | Readiness: 200 when the engine is loaded; 503 with `loading`, `error` or `draining` otherwise |
| `GET /v1/models`, `GET /v1/models/{id}` | yes | The single served model |
| `POST /v1/completions` | yes | Text completion, JSON or SSE stream |
| `POST /v1/chat/completions` | yes | Chat completion, JSON or SSE stream |
| `GET /metrics` | yes (when a key is set) | Prometheus text format |

Every response carries an `x-request-id` header. A client-supplied `x-request-id` matching `[A-Za-z0-9._:-]{1,128}` is
used as is; otherwise the server generates one. The same id is the engine request id (used for cancellation), appears
in logs and forms the response `id` (`cmpl-<id>` or `chatcmpl-<id>`).

## Supported subset

### Request parameters

| Parameter | Completions | Chat | Notes |
|---|---|---|---|
| `model` | required | required | Must equal the served model name, else 404 `model_not_found` |
| `prompt` | string or list of strings | | List: one choice per prompt (`index` in order), at most 64; token-id arrays are rejected |
| `messages` | | required | Roles `system`, `developer`, `user`, `assistant`; `content` as a string or a list of `{"type":"text"}` parts; optional `name` |
| `max_tokens` | yes | yes | >= 1 and <= the engine `max_seq_len`; default `--default-max-tokens` |
| `max_completion_tokens` | | yes | Alias of `max_tokens` (set only one) |
| `temperature` | yes | yes | 0 to 2; **default 1.0 as in the OpenAI API**; 0 means greedy |
| `top_p` | yes | yes | (0, 1]; default 1.0 |
| `top_k` | yes | yes | ExpertFlow extension (not an OpenAI parameter); 0 disables |
| `ignore_eos` | yes | yes | Extension (not an OpenAI parameter; vLLM and SGLang accept the same field): keep generating past end-of-sequence tokens until `max_tokens`, for benchmarks with equal output lengths |
| `stop` | yes | yes | String or list of up to 4 non-empty strings; the stop text is not included in the output |
| `seed` | yes | yes | Passed to the engine; with the same seed, prompt and settings, sampling is reproducible on the same engine and hardware |
| `stream` | yes | yes | Server-Sent Events; completions streaming supports a single prompt only |
| `stream_options.include_usage` | yes | yes | Adds a final chunk with `usage` (requires an engine that can count prompt tokens) |
| `user` | accepted | accepted | Not used |

### Rejected parameters

These OpenAI parameters are accepted only at their neutral value (shown); any other value returns 400
`unsupported_parameter` with `param` set to the parameter name.

| Parameter | Accepted value | Endpoint |
|---|---|---|
| `n` | `1` | both |
| `logprobs` | `null` or `false` (so `logprobs: 0` is rejected) | both |
| `top_logprobs` | `null` | both |
| `presence_penalty`, `frequency_penalty` | `0` | both |
| `logit_bias` | `null` or `{}` | both |
| `service_tier` | `null`, `auto`, `default` | both |
| `echo` | `false` | completions |
| `best_of` | `1` | completions |
| `suffix` | `null` or `""` | completions |
| `tools`, `functions` | `null` or `[]` | chat |
| `tool_choice`, `function_call` | `null` or `"none"` | chat |
| `parallel_tool_calls`, `audio`, `prediction`, `reasoning_effort`, `web_search_options` | `null` | chat |
| `response_format` | `null` or `{"type":"text"}` | chat |
| `modalities` | `null` or `["text"]` | chat |
| `store` | `null` or `false` | chat |
| `metadata` | `null` or `{}` | chat |

Also rejected: messages with role `tool` or `function`, messages carrying `tool_calls`, `function_call`, `audio` or
`refusal`, and content parts other than `text` (images, audio, files). Any parameter not listed in either table returns
400 `unknown_parameter`.

### Responses

Non-streaming responses follow the OpenAI shapes (`text_completion`, `chat.completion`) with `choices[].finish_reason`
in `stop` or `length`, `logprobs: null` and a `usage` block. Streaming responses are `text/event-stream`:

```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":...,"model":"...","choices":[{"index":0,"delta":{"role":"assistant","content":""},"logprobs":null,"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"content":"Hello "},"logprobs":null,"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":"length"}]}

data: [DONE]
```

ExpertFlow sends one chunk per generated token (a chunk may have empty text while a multi-byte character is
incomplete). With `include_usage`, every chunk has `"usage": null` and a final chunk with `"choices": []` carries the
usage. If an error happens after streaming has started, the server sends `data: {"error": {...}}` and closes the
stream without `[DONE]`; the official OpenAI client raises an `APIError` for this.

### Errors

All errors use the OpenAI shape `{"error": {"message", "type", "param", "code"}}`.

| HTTP | `code` | When |
|---|---|---|
| 400 | `invalid_value`, `invalid_json`, `invalid_body` | Malformed body or out-of-range value (`param` names the field) |
| 400 | `unsupported_parameter` | Known OpenAI parameter that this server does not implement |
| 400 | `unknown_parameter` | Parameter that is not part of the supported or rejected sets |
| 401 | `invalid_api_key` | Missing or wrong bearer token |
| 404 | `model_not_found`, `not_found` | Wrong model name or path |
| 413 | `body_too_large` | Request body above `max_body_bytes` (8 MiB) |
| 429 | `queue_full` | All slots busy and the wait queue is full; carries `Retry-After` |
| 500 | `engine_error` | The engine raised; details are in the server log under the request id |
| 503 | `engine_not_ready`, `engine_load_failed`, `shutting_down`, `cancelled` | Engine loading, failed, draining, or the request was cancelled by the server |
| 504 | `request_timeout` | The request exceeded `--request-timeout` (the engine request is cancelled) |

## Examples

### curl

```bash
curl -s http://127.0.0.1:8000/v1/models

curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "expertflow/fake-echo",
  "messages": [{"role": "user", "content": "Explain expert parallelism briefly."}],
  "max_tokens": 64, "temperature": 0}'

# streaming (-N disables curl buffering)
curl -sN http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -H 'x-request-id: demo-1' -d '{"model": "expertflow/fake-echo", "prompt": "Once upon a time",
  "max_tokens": 16, "stream": true, "stream_options": {"include_usage": true}}'

# with authentication
curl -s http://server:8000/v1/models -H "Authorization: Bearer $EXPERTFLOW_API_KEY"

# metrics
curl -s http://127.0.0.1:8000/metrics | grep expertflow_time_to_first_token
```

### OpenAI Python client

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused-on-loopback")
r = client.chat.completions.create(model="expertflow/fake-echo",
                                   messages=[{"role": "user", "content": "Hello"}], max_tokens=32, temperature=0)
print(r.choices[0].message.content, r.usage)

for chunk in client.chat.completions.create(model="expertflow/fake-echo", stream=True, max_tokens=32,
                                            messages=[{"role": "user", "content": "Hello"}]):
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

A runnable version is in `examples/openai_client.py`.

### Plain Python (httpx)

```python
import httpx, json

with httpx.stream("POST", "http://127.0.0.1:8000/v1/completions",
                  json={"model": "expertflow/fake-echo", "prompt": "Hi", "max_tokens": 8, "stream": True}) as r:
    for line in r.iter_lines():
        if line.startswith("data: ") and line != "data: [DONE]":
            print(json.loads(line[6:])["choices"][0]["text"], end="")
```

## Execution model

The engine API is synchronous. The server keeps the asyncio event loop free by running every engine call on a
dedicated pool of `--max-concurrency` threads:

* **Admission and backpressure.** A request first takes one of `--max-concurrency` slots. If none is free it waits in a
  FIFO queue of at most `--max-queue` entries; beyond that it is rejected immediately with 429 and `Retry-After`. A
  slot is released only when the engine call actually ends, so timed-out or disconnected requests cannot push the
  engine past its concurrency limit.
* **Streaming.** A worker thread iterates `engine.stream(...)` and hands each `TokenEvent` to the event loop with
  `call_soon_threadsafe`. The first token is awaited before the HTTP response starts, so failures and timeouts before
  the first token produce a normal HTTP error status.
* **Cancellation.** On client disconnect (streaming or not), request timeout, a stop-sequence match or shutdown, the
  server calls `engine.cancel(request_id)` and stops reading the iterator.
* **Stop sequences** are applied by the server as well as passed to the engine, with hold-back of partial matches in
  streams, so output never contains the stop text even if the engine ignores `stop`.
* **Batch prompts** (`prompt` as a list) go to `engine.generate(list, config)` in one slot so the engine can batch
  them. Such requests cannot be cancelled mid-flight; a timeout returns 504 but the slot stays busy until the engine
  returns.
* **Graceful shutdown.** On SIGINT or SIGTERM the server stops accepting connections, waits up to `--drain-timeout`
  seconds for in-flight requests, cancels the remainder, then calls `engine.close()`.

Optional engine methods used when present (not part of `EngineProtocol`): `count_tokens(text)` for prompt usage and
cancellable non-streaming requests, `apply_chat_template(messages)` (or `engine.tokenizer.apply_chat_template`) for chat
streaming, `generate(..., request_id=...)`, and the attribute `thread_safe`. Without a chat template, chat requests
fall back to `engine.chat(...)` and chat streaming returns 400.

## Metrics

`GET /metrics` returns Prometheus text format (using `prometheus_client` when installed, otherwise a built-in
exporter with the same names).

| Metric | Type | Labels |
|---|---|---|
| `expertflow_requests_total` | counter | `endpoint`, `status` |
| `expertflow_request_errors_total` | counter | `endpoint`, `code` |
| `expertflow_requests_in_flight` | gauge | |
| `expertflow_queue_depth` | gauge | |
| `expertflow_time_to_first_token_seconds` | histogram | |
| `expertflow_inter_token_latency_seconds` | histogram | |
| `expertflow_e2e_latency_seconds` | histogram | `endpoint` |
| `expertflow_queue_wait_seconds` | histogram | |
| `expertflow_prompt_tokens_total`, `expertflow_completion_tokens_total` | counter | |
| `expertflow_generation_tokens_per_second` | gauge (30 s window) | |
| `expertflow_engine_requests_completed`, `_tokens_per_second`, `_mean_ttft_seconds`, `_mean_itl_seconds`, `_world_size` | gauge | |
| `expertflow_engine_moe_imbalance_mean` | gauge | mean over layer steps of max/mean rank load |
| `expertflow_engine_gpu_memory_bytes` | gauge | |
| `expertflow_engine_info` | gauge (always 1) | `model`, `dispatch`, `placement` |

Engine gauges come from `engine.stats()` at scrape time. A value the engine does not report is exported as `NaN`, never
as 0. TTFT and E2E are measured from the moment the request reached the server, so they include queueing.

## Security notes

* The server binds `127.0.0.1` by default. Binding any other address requires an API key (`--api-key-file`,
  `EXPERTFLOW_API_KEY` or `--api-key`) unless `--insecure-no-auth` is passed explicitly; the server refuses to start
  otherwise.
* Keys are compared in constant time. `/health` and `/ready` never require a key; `/metrics` does when a key is set.
* There is no TLS. For access across machines put the server behind a TLS-terminating reverse proxy or use an SSH
  tunnel (`ssh -L 8000:127.0.0.1:8000 host`).
* Rate limiting is coarse (a global queue) and there is no per-user quota. Request bodies above 8 MiB are rejected
  with 413 (`ServerSettings.max_body_bytes`). Prompt contents are not logged.
* `--trust-remote-code` executes code from the model repository; use it only for repositories you trust.

## Limitations

* One model per server; `n > 1`, log probabilities, tool calling, structured outputs, images and audio are not
  supported.
* Concurrency inside the engine (continuous batching) is the engine's responsibility; with the default
  `--max-concurrency 1` requests are served one at a time.
* Chunk boundaries follow engine tokens; ITL measured by clients therefore equals per-token latency for ExpertFlow but
  may not for other servers.
