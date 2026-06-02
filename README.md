# vllm_Gateway

An OpenAI-compatible API gateway and lifecycle manager for running multiple local vLLM models behind one stable API endpoint.

This project is designed for a Linux server or Linux machine where GPU memory is limited and only one large vLLM backend should run at a time. It can also be tested on Windows through WSL 2, but Linux is the recommended production environment.

Callers interact with a single OpenAI-compatible endpoint and specify a `model` name. The gateway handles loading the correct model, waiting during model switches, forwarding requests, and unloading idle backends to reclaim VRAM.

## Why This Proxy Exists

vLLM is very good at serving a model once the `vllm serve` process is already running. However, in a multi-model local deployment, a few operational problems appear:

- vLLM does not automatically start a backend process when the first request arrives.
- vLLM does not automatically switch between different model processes based on the requested `model` name.
- Running multiple large models at the same time can exceed available VRAM.
- Clients such as Open WebUI or OpenAI SDK users should not need to know which backend port each model uses.
- When the server is idle, keeping a large model loaded wastes GPU memory.
- During model switching, requests need to wait safely instead of failing randomly.

This gateway adds a lightweight management layer in front of vLLM. It keeps the client interface simple while handling backend process lifecycle, model switching, request queuing, and idle cleanup.

## The Problem

The Linux server has two GPUs with limited usable VRAM. Running several models simultaneously may not be possible. At the same time, applications may need access to models with different capabilities on demand:

- A fast 8B model for low-latency tasks
- A stronger 32B model for complex reasoning
- A medical-specialized 4B model for clinical NLP
- And so on based on future expansion...

In private or on-premises environments, data may need to stay inside the local server. Cloud inference is not always an option.

The gateway solves this by acting as a transparent proxy: any OpenAI-compatible client connects to one endpoint, and the gateway ensures the correct vLLM backend is running before forwarding the request.

## Benefits of This Manager

**Single stable endpoint**

Clients always call the same gateway URL, for example:

```text
http://<server-ip>:8000/v1
```

They do not need to know whether a model is running on port `9002`, `9003`, or `9004`.

**Lazy model startup**

The gateway starts a vLLM subprocess only when a request for that model arrives. This avoids manually starting every backend in advance.

**Automatic model switching**

If a different model is requested, the manager can stop the current vLLM process, free GPU memory, start the requested model, and wait until it is ready.

**VRAM-aware operation**

Only one active vLLM backend is kept running at a time. This makes it easier to host multiple large models on limited GPU memory.

**In-flight-aware model switching**

The manager tracks active requests before switching models. If a long task or streaming response is still running, the switch request waits until the current backend becomes idle instead of interrupting the active generation.

**Idle unload**

If the gateway has not served requests for a configured period, the active vLLM process is stopped and VRAM is reclaimed.

**OpenAI-compatible API**

The gateway exposes familiar endpoints such as `/v1/models` and `/v1/chat/completions`, so tools like Open WebUI, curl, and the OpenAI SDK can connect with minimal changes.

**Streaming support**

Streaming responses are passed through from vLLM to the client, so chat UIs can still receive tokens progressively.

**Page-cache warmup**

Before starting vLLM, the manager can read model weight files into the Linux page cache. This can reduce load time during repeated model switches.

## In-Flight-Aware Model Switching

The gateway includes an in-flight-aware model switching mechanism to make large tasks safer.

When a request is being served, the gateway marks it as in flight. If another request arrives for the same active model, it can continue using the current backend. If a request arrives for a different model, the manager waits until the current in-flight requests complete before stopping the active vLLM process and starting the new one.

This is useful because model loading and unloading can affect GPU memory. Without this coordination, a model switch could interrupt a long-running response or streaming generation. With in-flight-aware switching, active generations are allowed to finish, then the model switch happens cleanly.

The waiting request is bounded by `QUEUE_WAIT_TIMEOUT`, so it will not wait forever if the current backend stays busy.

## Architecture

```text
Client (OpenAI SDK / curl / Open WebUI)
         │
         ▼
  FastAPI Gateway (:8000)
   /v1/chat/completions
         │
         ▼
   VLLMManager
   ┌──────────────────────────────────────┐
   │  acquire_backend(model_id)           │
   │  • wait if requests are in flight    │
   │  • stop current process to free VRAM │
   │  • prefetch weights to page cache    │
   │  • start new vllm serve subprocess   │
   │  • poll /v1/models until ready       │
   └──────────────────────────────────────┘
         │
         ▼
  vLLM subprocess (:9002 / :9003 / :9004)
```

## Models

Model weight paths and GPU assignments are configured in `config.py` under `REGISTRY`.

Example registry layout:

| Model ID | Description | GPUs | Port |
|---|---|---|---|
| `qwen3-8b` | Fast general-purpose model | `0` or `0,1` | `9002` |
| `qwen3-32b` | Strong reasoning model | `0,1` | `9003` |
| `medgemma-1.5-4b-it` | Medical-specialized model | `0` | `9004` |

For WSL testing, use `tp=1` and `gpu_ids="0"` unless multiple GPUs are confirmed to work correctly inside WSL.

## Key Design Decisions

**In-flight-aware model switching with `asyncio.Condition`**

Large requests, especially long-context or streaming tasks, can take time to finish. The manager tracks active requests with an in-flight counter. When a new request needs a different model or different model parameters, the manager waits until the current in-flight requests finish before unloading the active vLLM process.

This avoids interrupting an active generation during a model switch. It is not a full job queue for every request; requests for the currently active model can still be forwarded directly to vLLM. The waiting logic mainly protects model switching when another request is already running.

**Page-cache warmup**

Before starting a vLLM process, the manager reads all `.safetensors` weight files into the Linux page cache. This can reduce GPU load time on repeated model switches because the OS may serve weights from RAM instead of disk.

**Idle TTL sweeper**

A background task checks whether the active model has been idle for longer than `IDLE_TTL`. If so, the active vLLM process is stopped and VRAM is reclaimed. The next request will trigger a cold start.

**Streaming pass-through**

Streaming responses with `"stream": true` are piped directly from vLLM to the client using async HTTP streaming.

## Installation

Requires Python 3.10+ and a working `vllm` installation on the server.

```bash
pip install -r requirements.txt
```

Copy the example environment file and adjust for your deployment:

```bash
cp .env.example .env
```

## WSL Testing Notes

This project is intended to run on a Linux server. If testing on Windows through WSL 2, keep the project and virtual environment inside the WSL Linux filesystem, not under `/mnt/c` or `/mnt/e`.

For some WSL setups, newer vLLM versions may fail with CUDA/UVA-related errors. A practical workaround is to use vLLM `0.10.2` with the older V0 engine:

```bash
uv venv .venv --python 3.11 --seed
source .venv/bin/activate

export UV_LINK_MODE=copy
uv pip install --no-cache "vllm==0.10.2" --torch-backend=auto
uv pip install --reinstall "transformers==4.56.1" "tokenizers>=0.22,<0.23"
```

Then configure the model for single-GPU WSL testing:

```python
tp = 1
gpu_ids = "0"
env_prefix = "VLLM_USE_V1=0 "
```

If needed, include `--enforce-eager` in the vLLM command built by the manager.

## Configuration

| Variable | Default | Description |
|---|---|---|
| `BACKEND_HOST` | `127.0.0.1` | Host where vLLM subprocesses bind |
| `GATEWAY_PORT` | `8000` | Port the gateway listens on |
| `QUEUE_WAIT_TIMEOUT` | `300` | Seconds a queued request waits for a model switch |
| `IDLE_TTL` | `600` | Seconds of inactivity before the active model is unloaded |
| `STARTUP_TIMEOUT` | `240` | Seconds to wait for a vLLM process to become ready |

## Running

Start only the gateway:

```bash
uvicorn gateway:app --host 0.0.0.0 --port 8000
```

The vLLM backend does not need to be started manually. The first `/v1/chat/completions` request will trigger the manager to start the required vLLM process (If vLLM is installed).

## Open WebUI

The gateway is compatible with Open WebUI as an OpenAI-compatible backend.

In Open WebUI → **Settings → Connections → OpenAI API**, add a new connection:

| Field | Value |
|---|---|
| API Base URL | `http://<server-ip>:8000/v1` |
| API Key | Any non-empty string, such as `local` |

All models registered in `config.py` will appear through the gateway model list. Streaming chat is supported.

## API

The gateway exposes a standard OpenAI-compatible interface.

**List available models**

```http
GET /v1/models
```

**Chat completions**

```http
POST /v1/chat/completions
Content-Type: application/json
```

Example:

```json
{
  "model": "qwen3-8b",
  "messages": [
    {
      "role": "user",
      "content": "Summarize this clinical note."
    }
  ],
  "stream": false
}
```

Set `"stream": true` for streaming responses.

**Status**

```http
GET /status
```

Returns the currently active model, in-flight request count, last-used timestamp, vLLM process PID, and prefetch status.

**Health check**

```http
GET /health
```

## Testing

```bash
pytest
```

## Project Structure

```text
gateway.py          FastAPI app and route handlers
vllm_manager.py     Model lifecycle manager: load, switch, unload, queue
config.py           Settings and model registry
logger.py           Named loggers and access log middleware
tests/              Unit and integration tests
docs/               Design specs and implementation plans
```
