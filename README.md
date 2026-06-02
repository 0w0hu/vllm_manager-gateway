# vllm_Gateway

An OpenAI-compatible API gateway that multiplexes multiple large language models over a single shared GPU pair. Built for the PKU Shougang Hospital server, where VRAM is limited and only one vLLM process can run at a time.

Callers interact with a single endpoint and specify a `model` name — the gateway handles loading the right model, queuing requests during switches, and reclaiming VRAM when the server goes idle.

## The Problem

The hospital server has two GPUs with ~40 GB of usable VRAM. Running three models simultaneously is not possible. At the same time, clinical applications require access to models with different capabilities on demand:

- A fast 8B model for low-latency tasks
- A strong 32B model for complex reasoning
- A medical-specialized 4B model for clinical NLP

All patient data must remain on-premises — cloud inference is not an option.

The gateway solves this by acting as a transparent proxy: any OpenAI-compatible client connects to a single endpoint, and the gateway ensures the correct vLLM backend is running before forwarding the request.

## Architecture

```
Client (OpenAI SDK / curl)
         │
         ▼
  FastAPI Gateway (:8000)
   /v1/chat/completions
         │
         ▼
   VLLMManager
   ┌──────────────────────────────────────┐
   │  acquire_backend(model_id)           │
   │  • queue if a switch is in progress  │
   │  • stop current process (free VRAM)  │
   │  • prefetch weights to page cache    │
   │  • start new vllm serve subprocess   │
   │  • poll /v1/models until ready       │
   └──────────────────────────────────────┘
         │
         ▼
  vLLM subprocess (:9002 / :9003 / :9004)
```

## Models

| Model ID | Description | GPUs | Port |
|---|---|---|---|
| `qwen3-8b` | Fast general-purpose model | 0,1 (TP=2) | 9002 |
| `qwen3-32b` | Strong reasoning model (FP8) | 0,1 (TP=2) | 9003 |
| `medgemma-1.5-4b-it` | Medical-specialized model | 0 (TP=1) | 9004 |

## Key Design Decisions

**Request queuing with `asyncio.Condition`**
When a request arrives for a different model while requests are in-flight, it waits on a condition variable rather than failing. Once all in-flight requests complete, the switch proceeds. No requests are dropped.

**Page-cache warmup**
Before starting a vLLM process, the manager reads all `.safetensors` weight files into the Linux page cache. This reduces the GPU load time on repeated model switches because the OS can serve weights from RAM instead of NVMe.

**Idle TTL sweeper**
A background task polls every 5 seconds. If no requests have been served for `IDLE_TTL` seconds (default: 10 minutes), the active vLLM process is killed and VRAM is reclaimed. The next request will trigger a cold start.

**Streaming pass-through**
Streaming responses (`"stream": true`) are piped directly from vLLM to the client using `httpx` async streaming — no buffering, low overhead.

## Installation

Requires Python 3.10+ and a working `vllm` installation on the server.

```bash
pip install -r requirements.txt
```

Copy the example environment file and adjust for your deployment:

```bash
cp .env.example .env
```

## Configuration

| Variable | Default | Description |
|---|---|---|
| `BACKEND_HOST` | `127.0.0.1` | Host where vLLM subprocesses bind |
| `GATEWAY_PORT` | `8000` | Port the gateway listens on |
| `QUEUE_WAIT_TIMEOUT` | `300` | Seconds a queued request waits for a model switch |
| `IDLE_TTL` | `600` | Seconds of inactivity before the active model is unloaded |
| `STARTUP_TIMEOUT` | `240` | Seconds to wait for a vLLM process to become ready |

Model weight paths and GPU assignments are configured in `config.py` under `REGISTRY`.

## Running

```bash
uvicorn gateway:app --host 0.0.0.0 --port 8000
```

## Open WebUI

The gateway is compatible with [Open WebUI](https://github.com/open-webui/open-webui) out of the box.

In Open WebUI → **Settings → Connections → OpenAI API**, add a new connection:

| Field | Value |
|---|---|
| API Base URL | `http://<server-ip>:8000/v1` |
| API Key | any non-empty string (e.g. `local`) |

All models registered in `config.py` will appear in the Open WebUI model picker. Streaming chat is fully supported.

## API

The gateway exposes a standard OpenAI-compatible interface.

**List available models**
```
GET /v1/models
```

**Chat completions**
```
POST /v1/chat/completions
Content-Type: application/json

{
  "model": "qwen3-32b",
  "messages": [{"role": "user", "content": "Summarize this clinical note..."}],
  "stream": false
}
```

Streaming is supported — set `"stream": true` for SSE responses.

**Status**
```
GET /status
```
Returns the currently active model, in-flight request count, last-used timestamp, and vLLM process PID.

**Health check**
```
GET /health
```

## Testing

```bash
pytest
```

## Project Structure

```
gateway.py          FastAPI app and route handlers
vllm_manager.py     Model lifecycle manager (load, switch, unload, queue)
config.py           Settings and model registry
logger.py           Named loggers and access log middleware
tests/              Unit and integration tests
docs/               Design specs and implementation plans
```
