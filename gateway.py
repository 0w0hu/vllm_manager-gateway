from __future__ import annotations

from contextlib import asynccontextmanager
import time

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from config import REGISTRY, settings
from logger import AccessLogMiddleware, gateway_log, setup_logging
from vllm_manager import VLLMManager


HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "content-length",
}


def _filter_headers(headers: httpx.Headers) -> dict:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP}


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    await manager.start_background_sweeper()
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(AccessLogMiddleware)

manager = VLLMManager(REGISTRY, host=settings.backend_host)


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/status")
async def status():
    return manager.status()


@app.get("/v1/models")
async def list_models():
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {"id": mid, "object": "model", "created": now, "owned_by": "local"}
            for mid in REGISTRY
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: Request):
    body = await req.json()
    model = body.get("model")

    if model not in REGISTRY:
        raise HTTPException(400, f"Unknown model: {model}")

    req.state.model = model
    max_model_len = body.pop("max_model_len", None)

    try:
        backend = await manager.acquire_backend(model, max_model_len=max_model_len)
    except RuntimeError as e:
        gateway_log.error("backend_error model=%s detail=%s", model, str(e))
        raise HTTPException(503, str(e))

    url = f"{backend}/v1/chat/completions"
    stream = bool(body.get("stream", False))

    if stream:
        await manager.mark_in_flight(+1)

        async def gen():
            try:
                async with httpx.AsyncClient(timeout=None) as client:
                    async with client.stream("POST", url, json=body) as r:
                        if r.status_code >= 400:
                            err = await r.aread()
                            raise HTTPException(r.status_code, err.decode(errors="ignore"))
                        async for chunk in r.aiter_raw():
                            yield chunk
            finally:
                await manager.mark_in_flight(-1)

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    await manager.mark_in_flight(+1)
    try:
        async with httpx.AsyncClient(timeout=None) as client:
            r = await client.post(url, json=body)
        return Response(
            content=r.content,
            status_code=r.status_code,
            media_type=r.headers.get("content-type", "application/json"),
            headers=_filter_headers(r.headers),
        )
    finally:
        await manager.mark_in_flight(-1)
