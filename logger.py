from __future__ import annotations

import logging
import time

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request


scheduler_log = logging.getLogger("scheduler")
gateway_log = logging.getLogger("gateway")


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


class AccessLogMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        ms = (time.perf_counter() - start) * 1000
        model = getattr(request.state, "model", "-")
        gateway_log.info(
            "request model=%s latency_ms=%.0f status=%d",
            model,
            ms,
            response.status_code,
        )
        return response
