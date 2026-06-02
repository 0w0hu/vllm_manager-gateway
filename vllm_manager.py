from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import httpx

from config import ModelTemplate, settings
from logger import scheduler_log


class VLLMManager:
    """
    One vLLM process at a time.
    - Lazy-load: start only when requested.
    - Switch: stop current (free VRAM), then start the new model.
    - Queue: if a switch is needed while requests are in-flight, wait until idle.
    - Page-cache warmup: read *.safetensors into Linux page cache before GPU load.
    """

    def __init__(self, templates: Dict[str, ModelTemplate], host: str = "127.0.0.1"):
        self.templates = templates
        self.host = host

        self._cond = asyncio.Condition()

        self.active_model: Optional[str] = None
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._active_params: Optional[Tuple[str, int]] = None

        self._in_flight: int = 0
        self._last_used: float = 0.0

        self._prefetched: Dict[str, float] = {}
        self._prefetch_tasks: Dict[str, asyncio.Task] = {}

    def backend_base(self, model_id: str) -> str:
        t = self.templates[model_id]
        return f"http://{self.host}:{t.port}"

    async def start_background_sweeper(self) -> None:
        asyncio.create_task(self._idle_sweeper_loop())

    async def acquire_backend(self, model_id: str, max_model_len: Optional[int]) -> str:
        if model_id not in self.templates:
            raise ValueError(f"Unknown model_id: {model_id}")

        t = self.templates[model_id]
        want_len = max_model_len or t.default_max_model_len

        if t.enable_page_cache:
            await self.prefetch_model(model_id)

        async with self._cond:
            deadline = time.time() + settings.queue_wait_timeout
            while self._in_flight > 0 and self._active_params != (model_id, want_len):
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise RuntimeError(
                        f"Timed out after {settings.queue_wait_timeout}s waiting for backend to become available"
                    )
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=remaining)
                except asyncio.TimeoutError:
                    raise RuntimeError(
                        f"Timed out after {settings.queue_wait_timeout}s waiting for backend to become available"
                    )

            if self._active_params != (model_id, want_len):
                if self._active_params is not None:
                    scheduler_log.info(
                        "model_switch from=%s to=%s", self.active_model, model_id
                    )
                    await self._stop_locked()
                await self._start_locked(model_id=model_id, max_model_len=want_len)
                await self._wait_ready_locked(model_id=model_id)

            self._last_used = time.time()
            self.active_model = model_id
            return self.backend_base(model_id)

    async def mark_in_flight(self, delta: int) -> None:
        async with self._cond:
            self._in_flight = max(0, self._in_flight + delta)
            if delta > 0:
                self._last_used = time.time()
            if self._in_flight == 0:
                self._cond.notify_all()

    def status(self) -> dict:
        return {
            "active_model": self.active_model,
            "active_params": self._active_params,
            "in_flight": self._in_flight,
            "last_used": self._last_used,
            "pid": None if self._proc is None else self._proc.pid,
            "prefetched": dict(self._prefetched),
        }

    # ---------------- page cache ----------------

    async def prefetch_model(self, model_id: str) -> None:
        t = self.templates[model_id]
        if not t.enable_page_cache:
            return
        last = self._prefetched.get(model_id, 0.0)
        if last and (time.time() - last) < 6 * 3600:
            return
        task = self._prefetch_tasks.get(model_id)
        if task and not task.done():
            await task
            return

        async def _run():
            try:
                files = self._collect_weight_files(t.hf_name)
                if not files:
                    scheduler_log.warning(
                        "prefetch skipped for %s (no weight files at %s)", model_id, t.hf_name
                    )
                    return
                scheduler_log.info("prefetch start: %s (%d files)", model_id, len(files))
                await asyncio.to_thread(self._read_files_to_page_cache, files)
                self._prefetched[model_id] = time.time()
                scheduler_log.info("prefetch done: %s", model_id)
            finally:
                self._prefetch_tasks.pop(model_id, None)

        task = asyncio.create_task(_run())
        self._prefetch_tasks[model_id] = task
        await task

    @staticmethod
    def _collect_weight_files(hf_name_or_path: str) -> List[Path]:
        p = Path(hf_name_or_path)
        if not p.exists():
            return []
        if p.is_file():
            return [p.resolve()]
        exts = (".safetensors", ".bin", ".pt", ".pth")
        files: List[Path] = []
        for ext in exts:
            files.extend(sorted(p.glob(f"*{ext}")))
        for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            idx = p / name
            if idx.exists():
                files.insert(0, idx)
        seen: set = set()
        uniq = []
        for f in files:
            rp = f.resolve()
            if rp not in seen:
                seen.add(rp)
                uniq.append(rp)
        return uniq

    @staticmethod
    def _read_files_to_page_cache(files: List[Path], chunk_mb: int = 16) -> None:
        buf = bytearray(chunk_mb * 1024 * 1024)
        mv = memoryview(buf)
        for fpath in files:
            try:
                with open(fpath, "rb") as f:
                    while True:
                        n = f.readinto(mv)
                        if not n:
                            break
            except (PermissionError, FileNotFoundError):
                continue

    # ---------------- internals ----------------

    def _build_command(self, t: ModelTemplate, max_model_len: int) -> list:
        vllm_cmd = (
            f"CUDA_VISIBLE_DEVICES={t.gpu_ids} "
            f"vllm serve {t.hf_name} "
            f"--served-model-name {t.model_id} "
            f"--host {self.host} --port {t.port} "
            f"--tensor-parallel-size {t.tp} "
            f"--max-model-len {max_model_len} "
            f"--gpu-memory-utilization {t.gpu_mem_util}"
        )
        full = t.env_prefix + vllm_cmd
        return ["bash", "-lc", full]

    async def _start_locked(self, model_id: str, max_model_len: int) -> None:
        t = self.templates[model_id]
        cmd = self._build_command(t, max_model_len)
        scheduler_log.info("vllm_start cmd=%s", cmd)
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        asyncio.create_task(self._drain_stream(self._proc.stdout, model_id, "stdout"))
        asyncio.create_task(self._drain_stream(self._proc.stderr, model_id, "stderr"))
        self._active_params = (model_id, max_model_len)
        self.active_model = model_id
        self._last_used = time.time()

    @staticmethod
    async def _drain_stream(stream, model_id: str, name: str) -> None:
        if stream is None:
            return
        async for line in stream:
            scheduler_log.info("vllm[%s][%s] %s", model_id, name, line.decode(errors="replace").rstrip())

    async def _stop_locked(self) -> None:
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=20)
            except asyncio.TimeoutError:
                self._proc.kill()
                await self._proc.wait()
        self._proc = None
        self._active_params = None
        self.active_model = None
        self._last_used = 0.0

    async def _wait_ready_locked(self, model_id: str) -> None:
        start = time.time()
        url = f"{self.backend_base(model_id)}/v1/models"
        deadline = start + settings.startup_timeout

        async with httpx.AsyncClient(timeout=5) as client:
            while time.time() < deadline:
                try:
                    r = await client.get(url)
                    if r.status_code == 200:
                        scheduler_log.info(
                            "model_ready model=%s startup_s=%.1f",
                            model_id,
                            time.time() - start,
                        )
                        return
                except Exception:
                    pass
                await asyncio.sleep(1)

        await self._stop_locked()
        raise RuntimeError(f"Model '{model_id}' did not become ready in time.")

    async def _idle_sweeper_loop(self, interval_seconds: int = 5) -> None:
        while True:
            await asyncio.sleep(interval_seconds)
            async with self._cond:
                if self._active_params is None:
                    continue
                if self._in_flight > 0:
                    continue
                if self._last_used > 0 and (time.time() - self._last_used) > settings.idle_ttl:
                    scheduler_log.info(
                        "model_unload model=%s reason=idle_ttl", self.active_model
                    )
                    await self._stop_locked()
