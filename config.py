from __future__ import annotations
from pathlib import Path

from dataclasses import dataclass
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ModelTemplate:
    model_id: str
    hf_name: str
    port: int
    tp: int = 2
    gpu_ids: str = "0,1"
    gpu_mem_util: float = 0.80
    default_max_model_len: int = 8192
    enable_page_cache: bool = True
    env_prefix: str = ""


class Settings(BaseSettings):
    backend_host: str = "127.0.0.1"
    gateway_port: int = 8000
    queue_wait_timeout: int = 300
    idle_ttl: int = 600
    startup_timeout: int = 240

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()

REGISTRY: dict[str, ModelTemplate] = {
    "qwen3-8b": ModelTemplate(
        model_id="qwen3-8b",
        hf_name=str(BASE_DIR / "model" / "Qwen3-8B"),
        port=9002,
        tp=2,
        gpu_ids="0,1",
    ),
    "qwen3-32b": ModelTemplate(
        model_id="qwen3-32b",
        hf_name="/home/whuayu/model/Qwen3-32B-FP8",
        port=9003,
        tp=2,
        gpu_ids="0,1",
    ),
    "medgemma-1.5-4b-it": ModelTemplate(
        model_id="medgemma-1.5-4b-it",
        hf_name="/home/whuayu/model/medgemma-1.5-4b-it",
        port=9004,
        tp=1,
        gpu_ids="0",
    ),
}
