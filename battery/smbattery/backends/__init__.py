from ..config import ModelConfig
from .base import Backend, NextTokenScores, normalize


def make_backend(cfg: ModelConfig) -> Backend:
    if cfg.backend == "hf":
        from .hf import HFBackend
        return HFBackend(cfg)
    if cfg.backend == "api":
        from .api import APIBackend
        return APIBackend(cfg)
    if cfg.backend == "vllm":
        from .vllm_backend import VLLMBackend
        return VLLMBackend(cfg)
    if cfg.backend == "ndif":
        from .ndif_backend import NDIFBackend
        return NDIFBackend(cfg)
    raise ValueError(f"unknown backend {cfg.backend}")
