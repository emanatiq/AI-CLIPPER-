"""Defaults < config.yaml < CLI flags."""
from __future__ import annotations
from pathlib import Path

DEFAULTS = {
    "device": "auto",        # auto | cpu | cuda
    "model": None,           # tiny|base|small|medium|large-v3 ; None -> base on CPU, small on CUDA
    "llm": "gemini",         # gemini | groq | ollama
    "method": "llm",         # llm | heuristic
    "reframe": "face",       # face | center
    "captions": "highlight", # highlight | plain | none
    "n": 5,
    "min_len": 30,
    "max_len": 60,
    "language": "auto",      # auto | en | ur | ...
    "output_dir": "output",
    "cache_dir": ".cache",
    "font": "Arial",
    "chunk_sec": 420,
    "overlap_sec": 30,
    "sleep_between_calls": 4.0,
    "max_cpu_minutes": 10,   # upload cap used by the Gradio UI on CPU
}


def load_config(path: str | None = None, overrides: dict | None = None) -> dict:
    cfg = dict(DEFAULTS)
    p = Path(path or "config.yaml")
    if p.exists():
        import yaml
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        cfg.update({k: v for k, v in data.items() if v is not None})
    cfg.update({k: v for k, v in (overrides or {}).items() if v is not None})
    return cfg

def load_env(path=".env"):
    import os
    from pathlib import Path
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if v.strip():
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
