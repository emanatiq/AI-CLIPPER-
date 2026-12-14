from __future__ import annotations
import hashlib
import json
from pathlib import Path
from .models import Word


def file_hash(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()[:16]


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
    except Exception:
        pass
    return "cpu"


def default_model(device: str) -> str:
    return "small" if device == "cuda" else "base"


def transcribe(path: str, model_size: str, device: str, language: str = "auto",
               cache_dir: str = ".cache", progress=None) -> list[Word]:
    """Word-level transcript. Cached on disk by file hash + model + language."""
    cache = Path(cache_dir) / "transcripts"
    cache.mkdir(parents=True, exist_ok=True)
    key = f"{file_hash(path)}_{model_size}_{language}.json"
    cache_file = cache / key
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return [Word(**w) for w in data]

    from faster_whisper import WhisperModel
    compute = "float16" if device == "cuda" else "int8"
    model = WhisperModel(model_size, device=device, compute_type=compute)
    segments, info = model.transcribe(
        path,
        beam_size=1,
        vad_filter=True,
        word_timestamps=True,
        language=None if language == "auto" else language,
    )
    words: list[Word] = []
    total = max(info.duration, 1e-6)
    for seg in segments:
        for w in seg.words or []:
            words.append(Word(float(w.start), float(w.end), w.word.strip()))
        if progress:
            progress(min(seg.end / total, 1.0), "Transcribing")
    cache_file.write_text(json.dumps([w.__dict__ for w in words], ensure_ascii=False), encoding="utf-8")
    return words
