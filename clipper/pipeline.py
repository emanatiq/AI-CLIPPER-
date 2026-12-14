from __future__ import annotations
import json
import time
from contextlib import contextmanager
from pathlib import Path

from .captions import build_ass
from .cut import render_clip
from .download import download, is_url
from .highlights import build_sentences, select_llm
from .heuristic import select_heuristic
from .llm import make_provider
from .models import Clip, Sentence, Word
from .reframe import crop_box, face_center_x, probe
from .transcribe import default_model, resolve_device, transcribe


@contextmanager
def timed(timings: dict, name: str):
    t = time.time()
    yield
    timings[name] = round(time.time() - t, 2)


def _noop(frac, msg):
    pass


def select_clips(video: str, cfg: dict, method: str | None = None, progress=None, timings: dict | None = None
                 ) -> tuple[list[Clip], list[Sentence], list[Word], str]:
    """Transcribe (cached) and pick highlights. No rendering, so the eval can call it cheaply."""
    progress = progress or _noop
    timings = timings if timings is not None else {}
    method = method or cfg["method"]
    device = resolve_device(cfg["device"])
    model = cfg["model"] or default_model(device)

    with timed(timings, "transcribe"):
        words = transcribe(video, model, device, cfg["language"], cfg["cache_dir"],
                           progress=lambda f, m: progress(0.05 + 0.45 * f, m))
    sentences = build_sentences(words)
    if not sentences:
        raise RuntimeError("No speech found in this video.")

    with timed(timings, f"highlights_{method}"):
        if method == "llm":
            provider = make_provider(cfg["llm"], cfg["cache_dir"])
            clips = select_llm(sentences, provider, cfg["n"], cfg["min_len"], cfg["max_len"],
                               cfg["chunk_sec"], cfg["overlap_sec"], cfg["sleep_between_calls"],
                               progress=lambda f, m: progress(0.5 + 0.2 * f, m))
        elif method == "heuristic":
            clips = select_heuristic(video, sentences, cfg["n"], cfg["min_len"], cfg["max_len"])
        else:
            raise ValueError(f"Unknown method '{method}'")
    return clips, sentences, words, device


def run(video: str, cfg: dict, progress=None) -> dict:
    progress = progress or _noop
    timings: dict = {}
    if is_url(video):
        progress(0.01, "Downloading")
        with timed(timings, "download"):
            video = download(video, str(Path(cfg["cache_dir"]) / "downloads"))

    clips, _, words, device = select_clips(video, cfg, progress=progress, timings=timings)
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    iw, ih, _ = probe(video)

    results = []
    with timed(timings, "render"):
        for i, clip in enumerate(clips, 1):
            progress(0.7 + 0.3 * (i - 1) / max(len(clips), 1), f"Rendering clip {i}/{len(clips)}")
            cx = None
            if cfg["reframe"] == "face":
                cx = face_center_x(video, clip.start, clip.end, iw)
            box = crop_box(iw, ih, cx)
            ass = None
            if cfg["captions"] != "none":
                ass = out_dir / f"clip_{i:02d}.ass"
                ass.write_text(build_ass(words, clip.start, clip.end, cfg["captions"], cfg["font"]), encoding="utf-8")
            out = out_dir / f"clip_{i:02d}.mp4"
            render_clip(video, clip, out, box, ass)
            d = clip.to_dict()
            d.update(file=str(out), reframe="face" if cx is not None else "center")
            results.append(d)

    report = {"video": str(video), "device": device, "model": cfg["model"] or default_model(device),
              "method": cfg["method"], "options": {k: cfg[k] for k in ("llm", "reframe", "captions", "language")},
              "timings_sec": timings, "clips": results}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    progress(1.0, "Done")
    return report
