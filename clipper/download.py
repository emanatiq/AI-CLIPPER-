from __future__ import annotations
from pathlib import Path


def is_url(s: str) -> bool:
    return s.startswith(("http://", "https://"))


def download(url: str, out_dir: str = ".cache/downloads") -> str:
    """Download with yt-dlp (<=720p to keep it light). Only use your own or Creative Commons videos."""
    import yt_dlp
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    opts = {
        "format": "bv*[height<=720]+ba/b[height<=720]/b",
        "merge_output_format": "mp4",
        "outtmpl": f"{out_dir}/%(id)s.%(ext)s",
        "quiet": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = Path(ydl.prepare_filename(info)).with_suffix(".mp4")
    return str(path)
