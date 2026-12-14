"""Single ffmpeg pass per clip: cut + crop to 9:16 + scale to 1080x1920 + burn captions."""
from __future__ import annotations
import subprocess
from pathlib import Path
from .models import Clip


def render_clip(src: str | Path, clip: Clip, out_path: str | Path, box: tuple[int, int, int, int],
                ass_path: str | Path | None = None) -> None:
    src, out_path = Path(src).resolve(), Path(out_path).resolve()
    ow, oh, x, y = box
    vf = f"crop={ow}:{oh}:{x}:{y},scale=1080:1920:flags=lanczos,setsar=1"
    cwd = None
    if ass_path:
        ass_path = Path(ass_path).resolve()
        vf += f",subtitles={ass_path.name}"   # relative name + cwd avoids Windows/colon escaping problems
        cwd = ass_path.parent
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-ss", f"{clip.start:.3f}", "-i", str(src), "-t", f"{clip.duration:.3f}",
           "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out_path)]
    subprocess.run(cmd, check=True, cwd=cwd)
