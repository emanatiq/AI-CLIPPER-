"""ASS subtitle generation with the currently spoken word highlighted."""
from __future__ import annotations
from .models import Word

HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},84,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,1,0,0,0,100,100,0,0,1,5,2,2,60,60,420,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

HIGHLIGHT = r"{\c&H00FFFF&}"   # yellow (ASS colors are BGR)
RESET = r"{\r}"
LINE_END = (".", "?", "!", "\u06d4", "\u061f")


def ass_time(t: float) -> str:
    cs = round(max(t, 0.0) * 100)
    h, m, s, c = cs // 360000, (cs // 6000) % 60, (cs // 100) % 60, cs % 100
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def _clean(text: str) -> str:
    return text.replace("{", "").replace("}", "").replace("\\", "")


def group_lines(words: list[Word], max_words: int = 4, max_dur: float = 2.5) -> list[list[Word]]:
    lines, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) >= max_words or (w.end - cur[0].start) >= max_dur or w.text.endswith(LINE_END):
            lines.append(cur)
            cur = []
    if cur:
        lines.append(cur)
    return lines


def build_ass(words: list[Word], clip_start: float, clip_end: float, style: str = "highlight",
              font: str = "Arial") -> str:
    """Words are absolute (video) times; events are shifted to clip-relative times."""
    inside = [w for w in words if w.end > clip_start and w.start < clip_end]
    out = [HEADER.format(font=font)]
    for line in group_lines(inside):
        if style == "plain":
            text = " ".join(_clean(w.text) for w in line)
            out.append(f"Dialogue: 0,{ass_time(line[0].start - clip_start)},{ass_time(line[-1].end - clip_start)},Default,,0,0,0,,{text}")
            continue
        for k, w in enumerate(line):
            end = line[k + 1].start if k + 1 < len(line) and line[k + 1].start - w.end < 0.3 else w.end
            parts = [(HIGHLIGHT + _clean(x.text) + RESET) if i == k else _clean(x.text) for i, x in enumerate(line)]
            out.append(f"Dialogue: 0,{ass_time(w.start - clip_start)},{ass_time(end - clip_start)},Default,,0,0,0,,{' '.join(parts)}")
    return "\n".join(out) + "\n"
