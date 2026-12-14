"""No-LLM baseline: audio energy + keyword hits + punctuation, over sentence-aligned windows."""
from __future__ import annotations
import re
import subprocess
from .models import Clip, Sentence

KEYWORDS = [
    "secret", "mistake", "never", "always", "truth", "why", "how to", "biggest", "stop", "imagine",
    "money", "million", "free", "lesson", "worst", "best", "nobody", "everyone", "problem", "important",
    "\u0631\u0627\u0632", "\u063a\u0644\u0637\u06cc", "\u06a9\u0628\u06be\u06cc",
]


def audio_energy(video: str, sr: int = 8000):
    """RMS energy per second, decoded through ffmpeg."""
    import numpy as np
    cmd = ["ffmpeg", "-v", "error", "-i", video, "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    x = np.frombuffer(raw, dtype=np.int16).astype("float32") / 32768.0
    n = len(x) // sr
    if n == 0:
        return np.zeros(1)
    return np.sqrt((x[: n * sr].reshape(n, sr) ** 2).mean(axis=1))


def keyword_hits(text: str) -> int:
    t = text.lower()
    return sum(len(re.findall(re.escape(k), t)) for k in KEYWORDS)


def _z(a):
    import numpy as np
    a = np.asarray(a, dtype="float64")
    return (a - a.mean()) / (a.std() + 1e-9)


def candidate_windows(sentences: list[Sentence], min_len: float, max_len: float) -> list[tuple[int, int]]:
    wins = []
    for i, s in enumerate(sentences):
        j = i
        while j < len(sentences) - 1 and sentences[j].end - s.start < min_len:
            j += 1
        if min_len * 0.8 <= sentences[j].end - s.start <= max_len:
            wins.append((i, j))
    return wins


def score_windows(sentences: list[Sentence], wins, energy) -> list[float]:
    import numpy as np
    feats = []
    for i, j in wins:
        a, b = sentences[i].start, sentences[j].end
        seg = energy[int(a): max(int(b), int(a) + 1)]
        e = float(seg.mean()) if len(seg) else 0.0
        text = " ".join(s.text for s in sentences[i: j + 1])
        n_words = max(len(text.split()), 1)
        kw = keyword_hits(text) / n_words * 100
        punct = text.count("?") + text.count("!") + text.count("\u061f")
        feats.append((e, kw, punct))
    f = np.array(feats)
    raw = _z(f[:, 0]) + _z(f[:, 1]) + 0.5 * _z(f[:, 2])
    lo, hi = raw.min(), raw.max()
    return list(1 + 9 * (raw - lo) / (hi - lo + 1e-9))


def select_heuristic(video: str, sentences: list[Sentence], n: int, min_len: float, max_len: float) -> list[Clip]:
    from .highlights import merge_candidates
    wins = candidate_windows(sentences, min_len, max_len)
    if not wins:
        return []
    scores = score_windows(sentences, wins, audio_energy(video))
    clips = [Clip(sentences[i].start, sentences[j].end, score=float(sc), method="heuristic",
                  reason="audio energy + keywords + punctuation")
             for (i, j), sc in zip(wins, scores)]
    return merge_candidates(clips)[:n]
