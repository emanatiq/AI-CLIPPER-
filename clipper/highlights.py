"""LLM-based highlight selection: chunking, prompting, JSON parsing, merging, sentence snapping."""
from __future__ import annotations
import json
import re
import time
from .models import Clip, Sentence, Word
from .llm import LLMError, Provider

SENT_END = (".", "?", "!", "\u06d4", "\u061f", "\u2026")  # includes Urdu full stop and question mark


def build_sentences(words: list[Word], max_words: int = 40, gap: float = 1.0) -> list[Sentence]:
    sents: list[Sentence] = []
    buf: list[Word] = []

    def flush():
        if buf:
            sents.append(Sentence(buf[0].start, buf[-1].end, " ".join(w.text for w in buf)))
            buf.clear()

    for i, w in enumerate(words):
        buf.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if (w.text.endswith(SENT_END) or len(buf) >= max_words
                or (nxt is not None and nxt.start - w.end > gap)):
            flush()
    flush()
    return sents


def chunk_sentences(sentences: list[Sentence], chunk_sec: float = 420, overlap_sec: float = 30) -> list[list[Sentence]]:
    if not sentences:
        return []
    assert chunk_sec > overlap_sec, "chunk_sec must be larger than overlap_sec"
    chunks, t, total_end = [], sentences[0].start, sentences[-1].end
    while True:
        end_t = t + chunk_sec
        chunks.append([s for s in sentences if s.end > t and s.start < end_t])
        if end_t >= total_end:
            break
        t = end_t - overlap_sec
    return chunks


PROMPT = """You are an expert short-form video editor. Below is a transcript chunk. Each line starts with its start time in seconds.

Pick up to {k} segments that would work as standalone short videos.
Rules:
- Each segment must be between {min_len} and {max_len} seconds long.
- It must start on a strong hook (surprising claim, question, bold statement, story start) and end on a COMPLETE thought.
- "start" must be one of the timestamps below. "end" must be the timestamp of the line AFTER the last line you include.
- Segments must not overlap each other.
- hook_score and completeness_score are integers from 1 to 10 (be strict, most segments are 4-7).

Return ONLY a JSON object, no markdown:
{{"clips": [{{"start": 12.3, "end": 55.0, "hook_score": 8, "completeness_score": 9, "reason": "one short sentence"}}]}}

TRANSCRIPT:
{transcript}
"""


def build_prompt(chunk: list[Sentence], min_len: float, max_len: float, k: int) -> str:
    lines = [f"[{s.start:.1f}] {s.text}" for s in chunk]
    if chunk:
        lines.append(f"[{chunk[-1].end:.1f}] (end of chunk)")
    return PROMPT.format(k=k, min_len=int(min_len), max_len=int(max_len), transcript="\n".join(lines))


def _num(x, default=5.0) -> float:
    try:
        return max(1.0, min(10.0, float(x)))
    except (TypeError, ValueError):
        return default


def parse_llm_json(text: str) -> list[dict]:
    """Tolerant parser: handles fences, preamble, {"clips": [...]} or a bare list. Never raises."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I).strip()
    try:
        data = json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", t, re.S)
        if not m:
            return []
        try:
            data = json.loads(m.group(1))
        except json.JSONDecodeError:
            return []
    if isinstance(data, dict):
        data = data.get("clips") or data.get("highlights") or []
    if not isinstance(data, list):
        return []
    out = []
    for d in data:
        if not isinstance(d, dict):
            continue
        try:
            s, e = float(d["start"]), float(d["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if e <= s:
            continue
        out.append({
            "start": s, "end": e,
            "hook": _num(d.get("hook_score")),
            "complete": _num(d.get("completeness_score")),
            "reason": str(d.get("reason", "")),
        })
    return out


def overlap_ratio(a: Clip, b: Clip) -> float:
    inter = min(a.end, b.end) - max(a.start, b.start)
    if inter <= 0:
        return 0.0
    return inter / max(min(a.duration, b.duration), 1e-9)


def merge_candidates(clips: list[Clip], max_overlap: float = 0.3) -> list[Clip]:
    """Greedy: best score first, drop anything overlapping an already-kept clip."""
    kept: list[Clip] = []
    for c in sorted(clips, key=lambda c: c.score, reverse=True):
        if all(overlap_ratio(c, k) < max_overlap for k in kept):
            kept.append(c)
    return kept


def snap_to_sentences(clip: Clip, sentences: list[Sentence], min_len: float, max_len: float) -> Clip | None:
    """Move start/end to the nearest sentence boundaries, then enforce the length window."""
    if not sentences:
        return None
    i = min(range(len(sentences)), key=lambda k: abs(sentences[k].start - clip.start))
    j = min(range(len(sentences)), key=lambda k: abs(sentences[k].end - clip.end))
    j = max(i, j)
    while j > i and sentences[j].end - sentences[i].start > max_len:
        j -= 1
    while (sentences[j].end - sentences[i].start < min_len and j + 1 < len(sentences)
           and sentences[j + 1].end - sentences[i].start <= max_len):
        j += 1
    start, end = sentences[i].start, sentences[j].end
    if end - start > max_len:
        end = start + max_len
    if end - start < min_len * 0.5:
        return None
    return Clip(start=start, end=end, score=clip.score, hook=clip.hook,
                complete=clip.complete, reason=clip.reason, method=clip.method)


def select_llm(sentences: list[Sentence], provider: Provider, n: int, min_len: float, max_len: float,
               chunk_sec: float = 420, overlap_sec: float = 30, sleep: float = 4.0, progress=None) -> list[Clip]:
    chunks = chunk_sentences(sentences, chunk_sec, overlap_sec)
    cands: list[Clip] = []
    for i, chunk in enumerate(chunks):
        if not chunk:
            continue
        prompt = build_prompt(chunk, min_len, max_len, k=max(2, min(n, 5)))
        try:
            raw = provider.generate(prompt)
        except LLMError as e:
            print(f"[warn] LLM call failed on chunk {i + 1}/{len(chunks)}: {e}")
            continue
        for d in parse_llm_json(raw):
            c = Clip(d["start"], d["end"], score=0.6 * d["hook"] + 0.4 * d["complete"],
                     hook=d["hook"], complete=d["complete"], reason=d["reason"], method="llm")
            c = snap_to_sentences(c, sentences, min_len, max_len)
            if c:
                cands.append(c)
        if progress:
            progress((i + 1) / len(chunks), f"Scoring highlights {i + 1}/{len(chunks)}")
        if i < len(chunks) - 1 and sleep:
            time.sleep(sleep)
    return merge_candidates(cands)[:n]
