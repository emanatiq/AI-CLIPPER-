from clipper.highlights import (build_sentences, chunk_sentences, merge_candidates, overlap_ratio,
                                parse_llm_json, snap_to_sentences)
from clipper.models import Clip, Sentence, Word


def make_sentences(n=20, dur=5.0):
    return [Sentence(i * dur, (i + 1) * dur - 0.2, f"sentence {i}.") for i in range(n)]


# ---- JSON parsing ----
def test_parse_clean_object():
    raw = '{"clips": [{"start": 1, "end": 40, "hook_score": 8, "completeness_score": 9, "reason": "good"}]}'
    out = parse_llm_json(raw)
    assert len(out) == 1 and out[0]["start"] == 1.0 and out[0]["hook"] == 8.0


def test_parse_markdown_fence_and_preamble():
    raw = 'Sure! Here you go:\n```json\n[{"start": 5, "end": 50, "hook_score": 7, "completeness_score": 6}]\n```'
    assert len(parse_llm_json(raw)) == 1


def test_parse_garbage_and_bad_items():
    assert parse_llm_json("not json at all") == []
    assert parse_llm_json("") == []
    assert parse_llm_json('{"clips": [{"start": "x", "end": 3}, {"start": 10, "end": 5}, 7]}') == []


def test_scores_are_clamped():
    out = parse_llm_json('[{"start": 0, "end": 40, "hook_score": 99, "completeness_score": -4}]')
    assert out[0]["hook"] == 10.0 and out[0]["complete"] == 1.0


# ---- merging ----
def test_overlap_ratio():
    assert overlap_ratio(Clip(0, 10), Clip(20, 30)) == 0
    assert overlap_ratio(Clip(0, 10), Clip(5, 15)) == 0.5


def test_merge_keeps_best_and_drops_overlap():
    a, b, c = Clip(0, 40, score=9), Clip(10, 50, score=7), Clip(100, 140, score=5)
    kept = merge_candidates([b, c, a])
    assert kept == [a, c]


# ---- sentence snapping ----
def test_snap_moves_to_sentence_boundaries():
    s = make_sentences()
    c = snap_to_sentences(Clip(10.7, 44.1, score=8), s, min_len=30, max_len=60)
    assert c.start == 10.0 and c.end in {s[i].end for i in range(len(s))}


def test_snap_enforces_max_len():
    s = make_sentences(40)
    c = snap_to_sentences(Clip(0, 150), s, min_len=30, max_len=60)
    assert c.duration <= 60


def test_snap_extends_short_clip_to_min_len():
    s = make_sentences(40)
    c = snap_to_sentences(Clip(0, 8), s, min_len=30, max_len=60)
    assert c.duration >= 30


def test_snap_empty_returns_none():
    assert snap_to_sentences(Clip(0, 40), [], 30, 60) is None


# ---- sentence building / chunking ----
def test_build_sentences_splits_on_punctuation_and_gaps():
    words = [Word(0, .5, "Hello"), Word(.5, 1, "world."), Word(1.1, 1.5, "Next"), Word(4, 4.5, "gap")]
    s = build_sentences(words)
    assert [x.text for x in s] == ["Hello world.", "Next", "gap"]


def test_chunking_overlaps_and_covers_everything():
    s = make_sentences(100)  # 500 s
    chunks = chunk_sentences(s, chunk_sec=200, overlap_sec=30)
    assert len(chunks) >= 3
    covered = {x.text for ch in chunks for x in ch}
    assert covered == {x.text for x in s}
