from clipper.captions import ass_time, build_ass, group_lines
from clipper.models import Word


def words():
    return [Word(10 + i * 0.4, 10 + i * 0.4 + 0.35, f"w{i}") for i in range(9)]


def test_ass_time_format():
    assert ass_time(0) == "0:00:00.00"
    assert ass_time(61.5) == "0:01:01.50"
    assert ass_time(3725.25) == "1:02:05.25"
    assert ass_time(-3) == "0:00:00.00"


def test_group_lines_max_four_words():
    assert all(len(l) <= 4 for l in group_lines(words()))


def test_highlight_events_are_clip_relative():
    ass = build_ass(words(), clip_start=10, clip_end=14, style="highlight")
    first = [l for l in ass.splitlines() if l.startswith("Dialogue")][0]
    assert ",0:00:00.00," in first and r"{\c&H00FFFF&}w0{\r}" in first


def test_plain_has_no_highlight_tags_and_none_outside_clip():
    ass = build_ass(words(), clip_start=10, clip_end=12, style="plain")
    assert r"\c&H" not in ass and "w8" not in ass


def test_braces_are_stripped():
    ass = build_ass([Word(0, 1, "{evil}")], 0, 2, "plain")
    assert "{evil}" not in ass and "evil" in ass
