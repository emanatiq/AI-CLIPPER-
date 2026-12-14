import pytest
np = pytest.importorskip("numpy")
from clipper.heuristic import candidate_windows, keyword_hits, score_windows
from clipper.models import Sentence


def sents(n=30):
    return [Sentence(i * 5.0, i * 5.0 + 4.8, "the biggest mistake ever!" if i == 12 else "nothing here.") for i in range(n)]


def test_keyword_hits():
    assert keyword_hits("The biggest MISTAKE, never do it") >= 3


def test_windows_respect_length():
    s = sents()
    for i, j in candidate_windows(s, 30, 60):
        assert 24 <= s[j].end - s[i].start <= 60


def test_energetic_keyword_window_scores_highest():
    s = sents()
    wins = candidate_windows(s, 30, 60)
    energy = np.ones(200) * 0.05
    energy[55:70] = 0.5
    scores = score_windows(s, wins, energy)
    best = wins[int(np.argmax(scores))]
    assert best[0] <= 12 <= best[1]
    assert 1 <= min(scores) and max(scores) <= 10
