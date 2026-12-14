from clipper.metrics import iou, match_count, precision_recall_f1


def test_iou():
    assert iou((0, 10), (0, 10)) == 1
    assert iou((0, 10), (20, 30)) == 0
    assert abs(iou((0, 10), (5, 15)) - 1 / 3) < 1e-9


def test_one_to_one_matching():
    gold = [(0, 10)]
    assert match_count([(0, 10), (0, 10)], gold) == 1  # a gold highlight can only be matched once


def test_prf():
    assert precision_recall_f1(0, 0, 0) == (0.0, 0.0, 0.0)
    p, r, f = precision_recall_f1(2, 4, 2)
    assert (p, r) == (0.5, 1.0) and abs(f - 2 / 3) < 1e-9
