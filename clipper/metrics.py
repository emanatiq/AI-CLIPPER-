from __future__ import annotations


def iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = min(a[1], b[1]) - max(a[0], b[0])
    if inter <= 0:
        return 0.0
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def match_count(pred: list[tuple[float, float]], gold: list[tuple[float, float]], thr: float = 0.5) -> int:
    """Greedy one-to-one matching: each gold highlight can be matched by at most one prediction."""
    used: set[int] = set()
    tp = 0
    for p in pred:
        best, best_i = 0.0, -1
        for gi, g in enumerate(gold):
            if gi in used:
                continue
            v = iou(p, g)
            if v > best:
                best, best_i = v, gi
        if best > thr:
            used.add(best_i)
            tp += 1
    return tp


def precision_recall_f1(tp: int, n_pred: int, n_gold: int) -> tuple[float, float, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f
