"""Compare highlight methods against human labels.

labels.json: {"video1.mp4": [[start, end], ...], ...}   (seconds, your own picks of the best moments)
Usage: python -m eval.evaluate --videos-dir videos --labels eval/labels.json --n 5
"""
import argparse
import json
from pathlib import Path

from clipper.config import load_config
from clipper.metrics import match_count, precision_recall_f1
from clipper.pipeline import select_clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos-dir", required=True)
    ap.add_argument("--labels", default="eval/labels.json")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--methods", nargs="+", default=["llm", "heuristic"])
    ap.add_argument("--out", default="eval/results.md")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    cfg = load_config(args.config, {"n": args.n})
    rows = []
    for method in args.methods:
        tp = n_pred = n_gold = 0
        secs = 0.0
        for name, gold in labels.items():
            timings: dict = {}
            clips, *_ = select_clips(str(Path(args.videos_dir) / name), cfg, method=method, timings=timings)
            secs += timings.get(f"highlights_{method}", 0.0)
            pred = [(c.start, c.end) for c in clips]
            tp += match_count(pred, [tuple(g) for g in gold], args.iou)
            n_pred += len(pred)
            n_gold += len(gold)
        p, r, f = precision_recall_f1(tp, n_pred, n_gold)
        rows.append((method, p, r, f, tp, n_pred, n_gold, secs))

    lines = [f"| Method | Precision@IoU>{args.iou} | Recall | F1 | Matched / Predicted / Labeled | Selection time (s) |",
             "|---|---|---|---|---|---|"]
    for m, p, r, f, tp, npred, ngold, s in rows:
        lines.append(f"| {m} | {p:.2f} | {r:.2f} | {f:.2f} | {tp} / {npred} / {ngold} | {s:.1f} |")
    table = "\n".join(lines)
    print(table)
    Path(args.out).write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
