#!/usr/bin/env python
"""CLI:  python clip.py input.mp4 --method llm --n 5 --model base"""
import argparse
import json
from clipper.config import load_config
from clipper.pipeline import run


def main():
    p = argparse.ArgumentParser(description="Free AI video clipper")
    p.add_argument("input", help="video file or URL (own / Creative Commons videos only)")
    p.add_argument("--config", default=None)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"])
    p.add_argument("--model", choices=["tiny", "base", "small", "medium", "large-v3"])
    p.add_argument("--llm", choices=["gemini", "groq", "ollama"])
    p.add_argument("--method", choices=["llm", "heuristic"])
    p.add_argument("--reframe", choices=["face", "center"])
    p.add_argument("--captions", choices=["highlight", "plain", "none"])
    p.add_argument("--language", help="auto | en | ur | ...")
    p.add_argument("--n", type=int)
    p.add_argument("--min-len", type=float, dest="min_len")
    p.add_argument("--max-len", type=float, dest="max_len")
    p.add_argument("--output-dir", dest="output_dir")
    p.add_argument("--font")
    p.add_argument("--cache-dir", dest="cache_dir")
    a = vars(p.parse_args())
    inp, conf = a.pop("input"), a.pop("config")
    cfg = load_config(conf, a)

    def progress(frac, msg):
        print(f"[{frac * 100:5.1f}%] {msg}", flush=True)

    report = run(inp, cfg, progress)
    print(json.dumps({"clips": [(c["file"], round(c["score"], 1), c["reason"]) for c in report["clips"]],
                      "timings_sec": report["timings_sec"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
