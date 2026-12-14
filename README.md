# AI Video Clipper (100% free)

Long video in, 3-8 vertical (9:16) captioned clips out. Runs on a laptop CPU or a free Kaggle/Colab GPU.
Every major choice is a swappable option, and a built-in evaluation compares the LLM method against a no-LLM baseline.

```
video / URL -> faster-whisper (word timestamps, cached) -> sentences -> highlight selection
           -> sentence-snapped clips -> face-centered 9:16 crop -> word-highlight captions -> clip_XX.mp4 + report.json
```

## Results (fill in after you run `make eval`)

| Method | Precision@IoU>0.5 | Recall | F1 | Selection time (s) |
|---|---|---|---|---|
| llm (gemini) | _run eval_ | | | |
| heuristic (audio + keywords) | _run eval_ | | | |

Speed (1 h video, fill in with your measurements): CPU `base` = ___ min, CPU `small` = ___ min, Kaggle T4 `small` = ___ min.

## Quick start

```bash
pip install -r requirements.txt        # also needs ffmpeg on PATH
export GEMINI_API_KEY=...              # free key from Google AI Studio (or GROQ_API_KEY, or use --llm ollama)
python clip.py my_video.mp4 --n 5
python app.py                          # Gradio UI
make test                              # unit tests
```

Only process videos you own or that are Creative Commons licensed.

## Options (CLI flags and `config.yaml`; flags win)

| Flag | Values | Default |
|---|---|---|
| `--device` | auto, cpu, cuda | auto (CUDA float16, CPU int8) |
| `--model` | tiny, base, small, medium, large-v3 | base on CPU, small on CUDA |
| `--llm` | gemini, groq, ollama | gemini |
| `--method` | llm, heuristic | llm |
| `--reframe` | face, center | face |
| `--captions` | highlight, plain, none | highlight |
| `--language` | auto, en, ur, ... | auto |
| `--n`, `--min-len`, `--max-len` | clip count, seconds | 5, 30, 60 |
| `--cache-dir`, `--output-dir`, `--font` | paths / font name | .cache, output, Arial |

Use `--font` with a font that has your script (e.g. Noto Nastaliq Urdu) for Urdu captions.

## Free GPU

Open `run_on_kaggle.ipynb` on Kaggle (Settings > Accelerator > GPU T4) or Colab. It clones the repo, installs requirements,
runs with `--device cuda`, and zips the clips.

## Evaluation

1. Pick 3-5 videos, watch them, write down 3-5 best moments each as `[start, end]` seconds in `eval/labels.json` (see `labels.example.json`).
2. `make eval` runs both methods on the same transcript and writes a precision/recall table to `eval/results.md`.
3. Paste the table above. A clip counts as correct if IoU with a labeled highlight is > 0.5.

## Design notes

- Transcripts are cached by file hash + model + language; LLM responses are cached by prompt hash, so reruns are free and rate limits hurt less.
- Transcripts are chunked (7 min, 30 s overlap); candidates are merged across chunks, de-overlapped, and snapped to sentence boundaries so clips never cut mid-sentence.
- Rendering is one ffmpeg pass per clip (cut + crop + scale + burn captions).

## Limitations (be honest about these in interviews)

- Face reframing uses one static crop per clip (median face position), not continuous tracking. Fine for talking heads, wrong for multi-speaker scenes.
- LLM scores are subjective; the eval measures agreement with only *your* labels.
- Free API tiers change their limits and model names. Override with `GEMINI_MODEL` / `GROQ_MODEL` if a default is retired.
- Whisper quality for Urdu is lower on `base`/`small`; try `medium` or `large-v3` on GPU.
- Hugging Face free CPU Spaces are slow; the UI caps CPU uploads at 10 minutes.
