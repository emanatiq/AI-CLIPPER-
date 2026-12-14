"""Gradio UI:  python app.py"""
import gradio as gr
from clipper.config import load_config
from clipper.pipeline import run
from clipper.reframe import probe
from clipper.transcribe import resolve_device


def process(video, method, model, device, llm, reframe, captions, n, language, progress=gr.Progress()):
    if video is None:
        raise gr.Error("Upload a video first.")
    cfg = load_config(overrides=dict(method=method, model=None if model == "auto" else model, device=device,
                                     llm=llm, reframe=reframe, captions=captions, n=int(n), language=language,
                                     output_dir="output_ui"))
    _, _, dur = probe(video)
    if resolve_device(device) == "cpu" and dur > cfg["max_cpu_minutes"] * 60:
        raise gr.Error(f"On CPU the upload cap is {cfg['max_cpu_minutes']} minutes. Use the Kaggle notebook for longer videos.")
    report = run(video, cfg, progress=lambda f, m: progress(f, desc=m))
    return [c["file"] for c in report["clips"]], report


with gr.Blocks(title="AI Video Clipper") as demo:
    gr.Markdown("# AI Video Clipper\nLong video in, vertical captioned clips out. Free tools only.")
    vid = gr.Video(label="Video")
    with gr.Row():
        method = gr.Dropdown(["llm", "heuristic"], value="llm", label="Highlight method")
        llm = gr.Dropdown(["gemini", "groq", "ollama"], value="gemini", label="LLM")
        model = gr.Dropdown(["auto", "tiny", "base", "small", "medium", "large-v3"], value="auto", label="Whisper model")
        device = gr.Dropdown(["auto", "cpu", "cuda"], value="auto", label="Device")
    with gr.Row():
        reframe = gr.Dropdown(["face", "center"], value="face", label="Reframe")
        captions = gr.Dropdown(["highlight", "plain", "none"], value="highlight", label="Captions")
        language = gr.Dropdown(["auto", "en", "ur"], value="auto", label="Language")
        n = gr.Slider(1, 10, value=5, step=1, label="Number of clips")
    btn = gr.Button("Make clips", variant="primary")
    files = gr.File(label="Clips", file_count="multiple")
    rep = gr.JSON(label="Report")
    btn.click(process, [vid, method, model, device, llm, reframe, captions, n, language], [files, rep])

if __name__ == "__main__":
    demo.launch()
