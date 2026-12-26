#!/usr/bin/env python3
"""
Simple Gradio UI for the cinematic colorization pipeline.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import gradio as gr

from colorize_pipeline import colorize_video


def process(
    video_path: str,
    render_factor: int,
    temporal_strength: float,
    use_grade: bool,
) -> str:
    if video_path is None:
        raise gr.Error("Please upload a black-and-white video.")

    out = Path(tempfile.mkdtemp()) / "colorized.mp4"
    colorize_video(
        video_path,
        out,
        render_factor=render_factor,
        temporal_strength=temporal_strength,
        apply_sci_fi_grade=use_grade,
    )
    return str(out)


demo = gr.Interface(
    fn=process,
    inputs=[
        gr.Video(label="Black-and-white input video"),
        gr.Slider(12, 35, value=21, step=1, label="Render factor"),
        gr.Slider(0.0, 1.0, value=0.3, step=0.05, label="Temporal strength"),
        gr.Checkbox(value=True, label="Apply 1970s Sci-Fi grading"),
    ],
    outputs=gr.Video(label="Colorized output"),
    title="Cinematic Film Colorization Studio",
    description=(
        "Baseline DeOldify + FFmpeg pipeline with basic temporal smoothing "
        "and 1970s science-fiction color grading. "
        "True optical-flow consistency is not yet implemented."
    ),
    allow_flagging="never",
)

if __name__ == "__main__":
    demo.launch()
