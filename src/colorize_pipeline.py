#!/usr/bin/env python3
"""
Black-and-white video colorization pipeline (DeOldify + FFmpeg)
Capabilities: video import, frame-by-frame colorization, audio passthrough,
              basic temporal smoothing, cinematic grading presets.
Limitations: no optical-flow temporal consistency; residual flicker possible.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import cv2
import numpy as np

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# DeOldify initialization (PyTorch 2.6+ / Python 3.10+ compatibility)
# ---------------------------------------------------------------------------

def init_deoldify(force_cpu: bool = False):
    """Initialize DeOldify video colorizer with compatibility patches."""
    import collections
    import collections.abc

    import torch

    # PyTorch 2.6+ weights_only compatibility
    original_load = torch.load

    def safe_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return original_load(*args, **kwargs)

    torch.load = safe_load

    # Python 3.10+ collections compatibility
    collections.Iterable = collections.abc.Iterable
    collections.Mapping = collections.abc.Mapping
    collections.MutableMapping = collections.abc.MutableMapping
    collections.Sequence = collections.abc.Sequence
    collections.MutableSequence = collections.abc.MutableSequence
    if not hasattr(collections, "Sized"):
        collections.Sized = collections.abc.Sized

    deoldify_path = Path("/tmp/DeOldify")
    if not deoldify_path.exists():
        print("Cloning DeOldify repository...")
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/jantic/DeOldify.git",
                str(deoldify_path),
            ],
            check=True,
        )

    sys.path.insert(0, str(deoldify_path))
    os.chdir(deoldify_path)

    models_dir = deoldify_path / "models"
    models_dir.mkdir(exist_ok=True)
    weight_path = models_dir / "ColorizeVideo_gen.pth"

    if not weight_path.exists():
        print("Downloading ColorizeVideo_gen.pth (~800 MB)...")
        subprocess.run(
            [
                "wget",
                "-q",
                "--show-progress",
                "https://data.deepai.org/deoldify/ColorizeVideo_gen.pth",
                "-O",
                str(weight_path),
            ],
            check=True,
        )

    from deoldify.visualize import get_video_colorizer

    colorizer = get_video_colorizer()
    torch.load = original_load  # restore
    return colorizer, deoldify_path


# ---------------------------------------------------------------------------
# Temporal smoothing (basic frame-difference fusion – NOT optical flow)
# ---------------------------------------------------------------------------

def temporal_smooth(
    color_frames: list[np.ndarray],
    strength: float = 0.3,
) -> list[np.ndarray]:
    """
    Reduce abrupt color jumps by blending with the previous frame.
    strength: 0 = off, 1 = fully previous-frame colors.
    This is a heuristic only; it does not track object motion.
    """
    if len(color_frames) < 2 or strength <= 0:
        return color_frames

    smoothed = [color_frames[0]]
    for i in range(1, len(color_frames)):
        prev = smoothed[-1].astype(np.float32)
        curr = color_frames[i].astype(np.float32)

        gray_prev = cv2.cvtColor(prev.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(
            np.float32
        )
        gray_curr = cv2.cvtColor(curr.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(
            np.float32
        )

        diff = np.abs(gray_curr - gray_prev)
        diff_norm = diff / (diff.max() + 1e-6)
        weight = np.clip(1.0 - diff_norm * 2, 0, 1) * strength

        blended = curr * (1 - weight[..., None]) + prev * weight[..., None]
        smoothed.append(np.clip(blended, 0, 255).astype(np.uint8))

    return smoothed


# ---------------------------------------------------------------------------
# Simple cinematic grading (1970s Sci-Fi profile)
# ---------------------------------------------------------------------------

def apply_grading(
    frame: np.ndarray,
    saturation: float = 0.70,
    temperature: float = 0.05,  # positive = warmer
    shadow_cool: float = 0.08,
) -> np.ndarray:
    """Lightweight color grading approximating 1970s restrained sci-fi look."""
    img = frame.astype(np.float32) / 255.0

    # Saturation
    gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.float32) / 255.0
    img = img * saturation + gray[..., None] * (1 - saturation)

    # Temperature (simple channel shift)
    img[..., 2] = np.clip(img[..., 2] + temperature, 0, 1)  # R warmer
    img[..., 0] = np.clip(img[..., 0] - temperature * 0.5, 0, 1)  # B cooler

    # Cool shadows
    luminance = 0.299 * img[..., 2] + 0.587 * img[..., 1] + 0.114 * img[..., 0]
    shadow_mask = np.clip(1.0 - luminance * 2.5, 0, 1)[..., None]
    img[..., 0] = np.clip(img[..., 0] + shadow_cool * shadow_mask[..., 0], 0, 1)

    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def colorize_video(
    input_path: str | Path,
    output_path: str | Path,
    render_factor: int = 21,
    temporal_strength: float = 0.3,
    apply_sci_fi_grade: bool = True,
    keep_temp: bool = False,
    force_cpu: bool = False,
) -> Path:
    """
    Complete video colorization pipeline.

    Args:
        input_path: black-and-white video
        output_path: colorized output
        render_factor: DeOldify quality (12–18 old film, 21 people, 24–32 HD)
        temporal_strength: 0–1 smoothing strength
        apply_sci_fi_grade: apply 1970s sci-fi look
        keep_temp: retain intermediate frames
        force_cpu: force CPU inference
    """
    import ffmpeg

    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    work_dir = Path(tempfile.mkdtemp(prefix="colorize_"))
    frames_dir = work_dir / "frames"
    color_dir = work_dir / "colorized"
    frames_dir.mkdir()
    color_dir.mkdir()

    try:
        # 1. Probe
        probe = ffmpeg.probe(str(input_path))
        video_stream = next(s for s in probe["streams"] if s["codec_type"] == "video")
        fps = eval(video_stream["avg_frame_rate"])
        has_audio = any(s["codec_type"] == "audio" for s in probe["streams"])

        print(
            f"[1/5] {video_stream['width']}x{video_stream['height']} "
            f"@ {fps:.2f} fps | audio={'yes' if has_audio else 'no'}"
        )

        # 2. Extract frames
        print("[2/5] Extracting frames...")
        subprocess.run(
            [
                "ffmpeg",
                "-i",
                str(input_path),
                "-qscale:v",
                "2",
                "-vsync",
                "0",
                str(frames_dir / "frame_%08d.jpg"),
            ],
            check=True,
            capture_output=True,
        )
        frame_files = sorted(frames_dir.glob("frame_*.jpg"))
        print(f"       {len(frame_files)} frames")

        # 3. Colorize
        print("[3/5] Initializing DeOldify...")
        colorizer, _ = init_deoldify(force_cpu=force_cpu)

        print(f"[3/5] Colorizing (render_factor={render_factor})...")
        color_frames: list[np.ndarray] = []

        for i, frame_file in enumerate(frame_files):
            if (i + 1) % 10 == 0 or i == 0:
                print(f"       {i + 1}/{len(frame_files)}")

            color_img = colorizer.vis.get_transformed_image(
                str(frame_file),
                render_factor=render_factor,
                post_process=True,
                watermarked=False,
            )
            color_np = cv2.cvtColor(np.array(color_img), cv2.COLOR_RGB2BGR)
            color_frames.append(color_np)

        # 4. Temporal + grading
        if temporal_strength > 0:
            print(f"[4/5] Temporal smoothing (strength={temporal_strength})...")
            color_frames = temporal_smooth(color_frames, strength=temporal_strength)

        if apply_sci_fi_grade:
            print("[4/5] Applying 1970s Sci-Fi grading...")
            color_frames = [apply_grading(f) for f in color_frames]

        for i, frame in enumerate(color_frames):
            cv2.imwrite(str(color_dir / f"frame_{i + 1:08d}.jpg"), frame)

        # 5. Encode
        print("[5/5] Encoding output...")
        cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(color_dir / "frame_%08d.jpg"),
        ]
        if has_audio:
            cmd += ["-i", str(input_path), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]
        else:
            cmd += ["-map", "0:v:0"]

        cmd += [
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)

        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"✅ Done → {output_path} ({size_mb:.1f} MB)")
        return output_path

    finally:
        if not keep_temp:
            shutil.rmtree(work_dir, ignore_errors=True)
        else:
            print(f"Temp retained: {work_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Cinematic B&W video colorization pipeline (DeOldify + FFmpeg)"
    )
    parser.add_argument("input", help="Input black-and-white video")
    parser.add_argument("-o", "--output", default="colorized.mp4", help="Output path")
    parser.add_argument(
        "--render-factor",
        type=int,
        default=21,
        help="DeOldify render factor (12–18 old film, 21 default, 24–32 HD)",
    )
    parser.add_argument(
        "--temporal-strength",
        type=float,
        default=0.3,
        help="Temporal smoothing 0–1 (0 = off)",
    )
    parser.add_argument(
        "--no-grade",
        action="store_true",
        help="Disable 1970s Sci-Fi grading",
    )
    parser.add_argument(
        "--keep-temp", action="store_true", help="Keep intermediate frames"
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU")

    args = parser.parse_args()
    colorize_video(
        args.input,
        args.output,
        render_factor=args.render_factor,
        temporal_strength=args.temporal_strength,
        apply_sci_fi_grade=not args.no_grade,
        keep_temp=args.keep_temp,
        force_cpu=args.cpu,
    )


if __name__ == "__main__":
    main()
