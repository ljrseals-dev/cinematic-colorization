#!/usr/bin/env python3
"""
End-to-end pipeline for Invasion of the Body Snatchers (1956)

- Superscope 2.00:1 aware import / export
- DeOldify frame-by-frame colorization
- 1956 film-noir grading (restrained saturation, cool shadows, warm highlights)
- Audio passthrough, original frame-rate preserved
- Never stretches pixels; never fabricates Superscope framing
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

# Local imports (same package)
from superscope import (
    SUPERSCOPE_DAR,
    build_desqueeze_filter,
    classify_superscope,
    probe_video,
)
from colorize_pipeline import init_deoldify, temporal_smooth


# ---------------------------------------------------------------------------
# 1956 film-noir grading profile
# ---------------------------------------------------------------------------

NOIR_1956 = {
    "saturation": 0.62,               # restrained, not monochrome
    "shadow_tint": (-6, 0, 12),       # BGR: cool blue-green shadows
    "highlight_tint": (10, 4, -8),    # warm amber highlights
    "contrast": 1.12,
    "gamma": 0.98,
    "grain_strength": 0.04,           # keep a film-grain feel
}


def apply_noir_grade(bgr: np.ndarray, profile: dict = NOIR_1956) -> np.ndarray:
    """Apply a restrained 1950s film-noir color grade."""
    img = bgr.astype(np.float32) / 255.0

    # Saturation
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    sat = profile["saturation"]
    img = gray[..., None] + (img - gray[..., None]) * sat

    # Contrast + gamma
    img = np.clip((img - 0.5) * profile["contrast"] + 0.5, 0, 1)
    img = np.power(img, profile["gamma"])

    # Split-tone: cool shadows, warm highlights
    luma = (
        cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(
            np.float32
        )
        / 255.0
    )
    shadow_mask = (1.0 - luma)[..., None] ** 1.5
    high_mask = luma[..., None] ** 1.5
    sh = np.array(profile["shadow_tint"], np.float32) / 255.0
    hi = np.array(profile["highlight_tint"], np.float32) / 255.0
    img = img + shadow_mask * sh + high_mask * hi
    img = np.clip(img, 0, 1)

    # Subtle grain
    g = profile["grain_strength"]
    if g > 0:
        noise = np.random.normal(0, g, img.shape).astype(np.float32)
        img = np.clip(img + noise, 0, 1)

    return (img * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def colorize_body_snatchers(
    input_path: str | Path,
    output_path: str | Path,
    render_factor: int = 21,
    temporal_strength: float = 0.35,
    grade: bool = True,
) -> Path:
    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()

    info = probe_video(input_path)
    kind = classify_superscope(info)
    print(
        f"[info] source: {info['width']}x{info['height']} "
        f"SAR={info['sar']:.3f} DAR={info['dar']:.3f} → {kind}"
    )

    if kind == "flat_1.85":
        print(
            "[warn] Source is 1.85:1 flat, NOT Superscope 2.00. "
            "Proceeding without fabricating anamorphic framing."
        )

    work = Path(tempfile.mkdtemp(prefix="bs1956_"))
    frames_dir = work / "frames"
    colored_dir = work / "colored"
    frames_dir.mkdir()
    colored_dir.mkdir()

    try:
        # 1. Extract frames with non-stretching de-squeeze filter
        desq_filter, _ = build_desqueeze_filter(info)
        print(f"[1/5] extracting frames with filter: {desq_filter}")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(input_path),
                "-vf",
                desq_filter,
                "-qscale:v",
                "2",
                "-vsync",
                "0",
                str(frames_dir / "f_%08d.jpg"),
            ],
            check=True,
            capture_output=True,
        )
        frame_files = sorted(frames_dir.glob("f_*.jpg"))
        print(f"       {len(frame_files)} frames")

        # 2. DeOldify colorization
        print("[2/5] initializing DeOldify...")
        colorizer, _ = init_deoldify()

        print(f"[3/5] colorizing (render_factor={render_factor})...")
        color_frames: list[np.ndarray] = []
        gray_frames: list[np.ndarray] = []

        for i, f in enumerate(frame_files):
            if (i + 1) % 10 == 0 or i == 0:
                print(f"       {i + 1}/{len(frame_files)}")
            gray_frames.append(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE))
            pil = colorizer.vis.get_transformed_image(
                str(f),
                render_factor=render_factor,
                post_process=True,
                watermarked=False,
            )
            bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            color_frames.append(bgr)

        # 3. Temporal smoothing (heuristic)
        if temporal_strength > 0 and len(color_frames) > 1:
            print(f"[4/5] temporal smoothing (strength={temporal_strength})...")
            color_frames = temporal_smooth(
                color_frames, gray_frames, strength=temporal_strength
            )

        # 4. 1956 noir grade
        if grade:
            print("[4/5] applying 1956 film-noir grade...")
            color_frames = [apply_noir_grade(f) for f in color_frames]

        for i, frame in enumerate(color_frames):
            cv2.imwrite(str(colored_dir / f"f_{i + 1:08d}.jpg"), frame)

        # 5. Encode with audio passthrough + 2.00:1 metadata when appropriate
        print("[5/5] encoding...")
        cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(info["fps"]),
            "-i",
            str(colored_dir / "f_%08d.jpg"),
        ]
        if info["has_audio"]:
            cmd += [
                "-i",
                str(input_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:a",
                "copy",
            ]
        else:
            cmd += ["-map", "0:v:0"]

        if kind in ("squeezed_anamorphic", "unsqueezed_2.00"):
            # Force SAR so display DAR = 2.00
            w, h = info["width"], info["height"]
            sar_value = SUPERSCOPE_DAR * h / w
            cmd += ["-vf", f"setsar={sar_value:.6f}".rstrip("0").rstrip(".")]

        cmd += [
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)

        out_info = probe_video(output_path)
        print(
            f"[done] {output_path}  DAR={out_info['dar']:.3f}  "
            f"fps={out_info['fps']:.2f}  audio={out_info['has_audio']}"
        )
        return output_path

    finally:
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Colorize Invasion of the Body Snatchers (1956) – "
        "Superscope 2.00:1 aware, film-noir grade"
    )
    ap.add_argument("input", help="Input black-and-white video")
    ap.add_argument(
        "-o",
        "--output",
        default="body_snatchers_1956_color.mp4",
        help="Output path",
    )
    ap.add_argument(
        "--render-factor", type=int, default=21, help="DeOldify render factor"
    )
    ap.add_argument(
        "--temporal-strength",
        type=float,
        default=0.35,
        help="Temporal smoothing 0–1",
    )
    ap.add_argument(
        "--no-grade", action="store_true", help="Skip 1956 noir grading"
    )
    args = ap.parse_args()

    colorize_body_snatchers(
        args.input,
        args.output,
        render_factor=args.render_factor,
        temporal_strength=args.temporal_strength,
        grade=not args.no_grade,
    )


if __name__ == "__main__":
    main()
