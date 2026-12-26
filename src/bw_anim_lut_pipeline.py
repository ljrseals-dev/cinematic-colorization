#!/usr/bin/env python3
"""
Black & White → Animation → Cinematic LUT Pipeline

Stage 1: Normalize / prepare B&W (or archival) stills
Stage 2: Ken-Burns style camera motion (zoom + pan)
Stage 3: 3D LUT grading + film grain + optional vignette

Produces a frame sequence that can be encoded with FFmpeg.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


@dataclass
class PipelineConfig:
    input_image: Path
    output_video_frames_dir: Path
    num_frames: int = 48
    fps: int = 24
    zoom_start: float = 1.0
    zoom_end: float = 1.12
    pan_x: float = 0.04          # normalized shift (-1 … 1)
    pan_y: float = -0.02
    lut_strength: float = 0.85
    film_grain: float = 0.015
    vignette: float = 0.25       # 0 = off


# ---------------------------------------------------------------------------
# Stage 1 — Black & White preparation
# ---------------------------------------------------------------------------

def prepare_bw_frame(img: Image.Image) -> Image.Image:
    """Denoise, contrast-boost and force true monochrome."""
    gray = img.convert("L")
    gray = gray.filter(ImageFilter.MedianFilter(size=3))
    gray = ImageEnhance.Contrast(gray).enhance(1.15)
    return gray.convert("RGB")


# ---------------------------------------------------------------------------
# Stage 2 — Animation (Ken Burns camera motion)
# ---------------------------------------------------------------------------

def animate_frames(base_rgb: Image.Image, cfg: PipelineConfig) -> List[Image.Image]:
    w, h = base_rgb.size
    frames: List[Image.Image] = []

    for i in range(cfg.num_frames):
        t = i / max(cfg.num_frames - 1, 1)
        # Smooth ease-in-out
        ease = t * t * (3.0 - 2.0 * t)
        zoom = cfg.zoom_start + (cfg.zoom_end - cfg.zoom_start) * ease

        crop_w = max(1, int(w / zoom))
        crop_h = max(1, int(h / zoom))

        max_dx = max(0, (w - crop_w) // 2)
        max_dy = max(0, (h - crop_h) // 2)

        cx = (w - crop_w) // 2 + int(cfg.pan_x * ease * max_dx * 2)
        cy = (h - crop_h) // 2 + int(cfg.pan_y * ease * max_dy * 2)

        cx = min(max(0, cx), w - crop_w)
        cy = min(max(0, cy), h - crop_h)

        cropped = base_rgb.crop((cx, cy, cx + crop_w, cy + crop_h))
        resized = cropped.resize((w, h), Image.Resampling.LANCZOS)
        frames.append(resized)

    return frames


# ---------------------------------------------------------------------------
# Stage 3 — Cinematic LUT & finish
# ---------------------------------------------------------------------------

def load_cube_lut(cube_path: Path) -> tuple[int, np.ndarray]:
    size: Optional[int] = None
    entries: list[list[float]] = []

    for line in cube_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("LUT_3D_SIZE"):
            size = int(line.split()[1])
        elif line.startswith(("TITLE", "DOMAIN_MIN", "DOMAIN_MAX")):
            continue
        else:
            parts = line.split()
            if len(parts) == 3:
                entries.append([float(parts[0]), float(parts[1]), float(parts[2])])

    if size is None or len(entries) != size ** 3:
        raise ValueError(f"Invalid .cube LUT file: {cube_path}")

    table = np.array(entries, dtype=np.float32).reshape((size, size, size, 3))
    return size, table


def apply_3d_lut_trilinear(rgb_01: np.ndarray, size: int, table: np.ndarray) -> np.ndarray:
    scaled = np.clip(rgb_01, 0.0, 1.0) * (size - 1)
    idx0 = np.floor(scaled).astype(np.int32)
    idx1 = np.clip(idx0 + 1, 0, size - 1)
    f = scaled - idx0

    r0, g0, b0 = idx0[..., 0], idx0[..., 1], idx0[..., 2]
    r1, g1, b1 = idx1[..., 0], idx1[..., 1], idx1[..., 2]
    fr, fg, fb = f[..., 0:1], f[..., 1:2], f[..., 2:3]

    c000 = table[r0, g0, b0]
    c100 = table[r1, g0, b0]
    c010 = table[r0, g1, b0]
    c110 = table[r1, g1, b0]
    c001 = table[r0, g0, b1]
    c101 = table[r1, g0, b1]
    c011 = table[r0, g1, b1]
    c111 = table[r1, g1, b1]

    c00 = c000 * (1 - fr) + c100 * fr
    c10 = c010 * (1 - fr) + c110 * fr
    c01 = c001 * (1 - fr) + c101 * fr
    c11 = c011 * (1 - fr) + c111 * fr

    c0 = c00 * (1 - fg) + c10 * fg
    c1 = c01 * (1 - fg) + c11 * fg

    return c0 * (1 - fb) + c1 * fb


def sample_teal_orange_lut(rgb_01: np.ndarray) -> np.ndarray:
    """Built-in cinematic teal-orange grade (no external .cube needed)."""
    r, g, b = rgb_01[..., 0], rgb_01[..., 1], rgb_01[..., 2]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b

    shadow_w = np.clip(1.0 - luma * 1.4, 0.0, 1.0)
    hi_w = np.clip((luma - 0.35) / 0.65, 0.0, 1.0)

    out_r = r + shadow_w * (-0.04) + hi_w * (0.08)
    out_g = g + shadow_w * (0.02) + hi_w * (0.02)
    out_b = b + shadow_w * (0.07) + hi_w * (-0.06)

    graded = np.stack([out_r, out_g, out_b], axis=-1)
    graded = np.clip(graded, 0.0, 1.0)
    # Gentle S-curve
    graded = graded * graded * (3.0 - 2.0 * graded)
    return graded


def sample_1970s_sci_fi_lut(rgb_01: np.ndarray) -> np.ndarray:
    """Restrained 1970s science-fiction look (warm interiors / cool shadows)."""
    r, g, b = rgb_01[..., 0], rgb_01[..., 1], rgb_01[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    shadow_w = np.clip(1.0 - luma * 2.2, 0.0, 1.0)
    hi_w = np.clip((luma - 0.45) / 0.55, 0.0, 1.0)

    # Cool teal-green shadows, warm amber highlights, overall desaturation
    out_r = r + shadow_w * (-0.03) + hi_w * (0.06)
    out_g = g + shadow_w * (0.025) + hi_w * (0.01)
    out_b = b + shadow_w * (0.06) + hi_w * (-0.04)

    graded = np.stack([out_r, out_g, out_b], axis=-1)
    # Pull saturation down a bit
    gray = luma[..., None]
    graded = graded * 0.72 + gray * 0.28
    graded = np.clip(graded, 0.0, 1.0)
    # Mild contrast
    graded = (graded - 0.5) * 1.08 + 0.5
    return np.clip(graded, 0.0, 1.0)


def apply_vignette(arr: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0:
        return arr
    h, w = arr.shape[:2]
    y, x = np.ogrid[:h, :w]
    cy, cx = h / 2, w / 2
    dist = np.sqrt(((x - cx) / cx) ** 2 + ((y - cy) / cy) ** 2)
    mask = 1.0 - strength * np.clip(dist, 0, 1) ** 1.8
    return arr * mask[..., None]


def apply_cinematic_grade(
    frame: Image.Image,
    cfg: PipelineConfig,
    lut_fn: Callable[[np.ndarray], np.ndarray],
    rng: np.random.Generator,
) -> Image.Image:
    arr = np.asarray(frame, dtype=np.float32) / 255.0
    graded = lut_fn(arr)
    blended = (1.0 - cfg.lut_strength) * arr + cfg.lut_strength * graded

    if cfg.film_grain > 0:
        noise = rng.normal(0.0, cfg.film_grain, size=blended.shape).astype(np.float32)
        blended = blended + noise

    blended = apply_vignette(blended, cfg.vignette)
    out_u8 = np.clip(blended * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out_u8, mode="RGB")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_pipeline(
    cfg: PipelineConfig,
    cube_lut_path: Path | None = None,
    look: str = "teal_orange",
) -> Path:
    """
    Execute the full pipeline and write PNG frames.

    look: "teal_orange" | "sci_fi_1970s" | "cube"
    """
    cfg.output_video_frames_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    if cube_lut_path is not None:
        size, table = load_cube_lut(cube_lut_path)
        lut_fn = lambda arr: apply_3d_lut_trilinear(arr, size, table)
    elif look == "sci_fi_1970s":
        lut_fn = sample_1970s_sci_fi_lut
    else:
        lut_fn = sample_teal_orange_lut

    with Image.open(cfg.input_image) as src:
        # Accept color or B&W; force monochrome prep for authentic archival feel
        bw_base = prepare_bw_frame(src)

    animated = animate_frames(bw_base, cfg)

    for idx, frame in enumerate(animated):
        final_frame = apply_cinematic_grade(frame, cfg, lut_fn, rng)
        final_frame.save(cfg.output_video_frames_dir / f"frame_{idx:04d}.png")

    print(f"✅ {len(animated)} frames written → {cfg.output_video_frames_dir}")
    return cfg.output_video_frames_dir


def frames_to_video(frames_dir: Path, output_mp4: Path, fps: int = 24) -> None:
    """Convenience wrapper around ffmpeg."""
    import subprocess

    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", str(frames_dir / "frame_%04d.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        "-preset", "medium",
        str(output_mp4),
    ]
    subprocess.run(cmd, check=True)
    print(f"✅ Video encoded → {output_mp4}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="B&W → Ken-Burns Animation → Cinematic LUT pipeline"
    )
    parser.add_argument("input", type=Path, help="Input still (B&W or color)")
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=Path("out_frames"),
        help="Directory for PNG frames",
    )
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--zoom-end", type=float, default=1.12)
    parser.add_argument("--pan-x", type=float, default=0.04)
    parser.add_argument("--pan-y", type=float, default=-0.02)
    parser.add_argument("--lut-strength", type=float, default=0.85)
    parser.add_argument("--grain", type=float, default=0.015)
    parser.add_argument("--vignette", type=float, default=0.25)
    parser.add_argument(
        "--look", choices=["teal_orange", "sci_fi_1970s"], default="sci_fi_1970s"
    )
    parser.add_argument("--cube", type=Path, default=None, help="Optional .cube LUT")
    parser.add_argument(
        "--mp4", type=Path, default=None,
        help="If set, encode frames to this MP4 after generation",
    )

    args = parser.parse_args()

    cfg = PipelineConfig(
        input_image=args.input,
        output_video_frames_dir=args.output_dir,
        num_frames=args.frames,
        fps=args.fps,
        zoom_end=args.zoom_end,
        pan_x=args.pan_x,
        pan_y=args.pan_y,
        lut_strength=args.lut_strength,
        film_grain=args.grain,
        vignette=args.vignette,
    )

    run_pipeline(cfg, cube_lut_path=args.cube, look=args.look)

    if args.mp4:
        frames_to_video(cfg.output_video_frames_dir, args.mp4, fps=cfg.fps)


if __name__ == "__main__":
    main()
