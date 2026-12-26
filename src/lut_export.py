#!/usr/bin/env python3
"""
Pure-Python 3D LUT (.cube) export from a grading preset.

Independent implementation — no dependency on any third-party film-look
network. Applies the same transforms used by grading.apply_preset to an
identity grid and writes a standard .cube file usable in Resolve, Premiere,
etc.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from grading import apply_preset, load_preset


def _identity_grid(size: int) -> np.ndarray:
    """Return (size³, 3) float32 RGB identity samples in [0, 1]."""
    r = np.linspace(0.0, 1.0, size, dtype=np.float32)
    g = np.linspace(0.0, 1.0, size, dtype=np.float32)
    b = np.linspace(0.0, 1.0, size, dtype=np.float32)
    # .cube convention is usually B varies fastest, then G, then R
    # (Adobe / Resolve common ordering)
    R, G, B = np.meshgrid(r, g, b, indexing="ij")
    return np.stack([R, G, B], axis=-1).reshape(-1, 3)


def apply_preset_to_grid(grid: np.ndarray, preset: dict[str, Any]) -> np.ndarray:
    """
    Apply grading transforms to an (N, 3) RGB float grid.
    Re-implements the core of grading.apply_preset without OpenCV so the
    LUT remains resolution-independent.
    """
    img = grid.copy()  # (N, 3) in RGB order for LUT; grading works in BGR

    # Work in a temporary BGR view for compatibility with apply_preset logic
    # Convert RGB → BGR
    bgr = img[:, ::-1].copy()

    # --- Contrast ---
    contrast = float(preset.get("contrast", 1.0))
    bgr = (bgr - 0.5) * contrast + 0.5

    # --- Saturation ---
    sat = float(preset.get("saturation", 1.0))
    # Rec. 601 luminance
    luma = 0.299 * bgr[:, 2] + 0.587 * bgr[:, 1] + 0.114 * bgr[:, 0]
    bgr = bgr * sat + luma[:, None] * (1.0 - sat)

    # --- Temperature (legacy) ---
    temp = float(preset.get("temperature", 0.0))
    if temp != 0.0:
        bgr[:, 2] = np.clip(bgr[:, 2] + temp, 0, 1)  # R
        bgr[:, 0] = np.clip(bgr[:, 0] - temp * 0.6, 0, 1)  # B

    # --- Shadow / highlight tint ---
    shadow_tint = preset.get("shadow_tint")
    highlight_tint = preset.get("highlight_tint")
    if shadow_tint is not None or highlight_tint is not None:
        luma = 0.299 * bgr[:, 2] + 0.587 * bgr[:, 1] + 0.114 * bgr[:, 0]
        if shadow_tint is not None:
            sh = np.array(shadow_tint, dtype=np.float32) / 255.0
            mask = (1.0 - luma) ** 1.5
            bgr = bgr + mask[:, None] * sh
        if highlight_tint is not None:
            hi = np.array(highlight_tint, dtype=np.float32) / 255.0
            mask = luma ** 1.5
            bgr = bgr + mask[:, None] * hi

    bgr = np.clip(bgr, 0.0, 1.0)

    # Convert back to RGB for .cube output
    return bgr[:, ::-1]


def preset_to_cube(
    preset: dict[str, Any],
    size: int = 33,
    path: str | Path = "look.cube",
    title: str | None = None,
) -> Path:
    """
    Build a 3D LUT from a grading preset and write a .cube file.
    Returns the written path.
    """
    path = Path(path)
    grid = _identity_grid(size)
    transformed = apply_preset_to_grid(grid, preset)

    title = title or preset.get("name", "cinematic-colorization")
    lines = [
        f'TITLE "{title}"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
        "",
    ]
    for row in transformed:
        lines.append(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f}")

    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a grading preset as .cube LUT")
    parser.add_argument("preset", help="Preset name (from presets/) or path to JSON")
    parser.add_argument("-o", "--output", default="look.cube")
    parser.add_argument("--size", type=int, default=33, help="LUT grid size (default 33)")
    args = parser.parse_args()

    p = Path(args.preset)
    if p.exists():
        preset = json.loads(p.read_text())
    else:
        preset = load_preset(args.preset)

    out = preset_to_cube(preset, size=args.size, path=args.output)
    print(f"Wrote {out}  (size={args.size})")


if __name__ == "__main__":
    main()
