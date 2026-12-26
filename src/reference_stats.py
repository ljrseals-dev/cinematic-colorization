#!/usr/bin/env python3
"""
Statistical reference-image → grading-preset extractor.

Independent, non-neural implementation. Extracts black/white points,
shadow/highlight tint, approximate contrast and saturation from a color
reference image and maps them onto the existing preset JSON schema.

Includes a simple scene-adaptive strength hint based on luminance
histogram distance (addresses the known failure mode of transferring a
look from a low-contrast interior to a high-contrast exterior).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _luma(bgr: np.ndarray) -> np.ndarray:
    return (
        0.299 * bgr[..., 2] + 0.587 * bgr[..., 1] + 0.114 * bgr[..., 0]
    ).astype(np.float32)


def extract_stats(bgr: np.ndarray) -> dict[str, Any]:
    """Return basic color statistics from a BGR uint8 image."""
    img = bgr.astype(np.float32) / 255.0
    luma = _luma(bgr) / 255.0

    # Black / white points (1st / 99th percentile)
    black = float(np.percentile(luma, 1))
    white = float(np.percentile(luma, 99))

    # Shadow / highlight mean color (tint)
    shadow_mask = luma < 0.25
    highlight_mask = luma > 0.75
    if shadow_mask.sum() > 10:
        sh = (img[shadow_mask].mean(axis=0) * 255).astype(int).tolist()  # BGR
    else:
        sh = [0, 0, 0]
    if highlight_mask.sum() > 10:
        hi = (img[highlight_mask].mean(axis=0) * 255).astype(int).tolist()
    else:
        hi = [0, 0, 0]

    # Convert BGR tint offsets relative to neutral gray
    shadow_tint = [sh[0] - 128, sh[1] - 128, sh[2] - 128]
    highlight_tint = [hi[0] - 128, hi[1] - 128, hi[2] - 128]

    # Rough contrast from inter-percentile range
    contrast = float(np.clip((white - black) * 1.4, 0.9, 1.4))

    # Saturation proxy: mean chroma in Lab
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
    sat = float(np.clip(chroma.mean() / 40.0, 0.4, 1.1))

    return {
        "black_point": round(black, 4),
        "white_point": round(white, 4),
        "contrast": round(contrast, 3),
        "saturation": round(sat, 3),
        "shadow_tint": shadow_tint,
        "highlight_tint": highlight_tint,
        "mean_luma": round(float(luma.mean()), 4),
        "luma_std": round(float(luma.std()), 4),
    }


def stats_to_preset(stats: dict[str, Any], name: str = "from_reference") -> dict[str, Any]:
    """Map extracted statistics onto the grading preset schema."""
    return {
        "name": name,
        "saturation": stats["saturation"],
        "contrast": stats["contrast"],
        "gamma": 1.0,
        "shadow_tint": stats["shadow_tint"],
        "highlight_tint": stats["highlight_tint"],
        "grain_strength": 0.03,
        "description": "Statistically extracted from reference image",
        "_source_stats": {
            "black_point": stats["black_point"],
            "white_point": stats["white_point"],
            "mean_luma": stats["mean_luma"],
            "luma_std": stats["luma_std"],
        },
    }


def scene_adaptive_strength(
    ref_stats: dict[str, Any],
    target_bgr: np.ndarray,
    base_strength: float = 0.7,
) -> float:
    """
    Reduce transfer strength when the target scene's luminance distribution
    differs strongly from the reference (prevents low-contrast interior look
    being applied to high-contrast outdoor footage).
    """
    target_luma = _luma(target_bgr) / 255.0
    target_std = float(target_luma.std())
    ref_std = float(ref_stats.get("luma_std", 0.2))

    # Ratio of contrast; large difference → lower strength
    ratio = min(target_std, ref_std) / max(target_std, ref_std, 1e-6)
    strength = base_strength * (0.4 + 0.6 * ratio)
    return float(np.clip(strength, 0.15, 1.0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract grading preset from a reference image")
    parser.add_argument("image", type=Path, help="Color reference image")
    parser.add_argument("-o", "--output", type=Path, default=None)
    parser.add_argument("--name", default="from_reference")
    args = parser.parse_args()

    bgr = cv2.imread(str(args.image))
    if bgr is None:
        raise SystemExit(f"Cannot read {args.image}")

    stats = extract_stats(bgr)
    preset = stats_to_preset(stats, name=args.name)
    text = json.dumps(preset, indent=2)

    if args.output:
        args.output.write_text(text)
        print(f"Wrote {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
