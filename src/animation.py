#!/usr/bin/env python3
"""
Cel-animation-aware post-processing.

1. Extract line art (Canny edges).
2. Optionally flatten colors (bilateral filter).
3. Re-composite original line art on top.
"""

from __future__ import annotations

import cv2
import numpy as np


def extract_lineart(gray: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(g, 40, 120)
    return cv2.dilate(edges, np.ones((2, 2), np.uint8))


def flatten_colors(bgr: np.ndarray, passes: int = 4) -> np.ndarray:
    out = bgr.copy()
    for _ in range(passes):
        out = cv2.bilateralFilter(out, 9, 75, 75)
    return out


def composite_lineart(bgr: np.ndarray, lineart: np.ndarray) -> np.ndarray:
    out = bgr.copy()
    out[lineart > 0] = (0, 0, 0)
    return out


def animation_postprocess(
    gray: np.ndarray,
    model_bgr: np.ndarray,
    flatten: bool = True,
) -> np.ndarray:
    la = extract_lineart(gray)
    col = flatten_colors(model_bgr) if flatten else model_bgr
    return composite_lineart(col, la)
