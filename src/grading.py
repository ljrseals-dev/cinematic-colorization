"""
Cinematic grading presets for the colorization pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


PRESETS: dict[str, dict[str, float]] = {
    "1970s_sci_fi": {
        "saturation": 0.68,
        "temperature": 0.04,
        "shadow_cool": 0.10,
        "contrast": 1.08,
        "description": "Muted urban palette, warm interiors, cool shadows – inspired by 1978 Invasion of the Body Snatchers atmosphere",
    },
    "classic_hollywood": {
        "saturation": 0.45,
        "temperature": -0.02,
        "shadow_cool": 0.15,
        "contrast": 1.25,
        "description": "Dramatic lighting, deep blacks, restrained color accents",
    },
    "natural_documentary": {
        "saturation": 0.85,
        "temperature": 0.01,
        "shadow_cool": 0.03,
        "contrast": 1.02,
        "description": "Believable skin tones and environmental colors",
    },
    "warm_vintage": {
        "saturation": 0.75,
        "temperature": 0.12,
        "shadow_cool": 0.02,
        "contrast": 1.05,
        "description": "Warm highlights and organic photochemical feel",
    },
}


def load_preset(name: str) -> dict[str, Any]:
    if name not in PRESETS:
        raise KeyError(f"Unknown preset '{name}'. Available: {list(PRESETS)}")
    return PRESETS[name].copy()


def apply_preset(frame: np.ndarray, preset: dict[str, float]) -> np.ndarray:
    """Apply a grading preset to a BGR uint8 frame."""
    img = frame.astype(np.float32) / 255.0

    # Contrast
    contrast = preset.get("contrast", 1.0)
    img = (img - 0.5) * contrast + 0.5

    # Saturation
    sat = preset.get("saturation", 1.0)
    gray = cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.float32) / 255.0
    img = img * sat + gray[..., None] * (1.0 - sat)

    # Temperature
    temp = preset.get("temperature", 0.0)
    img[..., 2] = np.clip(img[..., 2] + temp, 0, 1)  # R
    img[..., 0] = np.clip(img[..., 0] - temp * 0.6, 0, 1)  # B

    # Cool shadows
    shadow = preset.get("shadow_cool", 0.0)
    lum = 0.299 * img[..., 2] + 0.587 * img[..., 1] + 0.114 * img[..., 0]
    mask = np.clip(1.0 - lum * 2.2, 0, 1)[..., None]
    img[..., 0] = np.clip(img[..., 0] + shadow * mask[..., 0], 0, 1)

    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def save_preset(name: str, params: dict[str, float], path: Path) -> None:
    data = {"name": name, "params": params}
    path.write_text(json.dumps(data, indent=2))
