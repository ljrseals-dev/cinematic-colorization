"""
Cinematic grading presets for the colorization pipeline.
Supports both built-in dicts and JSON files in presets/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PRESET_DIR = Path(__file__).resolve().parent.parent / "presets"

# Built-in fallbacks (used when JSON is absent)
PRESETS: dict[str, dict[str, Any]] = {
    "1970s_sci_fi": {
        "saturation": 0.68,
        "temperature": 0.04,
        "shadow_cool": 0.10,
        "contrast": 1.08,
        "description": "Muted urban palette, warm interiors, cool shadows",
    },
    "classic_noir": {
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
    """Load a preset by name from JSON or built-in table."""
    json_path = PRESET_DIR / f"{name}.json"
    if json_path.exists():
        data = json.loads(json_path.read_text())
        # Support both flat and nested "params" style
        if "params" in data:
            return data["params"]
        return data
    if name in PRESETS:
        return PRESETS[name].copy()
    raise KeyError(
        f"Unknown preset '{name}'. Available JSON: "
        f"{[p.stem for p in PRESET_DIR.glob('*.json')]} "
        f"| built-in: {list(PRESETS)}"
    )


def apply_preset(frame: np.ndarray, preset: dict[str, Any]) -> np.ndarray:
    """Apply a grading preset to a BGR uint8 frame."""
    img = frame.astype(np.float32) / 255.0

    # Contrast
    contrast = float(preset.get("contrast", 1.0))
    img = (img - 0.5) * contrast + 0.5

    # Saturation
    sat = float(preset.get("saturation", 1.0))
    gray = cv2.cvtColor(
        (np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY
    ).astype(np.float32) / 255.0
    img = img * sat + gray[..., None] * (1.0 - sat)

    # Temperature (legacy style)
    temp = float(preset.get("temperature", 0.0))
    if temp != 0.0:
        img[..., 2] = np.clip(img[..., 2] + temp, 0, 1)
        img[..., 0] = np.clip(img[..., 0] - temp * 0.6, 0, 1)

    # Shadow / highlight tint (new style used by Body Snatchers presets)
    shadow_tint = preset.get("shadow_tint")
    highlight_tint = preset.get("highlight_tint")
    if shadow_tint is not None or highlight_tint is not None:
        luma = (
            0.299 * img[..., 2] + 0.587 * img[..., 1] + 0.114 * img[..., 0]
        )
        if shadow_tint is not None:
            sh = np.array(shadow_tint, dtype=np.float32) / 255.0
            mask = (1.0 - luma)[..., None] ** 1.5
            img = img + mask * sh
        if highlight_tint is not None:
            hi = np.array(highlight_tint, dtype=np.float32) / 255.0
            mask = luma[..., None] ** 1.5
            img = img + mask * hi

    # Legacy cool-shadow scalar
    shadow_cool = float(preset.get("shadow_cool", 0.0))
    if shadow_cool > 0:
        luma = (
            0.299 * img[..., 2] + 0.587 * img[..., 1] + 0.114 * img[..., 0]
        )
        mask = np.clip(1.0 - luma * 2.2, 0, 1)[..., None]
        img[..., 0] = np.clip(img[..., 0] + shadow_cool * mask[..., 0], 0, 1)

    img = np.clip(img, 0, 1)

    # Grain
    grain = float(preset.get("grain_strength", 0.0))
    if grain > 0:
        noise = np.random.normal(0, grain, img.shape).astype(np.float32)
        img = np.clip(img + noise, 0, 1)

    return (img * 255).astype(np.uint8)


def save_preset(name: str, params: dict[str, Any], path: Path | None = None) -> None:
    path = path or (PRESET_DIR / f"{name}.json")
    data = {"name": name, "params": params}
    path.write_text(json.dumps(data, indent=2))
