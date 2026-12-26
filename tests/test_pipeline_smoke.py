"""Smoke tests – require a short public-domain B&W clip to run fully."""

import sys
from pathlib import Path

# Allow importing from src
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grading import PRESETS, apply_preset, load_preset
import numpy as np


def test_presets_exist():
    assert "1970s_sci_fi" in PRESETS
    assert "classic_noir" in PRESETS


def test_load_and_apply():
    preset = load_preset("1970s_sci_fi")
    frame = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    out = apply_preset(frame, preset)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8


if __name__ == "__main__":
    test_presets_exist()
    test_load_and_apply()
    print("Smoke tests passed.")
