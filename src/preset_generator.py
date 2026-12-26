#!/usr/bin/env python3
"""
Random cinematic grading preset generator.

Inspired by the product pattern of randomized look generation + user fine-tuning
(not by any proprietary algorithm). Generates parameter sets within safe
ranges around an optional base preset.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

PRESET_DIR = Path(__file__).resolve().parent.parent / "presets"


def _load_base(name: str) -> dict[str, Any]:
    path = PRESET_DIR / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    return {
        "saturation": 0.70,
        "contrast": 1.10,
        "gamma": 1.00,
        "shadow_tint": [0, 0, 0],
        "highlight_tint": [0, 0, 0],
        "grain_strength": 0.03,
    }


def random_preset(base: str = "sci_fi_1970s", seed: int | None = None) -> dict[str, Any]:
    """Generate a random grading preset, optionally seeded for reproducibility."""
    if seed is not None:
        random.seed(seed)

    base_p = _load_base(base)
    rid = random.randint(1000, 9999)

    return {
        "name": f"random_{rid}",
        "base": base,
        "saturation": round(random.uniform(0.45, 0.85), 2),
        "contrast": round(random.uniform(0.95, 1.25), 2),
        "gamma": round(random.uniform(0.92, 1.05), 2),
        "shadow_tint": [
            random.randint(-10, 5),
            random.randint(-3, 5),
            random.randint(-5, 15),
        ],
        "highlight_tint": [
            random.randint(-5, 15),
            random.randint(-2, 8),
            random.randint(-12, 5),
        ],
        "grain_strength": round(random.uniform(0.01, 0.07), 3),
        "description": f"Random variation around {base}",
    }


def generate_batch(n: int = 8, base: str = "sci_fi_1970s") -> list[dict[str, Any]]:
    return [random_preset(base=base) for _ in range(n)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate random grading presets")
    parser.add_argument("--base", default="sci_fi_1970s")
    parser.add_argument("-n", type=int, default=1, help="Number of presets")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("-o", "--output", type=Path, default=None)
    args = parser.parse_args()

    if args.n == 1:
        p = random_preset(base=args.base, seed=args.seed)
        text = json.dumps(p, indent=2)
    else:
        batch = generate_batch(args.n, base=args.base)
        text = json.dumps(batch, indent=2)

    if args.output:
        args.output.write_text(text)
        print(f"Wrote {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
