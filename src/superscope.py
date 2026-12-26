#!/usr/bin/env python3
"""
Superscope 2.00:1 handling for Invasion of the Body Snatchers (1956)

- Detect squeezed (anamorphic) vs unsqueezed source
- De-squeeze non-destructively (correct SAR / pad — never stretch pixels)
- Preserve 2.00:1 display metadata on export

Superscope was shot full-frame spherical and optically squeezed in the
lab for a 2.00:1 theatrical print. Digitized files may arrive either
still squeezed or already expanded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ffmpeg

SUPERSCOPE_DAR = 2.00


def probe_video(path: str | Path) -> dict[str, Any]:
    """Return basic stream metadata needed for aspect-ratio decisions."""
    p = ffmpeg.probe(str(path))
    v = next(s for s in p["streams"] if s["codec_type"] == "video")
    w, h = int(v["width"]), int(v["height"])

    sar = v.get("sample_aspect_ratio", "1:1")
    if sar in ("0:1", "N/A", None):
        sar = "1:1"
    sn, sd = map(int, sar.split(":"))
    sar_f = sn / sd if sd else 1.0
    dar = (w * sar_f) / h

    return {
        "width": w,
        "height": h,
        "sar": sar_f,
        "dar": dar,
        "fps": eval(v["avg_frame_rate"]),
        "has_audio": any(s["codec_type"] == "audio" for s in p["streams"]),
        "path": str(path),
    }


def classify_superscope(info: dict[str, Any]) -> str:
    """
    Classify the source aspect geometry.

    Returns one of:
      'unsqueezed_2.00'     – pixel DAR already ~2.00 (1.85–2.10 tolerance)
      'squeezed_anamorphic' – SAR ≠ 1 and DAR ~2.00
      'flat_1.85'           – DAR ~1.85, no Superscope squeeze
      'unknown'
    """
    dar = info["dar"]
    sar = info["sar"]

    if abs(sar - 1.0) > 0.02 and abs(dar - SUPERSCOPE_DAR) < 0.10:
        return "squeezed_anamorphic"
    if abs(sar - 1.0) <= 0.02 and abs(dar - SUPERSCOPE_DAR) < 0.10:
        return "unsqueezed_2.00"
    if abs(dar - 1.85) < 0.06:
        return "flat_1.85"
    return "unknown"


def build_desqueeze_filter(
    info: dict[str, Any], target_dar: float = SUPERSCOPE_DAR
) -> tuple[str, bool]:
    """
    Build an FFmpeg filter string that presents the frame at 2.00:1
    without stretching pixels.

    Returns (filter_string, needs_sar_fix)
    """
    kind = classify_superscope(info)

    if kind == "squeezed_anamorphic":
        # Correct SAR so display DAR becomes 2.00; leave pixel grid intact
        scale_factor = target_dar / info["dar"]
        return f"setsar=1,scale=iw*{scale_factor:.6f}:ih,setsar=1", True

    if kind == "unsqueezed_2.00":
        # Already ~2.00 — normalize to exact DAR with symmetric pad
        return (
            f"setsar=1,pad=ceil(iw*{target_dar}/ih/2)*2:ih:(ow-iw)/2:0:black",
            False,
        )

    # flat 1.85 or unknown: do NOT invent Superscope framing
    return "setsar=1", False
