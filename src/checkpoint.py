#!/usr/bin/env python3
"""Simple frame-level checkpoint / resume for long video jobs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Checkpoint:
    def __init__(self, work_dir: str | Path, total_frames: int):
        self.dir = Path(work_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta = self.dir / "meta.json"
        self.total = total_frames
        if not self.meta.exists():
            self._write_meta(0)

    def _write_meta(self, done: int) -> None:
        self.meta.write_text(
            json.dumps({"done": done, "total": self.total}, indent=2)
        )

    def last_index(self) -> int:
        data = json.loads(self.meta.read_text())
        return int(data.get("done", 0))

    def save(self, frame_idx: int, color_frame: np.ndarray) -> None:
        path = self.dir / f"frame_{frame_idx:08d}.npz"
        np.savez_compressed(path, img=color_frame)
        self._write_meta(frame_idx + 1)

    def load(self, frame_idx: int) -> np.ndarray | None:
        path = self.dir / f"frame_{frame_idx:08d}.npz"
        if path.exists():
            return np.load(path)["img"]
        return None

    def has_any(self) -> bool:
        return any(self.dir.glob("frame_*.npz"))
