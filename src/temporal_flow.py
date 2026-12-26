#!/usr/bin/env python3
"""
Optical-flow temporal consistency for video colorization.

Strategy
--------
1. Colorize frame N with the base model.
2. Warp the previous colored frame into frame N's geometry via RAFT flow.
3. Fuse warped color with model color using structure-based confidence.
4. Anchor every K frames to limit drift.

This is a genuine flow-based method, not a pixel-difference heuristic.
It reduces flicker but does not guarantee zero flicker.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch


class OpticalFlowTemporal:
    def __init__(
        self,
        device: str | None = None,
        anchor_every: int = 24,
        fusion_strength: float = 0.55,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.anchor_every = max(1, anchor_every)
        self.fusion = float(np.clip(fusion_strength, 0.0, 1.0))
        self._raft = None
        self.prev_gray: np.ndarray | None = None
        self.prev_color: np.ndarray | None = None

    def _load_raft(self) -> None:
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

        self._raft = (
            raft_small(weights=Raft_Small_Weights.DEFAULT).to(self.device).eval()
        )

    @torch.no_grad()
    def flow(self, gray_prev: np.ndarray, gray_curr: np.ndarray) -> np.ndarray:
        """Return optical flow (2, H, W) from prev → curr."""
        if self._raft is None:
            self._load_raft()

        # Normalize to [-1, 1] and make 3-channel
        a = torch.from_numpy(gray_prev).float()[None, None].repeat(1, 3, 1, 1)
        b = torch.from_numpy(gray_curr).float()[None, None].repeat(1, 3, 1, 1)
        a = (a / 255.0) * 2 - 1
        b = (b / 255.0) * 2 - 1
        a = a.to(self.device)
        b = b.to(self.device)

        flows = self._raft(a, b)
        return flows[-1][0].cpu().numpy()  # (2, H, W)

    def warp_color(self, color_prev: np.ndarray, flow: np.ndarray) -> np.ndarray:
        h, w = flow.shape[1:]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        map_x = (xx + flow[0]).astype(np.float32)
        map_y = (yy + flow[1]).astype(np.float32)
        return cv2.remap(
            color_prev,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def fuse(
        self,
        model_color: np.ndarray,
        warped_prev: np.ndarray,
        gray_curr: np.ndarray,
    ) -> np.ndarray:
        """Confidence-weighted blend of model output and flow-warped previous color."""
        gray_prev_w = cv2.cvtColor(warped_prev, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray_curr, gray_prev_w).astype(np.float32) / 255.0
        conf = np.clip(1.0 - diff * 2.5, 0.0, 1.0) * self.fusion

        out = (
            model_color.astype(np.float32) * (1.0 - conf[..., None])
            + warped_prev.astype(np.float32) * conf[..., None]
        )
        return np.clip(out, 0, 255).astype(np.uint8)

    def process_frame(
        self, idx: int, gray: np.ndarray, model_color: np.ndarray
    ) -> np.ndarray:
        """Process one frame; returns temporally stabilized color."""
        if self.prev_gray is None or idx % self.anchor_every == 0:
            self.prev_gray = gray
            self.prev_color = model_color
            return model_color

        f = self.flow(self.prev_gray, gray)
        warped = self.warp_color(self.prev_color, f)
        fused = self.fuse(model_color, warped, gray)

        self.prev_gray = gray
        self.prev_color = fused
        return fused

    def reset(self) -> None:
        self.prev_gray = None
        self.prev_color = None
