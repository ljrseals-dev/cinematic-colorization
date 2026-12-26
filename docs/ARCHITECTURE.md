# Architecture

## Overview

```
Input Video
    │
    ▼
┌──────────────┐
│  FFmpeg      │  Extract frames + probe fps / audio
│  Decode      │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  DeOldify    │  Frame-by-frame colorization
│  Video Model │  (ColorizeVideo_gen.pth)
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  Temporal    │  Basic frame-difference fusion
│  Smoothing   │  (heuristic only)
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  Grading     │  1970s Sci-Fi / Noir / etc. presets
│  Layer       │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  FFmpeg      │  Re-encode + audio passthrough
│  Encode      │
└──────┬───────┘
       │
       ▼
Output Video
```

## Design Decisions

1. **Standalone** – No dependency on synth-6k (WebGPU PBR texture tool).
2. **DeOldify as base** – Most mature open-source video colorizer with community support.
3. **No optical flow in v1** – True temporal consistency requires FCTCVC / RAFT integration (future phase).
4. **Audio passthrough** – Always preserve original audio stream when present.
5. **CPU fallback** – Possible but slow; GPU strongly recommended.

## Future Extensions

- Optical-flow color warping (RAFT / GMFlow)
- Reference-frame color propagation
- Scene-boundary detection (PySceneDetect)
- Animation / cel-aware colorization
- OpenColorIO color management
