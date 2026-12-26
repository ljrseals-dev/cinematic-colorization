# Cinematic Film Colorization Studio

**Professional black-and-white film restoration and cinematic colorization pipeline**

A practical, runnable application for converting monochrome footage into realistic, atmospheric color cinema. Includes specialized support for *Invasion of the Body Snatchers* (1956, Superscope 2.00:1, film-noir aesthetic) and broader 1970s science-fiction looks.

> **Important:** This is a standalone project. `IanCadle/synth-6k` is a WebGPU PBR texture synthesizer and has **no relevance** to video colorization. This repository does not depend on it.

## Features

- Video import + frame extraction (FFmpeg)
- Frame-by-frame AI colorization (DeOldify Video model)
- Basic temporal smoothing (frame-difference fusion)
- Audio passthrough and original frame-rate preservation
- Cinematic grading presets (1970s Sci-Fi, Film Noir, etc.)
- **B&W still → Ken-Burns animation → cinematic LUT pipeline**
- **Superscope 2.00:1 aware pipeline** for *Invasion of the Body Snatchers* (1956)
- 1956 film-noir grading (cool shadows, restrained saturation, grain)
- Export to MP4/H.264 with quality controls
- CLI + simple Gradio UI

## Limitations (Honest)

| Feature                        | Status          | Notes                                      |
|--------------------------------|-----------------|--------------------------------------------|
| Frame colorization             | ✅ Working      | DeOldify Video model                       |
| Audio passthrough              | ✅ Working      | FFmpeg `-c:a copy`                         |
| Basic temporal smoothing       | ⚠️ Partial      | Reduces jumps; not optical-flow propagation|
| True zero-flicker consistency  | ❌ Not present  | Requires FCTCVC / optical-flow diffusion   |
| Semantic object tracking       | ❌ Not present  | Future work                                |
| Animation / cel colorization   | ❌ Not present  | Separate models needed                     |

True optical-flow temporal consistency (FCTCVC, RAFT warping, etc.) requires additional engineering (2–4 weeks) and is not included in this baseline.

## Quick Start

```bash
# 1. Create environment (Python 3.10+)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run colorization
python src/colorize_pipeline.py input_bw.mp4 -o colorized.mp4 \
    --render-factor 21 --temporal-strength 0.3
```

### Gradio UI

```bash
python src/app_gradio.py
```

### B&W Still → Animation → Cinematic LUT

Turn a single black-and-white (or color) photograph into a short cinematic clip with camera motion and period grading:

```bash
python src/bw_anim_lut_pipeline.py input_bw.jpg \
    -o out_frames \
    --frames 48 --fps 24 \
    --look sci_fi_1970s \
    --mp4 cinematic_output.mp4
```

Options:
- `--look teal_orange` or `sci_fi_1970s`
- `--cube path/to/custom.cube` for a real 3D LUT
- `--zoom-end`, `--pan-x`, `--pan-y`, `--grain`, `--vignette`

### Invasion of the Body Snatchers (1956) – Superscope + Noir

Specialized pipeline for the 1956 black-and-white Superscope 2.00:1 release:

```bash
python src/colorize_body_snatchers.py input_1956.mp4 \
    -o body_snatchers_1956_color.mp4 \
    --render-factor 21 --temporal-strength 0.35
```

- Automatically detects squeezed vs unsqueezed Superscope vs flat 1.85
- De-squeezes **without stretching** pixels
- Applies 1956 film-noir grade (cool shadows, warm highlights, restrained saturation)
- Preserves original fps and audio
- Warns and refuses to invent Superscope framing if the source is actually 1.85:1

## Project Structure

```
cinematic-colorization/
├── README.md
├── LICENSE
├── requirements.txt
├── src/
│   ├── colorize_pipeline.py         # DeOldify video colorization CLI
│   ├── colorize_body_snatchers.py   # 1956 Superscope + film-noir pipeline
│   ├── superscope.py                # 2.00:1 detection & non-stretch de-squeeze
│   ├── bw_anim_lut_pipeline.py      # B&W still → Ken-Burns → LUT
│   ├── grading.py                   # Cinematic grading presets
│   └── app_gradio.py                # Simple web UI
├── presets/
│   └── sci_fi_1970s.json      # Example grading profile
├── docs/
│   ├── ARCHITECTURE.md
│   └── LIMITATIONS.md
├── tests/
│   └── test_pipeline_smoke.py
└── samples/                   # Place public-domain test clips here
```

## Cinematic Color Direction

Target look (1970s Science Fiction profile):

- Restrained saturation (60–75 %)
- Warm interior lighting, cool urban shadows
- Natural skin tones (slightly desaturated)
- Preserved film grain
- No neon / cartoon colors
- No color bleeding

## License

MIT License – see `LICENSE`.

DeOldify model weights are downloaded at runtime from their official source. Verify their license before commercial use.

## Attribution

- DeOldify: https://github.com/jantic/DeOldify (Jason Antic)
- FFmpeg
- Optical-flow research references: FCTCVC (Pattern Recognition 2026), ColorSurge, etc.

## Roadmap

1. **Phase 1 (this release)** – DeOldify + FFmpeg + basic smoothing  
2. **Phase 2** – Optical-flow color propagation (RAFT / FCTCVC-style)  
3. **Phase 3** – Reference-frame guidance + scene detection  
4. **Phase 4** – Animation-aware colorization + Panavision-style finishing  

---

*This repository provides a working, reproducible baseline. It does not claim to be a complete professional restoration suite.*

## Model Weights

This repository does **not** redistribute DeOldify model weights.
Weights are fetched at runtime from upstream (`data.deepai.org`).

See [`docs/WEIGHTS_LICENSE.md`](docs/WEIGHTS_LICENSE.md) for the full
license-status inventory.  The repository MIT license covers **source
code only**; the weight files' terms must be verified independently
before commercial use.

SHA-256 digests of the exact artifacts used in acceptance runs are
recorded in `samples/WEIGHTS_MANIFEST.txt` (generated by
`src/fetch_weights.py`).
