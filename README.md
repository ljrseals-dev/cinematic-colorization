# Cinematic Film Colorization Studio

**Professional black-and-white film restoration and cinematic colorization pipeline**

A practical, runnable application for converting monochrome footage into realistic, atmospheric color cinema inspired by classic 1970s science-fiction photography (e.g. *Invasion of the Body Snatchers*, 1978).

> **Important:** This is a standalone project. `IanCadle/synth-6k` is a WebGPU PBR texture synthesizer and has **no relevance** to video colorization. This repository does not depend on it.

## Features

- Video import + frame extraction (FFmpeg)
- Frame-by-frame AI colorization (DeOldify Video model)
- Basic temporal smoothing (frame-difference fusion)
- Audio passthrough and original frame-rate preservation
- Cinematic grading presets (1970s Sci-Fi, Film Noir, etc.)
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

## Project Structure

```
cinematic-colorization/
├── README.md
├── LICENSE
├── requirements.txt
├── src/
│   ├── colorize_pipeline.py   # Main CLI pipeline
│   ├── temporal.py            # Temporal smoothing helpers
│   ├── grading.py             # Cinematic LUT / grading presets
│   └── app_gradio.py          # Simple web UI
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
