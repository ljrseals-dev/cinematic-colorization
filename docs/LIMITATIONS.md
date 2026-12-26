# Known Limitations

## Temporal Consistency

The current temporal smoother only blends colors between adjacent frames based on grayscale difference. It does **not**:

- Track object motion with optical flow
- Prevent a brown jacket from shifting hue while the actor moves
- Handle occlusions or fast camera motion robustly

For production-quality consistency, integrate an optical-flow module (e.g. RAFT + color warping) or a research codebase such as FCTCVC.

## Color Accuracy

All automatic colorization is plausible reconstruction, not recovery of original colors. Historical accuracy cannot be guaranteed from monochrome sources alone.

## Performance

- DeOldify video model is memory- and compute-intensive.
- Long-form footage requires streaming / checkpointing (not fully implemented in the baseline).
- CPU mode is usable only for short clips.

## Animation Support

Classic cartoon / cel animation colorization requires different models (line-art preservation, flat color filling). Not present in this release.

## Legal

- DeOldify weights are downloaded at runtime. Verify their license before commercial distribution.
- Outputs should be labeled as “AI-reconstructed colors.”
