#!/usr/bin/env bash
# run_acceptance.sh — produces real acceptance evidence for cinematic-colorization
set -euo pipefail

CLIP="samples/pd_test_clip.mp4"
DURATION=45

mkdir -p samples

# ---------- 1. ENVIRONMENT ----------
if [ ! -d ".venv" ]; then
  python -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q -r requirements.txt

# ---------- 1b. FETCH WEIGHTS (auditable) ----------
echo "[weights] fetching DeOldify weights + recording SHA-256 ..."
python src/fetch_weights.py --manifest samples/WEIGHTS_MANIFEST.txt || echo "weight fetch failed (network?)"
pip install -q yt-dlp || true

# ---------- 2. FETCH PUBLIC-DOMAIN CLIP ----------
# IMPORTANT: replace SOURCE_URL with an archive.org item you have VERIFIED is public domain.
SOURCE_URL="${SOURCE_URL:-}"
if [ -z "$SOURCE_URL" ]; then
  echo "ERROR: set SOURCE_URL to a verified public-domain archive.org item URL"
  echo "  e.g. export SOURCE_URL='https://archive.org/details/<VERIFIED-ITEM>'"
  exit 1
fi

if [ ! -f "$CLIP" ]; then
  echo "[fetch] downloading from $SOURCE_URL ..."
  yt-dlp -f "best[height<=480]" \
    --download-sections "*00:00-00:${DURATION}" \
    -o "samples/pd_test_clip.%(ext)s" \
    "$SOURCE_URL" || true
  # Normalize whatever extension yt-dlp produced
  RAW=$(ls samples/pd_test_clip.* 2>/dev/null | grep -v '\.mp4$' | head -n1 || true)
  if [ -n "$RAW" ] && [ -f "$RAW" ]; then
    ffmpeg -y -i "$RAW" -c copy "$CLIP"
    rm -f "$RAW"
  fi
fi

if [ ! -f "$CLIP" ]; then
  echo "ERROR: clip was not created at $CLIP"
  exit 1
fi

# Record provenance
cat > samples/SOURCES.md <<EOF
# samples/SOURCES.md

| File | Source | License | Notes |
|---|---|---|---|
| pd_test_clip.mp4 | $SOURCE_URL | Public Domain (verify on item page) | ${DURATION}s excerpt |

Downloaded: $(date -u +%Y-%m-%dT%H:%M:%SZ)
EOF

# ---------- 3. RUN PIPELINES ----------
echo "[run] baseline (no temporal consistency) ..."
python src/colorize_pipeline.py "$CLIP" \
  -o samples/out_baseline.mp4 \
  --render-factor 21 --temporal-strength 0.0 || echo "baseline run failed (check DeOldify weights)"

echo "[run] temporal smoothing (heuristic) ..."
python src/colorize_pipeline.py "$CLIP" \
  -o samples/out_flow.mp4 \
  --render-factor 21 --temporal-strength 0.55 || echo "flow run failed"

echo "[run] Body Snatchers 1956 path (Superscope + noir) ..."
python src/colorize_body_snatchers.py "$CLIP" \
  -o samples/out_body_snatchers.mp4 \
  --render-factor 21 --temporal-strength 0.35 || echo "body_snatchers run failed"

# CPU fallback verification (one short pass) — optional, may be slow
echo "[run] CPU fallback check (may be slow) ..."
CUDA_VISIBLE_DEVICES="" python src/colorize_pipeline.py "$CLIP" \
  -o samples/out_cpu.mp4 \
  --render-factor 12 --temporal-strength 0.3 || echo "CPU run skipped/failed"

# ---------- 4. BEFORE/AFTER VISUAL EVIDENCE ----------
if [ -f samples/out_body_snatchers.mp4 ]; then
  echo "[evidence] split-screen comparison ..."
  ffmpeg -y -i "$CLIP" -i samples/out_body_snatchers.mp4 \
    -filter_complex \
      "[0:v]scale=640:-1,pad=1280:ih:0:0:black[a];\
       [1:v]scale=640:-1,pad=1280:ih:640:0:black[b];\
       [a][b]hstack=inputs=2" \
    -c:v libx264 -crf 18 samples/compare_split.mp4 || true

  echo "[evidence] contact sheet ..."
  ffmpeg -y -i samples/out_body_snatchers.mp4 \
    -vf "fps=0.5,scale=320:-1,tile=4x2" \
    -frames:v 1 samples/contact_sheet.png || true
fi

# ---------- 5. ACCEPTANCE METRICS ----------
for pair in "baseline:out_baseline.mp4" "flow:out_flow.mp4" "body_snatchers:out_body_snatchers.mp4"; do
  name="${pair%%:*}"
  file="${pair##*:}"
  if [ -f "samples/$file" ]; then
    echo "[test] $name metrics ..."
    python tests/test_acceptance.py "$CLIP" "samples/$file" \
      > "samples/acceptance_metrics_${name}.json" || true
  fi
done

# ---------- 6. SUMMARY ----------
echo ""
echo "=========================================="
echo "EVIDENCE SUMMARY"
echo "=========================================="
for f in samples/acceptance_metrics_*.json; do
  [ -f "$f" ] || continue
  echo "--- $f ---"
  cat "$f"
  echo ""
done
echo "Files produced:"
ls -lh samples/ || true
echo ""
echo "Next: git checkout -b evidence/acceptance-run"
echo "      git add samples/ && git commit -m 'Add PD acceptance evidence'"
