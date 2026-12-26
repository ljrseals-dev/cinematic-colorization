#!/usr/bin/env python3
"""
Fetch DeOldify weights with SHA-256 recording.

Does NOT redistribute weights — downloads from upstream at runtime.
Records digests so the exact artifacts used are auditable.

Usage
-----
  python src/fetch_weights.py
  python src/fetch_weights.py --dest /path/to/models
  python src/fetch_weights.py --manifest samples/WEIGHTS_MANIFEST.txt
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys
import urllib.request

WEIGHTS = {
    "ColorizeVideo_gen.pth": "https://data.deepai.org/deoldify/ColorizeVideo_gen.pth",
    # Artistic model is optional; uncomment if needed:
    # "ColorizeArtistic_gen.pth": "https://data.deepai.org/deoldify/ColorizeArtistic_gen.pth",
}

DEFAULT_DEST = pathlib.Path("/tmp/DeOldify/models")


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, url: str, dest: pathlib.Path) -> pathlib.Path:
    out = dest / name
    if out.exists() and out.stat().st_size > 0:
        digest = sha256(out)
        print(f"[skip] {name} exists  sha256={digest}")
        return out

    print(f"[fetch] {name} <- {url}")
    print("        (this may take several minutes; ~800 MB)")
    try:
        urllib.request.urlretrieve(url, out)
    except Exception as exc:
        print(f"[error] download failed: {exc}", file=sys.stderr)
        if out.exists():
            out.unlink()
        raise
    digest = sha256(out)
    print(f"[done]  {name}  size={out.stat().st_size}  sha256={digest}")
    return out


def write_manifest(
    dest: pathlib.Path,
    weights: dict[str, str],
    manifest_path: pathlib.Path,
) -> None:
    lines = []
    for name, url in weights.items():
        p = dest / name
        if p.exists():
            lines.append(f"{sha256(p)}  {name}  {url}")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("\n".join(lines) + "\n")
    print(f"[manifest] wrote {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch DeOldify weights with checksums")
    parser.add_argument(
        "--dest",
        type=pathlib.Path,
        default=DEFAULT_DEST,
        help=f"Directory to store weights (default: {DEFAULT_DEST})",
    )
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=pathlib.Path("samples/WEIGHTS_MANIFEST.txt"),
        help="Path for the SHA-256 manifest",
    )
    args = parser.parse_args()

    args.dest.mkdir(parents=True, exist_ok=True)

    for name, url in WEIGHTS.items():
        fetch(name, url, args.dest)

    write_manifest(args.dest, WEIGHTS, args.manifest)


if __name__ == "__main__":
    main()
