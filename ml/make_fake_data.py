'''
Makes fake polyp images (red blob textured background) to check if the pipeline works
Make sure the results for this is never actually being used or reported

python make_fake_data.py --root data --name synthetic --n 60
'''
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

# layout='standard' means itll be in the form -> images/ + masks/ and layout='clinicdb' -> Original/ + Ground Truth/
def make_dataset(root: str | Path, name: str = "synthetic", n: int = 40, size: int = 96, seed: int = 0, layout: str = "standard") -> Path:
    rng = np.random.default_rng(seed)
    base = Path(root) / name
    img_dir, mask_dir, ext = (base / "images", base / "masks", ".png") if layout == "standard" else (base / "Original", base / "Ground Truth", ".tif")
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    # creates two 2d arrays that will represent the coordinates of every pixel
    yy, xx = np.mgrid[0:size, 0:size]
    # generates each image
    for i in range(1, n + 1):
        noise = rng.normal(0.45, 0.08, (size, size, 3))
        bg = np.asarray(Image.fromarray((noise.clip(0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3)), dtype=np.float32) / 255
        cx, cy = rng.integers(size * 0.25, size * 0.75, 2)
        rx, ry = rng.integers(size // 10, size // 4, 2)
        blob = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1
        img = bg.copy()
        img[blob] = img[blob] * 0.3 + np.array([0.85, 0.25, 0.25]) * 0.7
        stem = str(i) if layout == "clinicdb" else f"img_{i:03d}"
        Image.fromarray((img.clip(0, 1) * 255).astype(np.uint8)).save(img_dir / f"{stem}{ext}")
        Image.fromarray((blob * 255).astype(np.uint8)).save(mask_dir / f"{stem}{ext}")
    return base

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent / "data"))
    ap.add_argument("--name", default="synthetic")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--size", type=int, default=96)
    args = ap.parse_args()
    print("Wrote", make_dataset(args.root, args.name, args.n, args.size))