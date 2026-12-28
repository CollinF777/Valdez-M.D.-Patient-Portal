'''
This is how we are going to build our folder of polyp free aka negative images from our datasets
rn the datasets Im using for polyp (Kvasir-SEG, CVC-ClinicDB, ETIS-Larib) only has images with polyps.
We need to measure false alarms and teach the model what nothing being there would look like we need frames without polyps
For now ive found our hyper-kvasir for a dataset like this but im going to try to find more that would work with this. 
You just run it by pointing the script at the correct folders like:
python prepare_negatives.py \
        --source cecum=/path/to/hyper-kvasir/labeled-images/lower-gi-tract/anatomical-landmarks/cecum \
        --source retroflex=/path/to/hyper-kvasir/labeled-images/lower-gi-tract/anatomical-landmarks/retroflex-rectum \
        --source clean=/path/to/hyper-kvasir/labeled-images/lower-gi-tract/quality-of-mucosal-views/bbps-2-3 \
        --per-source 400 --check-against data/kvasir-seg data/cvc-clinicdb --sheet
and it just copies the images into data/normal-images/images which is the layout the rest of the code will expect
It also writes manifest.csv which says where every image came from (for the paper) and review_sheet_*.png thats a contact sheet
of random images so we can make sure no polyp is visible 

--check-against compares each candidate with the polyp images and drops anything that is near duplicates. Plus anything that would
match with smth in the polyp dataset wouldnt be polyp free regardless
'''
from __future__ import annotations

import argparse
import csv
import hashlib
import random
import shutil
import sys
from pathlib import Path

from PIL import Image

ML_DIR = Path(__file__).resolve().parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

# finds all images in a folder
def list_images(folder: Path, recursive: bool = False) -> list[Path]:
    # folder.rglob("*") seaches through the folder and all its subfolders
    it = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

# calculates a uniqueish fingerprint of the files contents so we can look for dupes
def sha256(path: Path) -> str:
    # hashlib.sha256 calculates the SHA-256 hash, hexdigest converts the resulting hash into a readable hexadecimal string
    return hashlib.sha256(path.read_bytes()).hexdigest()

# calculates a difference hash which makes a fingerprint based off the images visual appearance instead of exact contents
def dhash(path: Path) -> int:
    with Image.open(path) as im:
        # LANVZOS is a high quality resizing filter
        small = im.convert("L").resize((9,8), Image.LANCZOS)
    # gets grayscale pixel values and makes them into a list
    px = list(small.getdata())
    bits = 0
    for row in range(8):
        for col in range(8):
            # if the left pixel is brighter than its 1 else 0, bits << 1 shifts the existing binary num left once making room for the resulting bit, | means the result is the new bit
            bits = (bits << 1) | (px[row * 9 + col] > px[row * 9 + col + 1])
    return bits

# measures how different two hashes are, when I took csc311 ong I thought I would never use ts
def hamming(a: int, b: int) -> int:
    # ^ is bitwise XOR, it produces 1 if the two hashes have diff bits
    return bin(a ^ b).count("1")

# helper function for interpeting our dataset folders
def parse_source(spec: str) -> tuple[str, Path]:
    # this for if its smth like kvasir=C:/datasets/Kvasir
    if "=" in spec:
        name, _, path = spec.partition("=")
    else:
        # this just extracts the last part of the folder as the name
        name, path = Path(spec).name, spec
    # expand user replaces a shortcut like ~ with the actual home directory
    folder = Path(path).expanduser()
    if not folder.is_dir():
        raise SystemExit(f"Source folder not found: {folder}")
    return name.strip() or folder.name, folder

# creates a reference databse of image fingerprints so we can later check it it already exists in our dataset
def reference_fingerprints(folders: list[str]) -> tuple[set[str], list[int]]:
    # exact will be for our sha256 hashes and near is for dhashes 
    exact, near = set(), []
    for f in folders:
        base = Path(f)
        # cheks the supplied folder for a subfolder called images or original 
        image_dir = next((c for c in base.iterdir() if c.is_dir() and c.name.lower() in {"images", "original"}), base) if base.is_dir() else None
        if image_dir is None:
            raise SystemExit(f"--check-against folder not found {base}")
        for p in list_images(image_dir):
            exact.add(sha256(p))
            near.append(dhash(p))
    return exact, near

# creates one image containing thumbnails of multiple images for easier manual review
def contact_sheet(paths: list[Path], out: Path, cols: int = 6, thumb: int = 160) -> None:
    rows = (len(paths) + cols - 1) // cols
    # creates a new blank image that will hold all of our thumbnials, the 20s are just seetting the bg to dark grey
    sheet = Image.new("RGB", (cols * thumb, rows * thumb), (20, 20, 20))
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            im = im.convert("RGB")
            # thumbnail keeps the og aspect ratio instead of forcing it into a square
            im.thumbnail((thumb - 4, thumb - 4))
            # this just is deciding where each thumbnail goes in the contact sheet
            sheet.paste(im, ((i % cols) * thumb + 2, (i // cols) * thumb + 2))
    sheet.save(out)

def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", action="append", required=True, help="name=/folder/of/polyp-free/images (repeat for several)")
    p.add_argument("--out", default=str(ML_DIR / "data" / "normal-images"))
    p.add_argument("--per-source", type=int, default=None, help="use at most this many random images from each source (keeps classes balanced)")
    p.add_argument("--check-against", nargs="*", default=[], help="polyp dataset folders; matching images are dropped")
    p.add_argument("--near-distance", type=int, default=4, help="how different (0-64) two images can be and still count as the same picture")
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--sheet", action="store_true", help="write contact sheets of random images for visual checking")
    p.add_argument("--append", action="store_true", help="add to an existing output folder instead of refusing")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    out = Path(args.out)
    image_out = out / "images"
    if image_out.exists() and any(image_out.iterdir()) and not args.append:
        raise SystemExit(f"{image_out} already has images. Use --append to add to it, or choose another --out.")
    image_out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    ref_exact, ref_near = reference_fingerprints(args.check_against) if args.check_against else (set(), [])
    seen = {sha256(p) for p in list_images(image_out)}  

    # kept is for successfully collected images, rows is metadata for csv manifest, dropped for anything rejected
    kept, rows, dropped = [], [], {"duplicate_of_polyp_image": 0, "duplicate_within_sources": 0, "unreadable": 0}
    for spec in args.source:
        label, folder = parse_source(spec)
        candidates = list_images(folder, args.recursive)
        rng.shuffle(candidates)
        taken = 0
        for src in candidates:
            if args.per_source is not None and taken >= args.per_source:
                break
            try:
                digest, fingerprint = sha256(src), dhash(src)
            except Exception:
                dropped["unreadable"] += 1
                continue
            if digest in ref_exact or any(hamming(fingerprint, r) <= args.near_distance for r in ref_near):
                dropped["duplicate_of_polyp_image"] += 1
                continue
            if digest in seen:
                dropped["duplicate_within_sources"] += 1
                continue
            seen.add(digest)
            name = f"{label}__{src.name}"
            # copies image into output dir
            shutil.copy2(src, image_out / name)
            kept.append(image_out / name)
            rows.append({"image": name, "source_label": label, "source_folder": str(folder), "original_name": src.name, "sha256": digest})
            taken += 1
        print(f"  {label}: kept {taken} of {len(candidates)}")

    manifest = out / "manifest.csv"
    new_file = not manifest.exists()
    with open(manifest, "a", newline="") as f:
        w = csv.DictWriter(f, ["image", "source_label", "source_folder", "original_name", "sha256"])
        if new_file:
            w.writeheader()
        w.writerows(rows)

    sheets = []
    if args.sheet and kept:
        sample = rng.sample(kept, min(len(kept), 96))
        for i in range(0, len(sample), 24):
            path = out / f"review_sheet_{i // 24 + 1}.png"
            contact_sheet(sample[i:i + 24], path)
            sheets.append(path)

    print(f"\nWrote {len(kept)} images to {image_out}")
    if any(dropped.values()):
        print("Dropped:", {k: v for k, v in dropped.items() if v})
    if sheets:
        print("Check these by eye for any visible polyp:", *[s.name for s in sheets])
    print("Next: train with --negatives normal-images, and evaluate with --negatives normal-images:test")
    return {"kept": len(kept), "dropped": dropped, "sheets": [str(s) for s in sheets], "manifest": str(manifest)}


if __name__ == "__main__":
    sys.exit(0 if main() else 1)