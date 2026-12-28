'''
This is going to be our polyp segmentation datasets
The expected layout for the folders is:
1. ml/data/<dataset-name>/images/*.jpg|png|tif
2. ml/data/<dataset-name>/masks/*.jpg|png|tif
Any folder name under data/ works 
'''
from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

IMAGE_DIR_NAMES = ["images", "Original", "original"]
MASK_DIR_NAMES = ["masks", "Ground Truth", "GroundTruth", "ground_truth", "gt"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

'''
This is how we are going to split each of our datasets (if I manage to get access to each of them)
blocks keeps runs of consecutive frames together because frames from the same video sequence look almost
identical and would leak between train and test
'''
DATASET_CONFIG = {
    "kvasir-seg": {"split": "random"},
    "cvc-clinicdb": {"split": "blocks", "block_size": 20},
    "cvc-colondb": {"split": "random"},
    "etis-larib": {"split": "random"},
}
DEFAULT_CONFIG = {"split": "random"}

# train, val, test
SPLIT_FRACTIONS = (0.8, 0.1, 0.1)
SPLIT_NAMES = ("train", "val", "test")

'''
This sorts our files naturally so it looks like:
img1
img2
img10
img20
Instead of:
img1
img10
img2
img20
'''
def natural_key(path: Path):
    # looks scarier than it is, path.stem gets the filename without the extension then splits the filename whenever it encounters digits
    # then it just converts the digit to an int and the string to a lowkcase so we can sort it naturally
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path .stem)]

# Function to search through folder for a subfolder that matches one of the names were looking for
def _find_subdir(base: Path, names: list[str]) -> Path | None:
    lowered = {n.lower() for n in names}
    for child in sorted(base.iterdir()):
        if child.is_dir() and child.name.lower() in lowered:
            return child
    return None

# pairs together original images and their segmentation mask
def find_pairs(root: str | Path, name: str) -> list[tuple[Path, Path]]:
    base = Path(root) / name
    if not base.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {base}")

    image_dir = _find_subdir(base, IMAGE_DIR_NAMES)
    mask_dir = _find_subdir(base, MASK_DIR_NAMES)
    if image_dir is None or mask_dir is None:
        raise FileNotFoundError(f"{base} needs an images folder (one of {IMAGE_DIR_NAMES}) and a masks folder (one of {MASK_DIR_NAMES})")

    # Gets images with supported extensions and sorts them in a natural way i.e. 1->2->10 instead of 1->10->2
    images = sorted((p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS), key=natural_key)
    # makes a dictionary of segmentation masks where the key is the file name without extension and the value is the Path
    masks_by_stem = {p.stem.lower(): p for p in mask_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}

    pairs, missing = [], []
    for img in images:
        stem = img.stem.lower()
        # we have to do this bc if we get a EITS-Larib style dataset then the mask is p<name>
        mask = masks_by_stem.get(stem) or masks_by_stem.get("p" + stem)
        if mask is None:
            missing.append(img.name)
        else:
            pairs.append((img, mask))

    if missing:
        raise FileNotFoundError(f"{len(missing)} images in {image_dir} have no mask in {mask_dir}, e.g. {missing[:3]}")
    if not pairs:
        raise FileNotFoundError(f"No images found in {image_dir}")
    return pairs

# function for images with no polyp (so no masks), used to measure false alarms
def find_images_only(root: str | Path, name: str) -> list[tuple[Path, None]]:
    base = Path(root) / name
    if not base.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {base}")
    image_dir = _find_subdir(base, IMAGE_DIR_NAMES)
    if image_dir is None:
        raise FileNotFoundError(f"{base} needs an images folder (one of {IMAGE_DIR_NAMES})")
    images = sorted((p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS), key=natural_key)
    if not images:
        raise FileNotFoundError(f"No images found in {image_dir}")
    return [(img, None) for img in images]

# originial res RGB image and boolean mask which are all false if theres no mask 
def load_pair(image_path: Path, mask_path: Path | None) -> tuple[Image.Image, np.ndarray]:
    image = Image.open(image_path).convert("RGB")
    if mask_path is None:
        return image, np.zeros((image.height, image.width), dtype=bool)
    mask = Image.open(mask_path).convert("L")
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.NEAREST)
    return image, np.array(mask) > 127

# divides dataset into train, val, test. n is num of imgs, kind is how its divided (random or blocks), seed for reproducable splits, block_size is how many imgs are grouped together with blocks, fractions is percent in train, val, split
def make_splits(n: int, kind: str = "random", seed:  int = 42, block_size: int = 20, fractions: tuple[float, float, float] = SPLIT_FRACTIONS) -> dict[str, list[int]]:
    rng = random.Random(seed)
    # calculates how many images goes into each group
    targets = [round(n * fractions[0]), round(n * fractions[1])]
    targets.append(n - targets[0] - targets[1])

    # if its blocks then we group consecutive images together otherwise they each get their own unit
    if kind == "blocks":
        # we use min incase the final block doesnt have enough images to contain the full block size
        units = [list(range(s, min(s + block_size, n))) for s in range(0, n, block_size)]
    else:
        units = [[i] for i in range(n)]
    rng.shuffle(units)

    # makes output dict i.e. { "train": [], "val": [], "test": []}
    out: dict[str, list[int]] = {k: [] for k in SPLIT_NAMES}
    # fill train, then val, then test
    for unit in units:
        for split, target in zip(SPLIT_NAMES, targets):
            if len(out[split]) < target:
                out[split].extend(unit)
                break
        # first time I ever got to use the fact you can use else on for loops, it executes if it doesnt hit a break so if each split hits their full target then the group goes to testing
        else:
            out["test"].extend(unit)
    # sorts the image indicies in the dict 
    return {k: sorted(v) for k, v in out.items()}

# writes the image filenames for each group into a seperate text file
def write_split_files(root: str | Path, name: str, out_dir: str | Path, seed: int = 42) -> dict[str, Path]:
    pairs = find_pairs(root, name)
    # ** just unpacks the dictonary contents in order to make our new dict 
    cfg = {**DEFAULT_CONFIG, **DATASET_CONFIG.get(name, {})}
    splits = make_splits(len(pairs), cfg["split"], seed, cfg.get("block_size", 20))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split, idx in splits.items():
        path = out_dir / f"{name}_{split}.txt"
        path.write_text("\n".join(pairs[i][0].name for i in idx) + "\n")
        paths[split] = path
    return paths

# the class we use for loading our dataset and turns the images into data our model can learn from 
class PolypDataset(Dataset):
    # sets up dataset and decides which images to use
    def __init__(self, root: str | Path, name: str, split: str = "train", img_size: int = 352, augment: bool = False, seed: int = 42, limit: int | None = None, negatives: bool = False):
        if split not in (*SPLIT_NAMES, "all"):
            raise ValueError(f"split must be one of train, val, test, all (got {split!r})")
        self.name, self.split, self.img_size, self.augment = name, split, img_size, augment

        pairs = find_images_only(root, name) if negatives else find_pairs(root, name)
        self.negatives = negatives
        # if split is al that just means load every image-mask pair without seperating them into train, test, val groups
        if split != "all":
            cfg = {**DEFAULT_CONFIG, **DATASET_CONFIG.get(name, {})}
            idx = make_splits(len(pairs), cfg["split"], seed, cfg.get("block_size", 20))[split]
            pairs = [pairs[i] for i in idx]
        if limit:
            pairs = pairs[:limit]
        self.pairs = pairs
        self.color_jitter = T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03)

    # used to tell pytorch how many samples are in the dataset
    def __len__(self) -> int:
        return len(self.pairs)

    # messes with images randomly so model isnt always looking at the same thing
    def _transform(self, image: Image.Image, mask: Image.Image):
        size = [self.img_size, self.img_size]
        if self.augment:
            # this randomly determines which rectangular portion of the image to crop. i is the top, j is the left, h and w is height and width
            i, j, h, w = T.RandomResizedCrop.get_params(image, scale=(0.7, 1.0), ratio=(0.85, 1.18))
            image = TF.resized_crop(image, i, j, h, w, size, interpolation=T.InterpolationMode.BILINEAR)
            mask = TF.resized_crop(mask, i, j, h, w, size, interpolation=T.InterpolationMode.NEAREST)
            if random.random() < 0.5:
                image, mask = TF.hflip(image), TF.hflip(mask)
            if random.random() < 0.5:
                image, mask = TF.vflip(image), TF.vflip(mask)
            k = random.randint(0, 3)
            if k:
                image, mask = TF.rotate(image, 90*k, expand=False), TF.rotate(mask, 90*k, expand=False)
            image = self.color_jitter(image)
        else:
            image = TF.resize(image, size, interpolation=T.InterpolationMode.BILINEAR)
            mask = TF.resize(mask, size, interpolation=T.InterpolationMode.NEAREST)
        return image, mask

    # loads up an image and its mask
    def __getitem__(self, i: int) -> dict:
        image_path, mask_path = self.pairs[i]
        image = Image.open(image_path).convert("RGB")
        if mask_path is None:
            mask = Image.new("L", image.size, 0)
        else: 
            # L is grayscale
            mask = Image.open(mask_path).convert("L")
            if mask.size != image.size:
                mask = mask.resize(image.size, Image.NEAREST)
        
        image, mask = self._transform(image, mask)

        image_t = TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD)
        mask_t = torch.from_numpy((np.array(mask) > 127).astype(np.float32)).unsqueeze(0)
        return {"image": image_t, "mask": mask_t, "name": image_path.name, "dataset": self.name}

# Undoes ImageNet normalisation so a (3,H,W) tensor can be viewed as an image
def denormalize(image: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=image.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=image.device).view(3, 1, 1)
    return (image * std + mean).clamp(0, 1)