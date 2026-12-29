'''
Measures our trained model on held out images 

For validation images (used to choose a low confidence threshold)
python evaluate.py --weights weights/<run>/best.pt --test-on kvasir-seg:val --out-dir results/<run>/val

For untouched test images as well as a different dataset the model never saw and polyp free imgs
python evaluate.py --weights weights/<run>/best.pt --test-on kvasir-seg:test etis-larib:all --negatives normal-images:all --out-dir results/<run>/test

We measure everything the way the portal will run it so full size img in and same mask and confidence out

Findings are scored per img, fora finding to be correct it needs one of the following:
- the img has a polyp, a polyp is detected, and the outline overlaps the true polyp with IoU >= --iout-correct
- the image has no polyp and non is detected 
The public polyp datasets we are using only has imgs with polyps so false alarms can be measured if --negatives is passed otherwise specificity is unknown 
and results could look better than they are

This script also writes per_image.csv and summary.json to --out-dir
'''
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from calibration import ece_binned
from datasets import PolypDataset, load_pair
from inference import Predictor

ML_DIR = Path(__file__).resolve().parent
CSV_FIELDS = ["dataset", "name", "is_positive", "gt_area_frac", "detected", "confidence", "pred_area_frac", "max_prob", "dice", "iou", "correct", "processing_ms"]

# helper function that splits a string into a name and dataset split
def parse_spec(spec: str, default_split: str = "test") -> tuple[str, str]:
    name, _, split = spec.partition(":")
    return name, split or default_split

# calculates dice score and iou (see metrics for more details), pred is predicted seg mask, gt is ground truth (correct) masl
def dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    # calculates how many pixels overlap, & is bitwise AND
    inter = float((pred & gt).sum())
    # calculates total positive pixels in each mask
    p, g = float(pred.sum()), float(gt.sum())
    # dice = (2 x intersection) / (prediction + ground truth)
    dice = 2 * inter / (p + g) if p + g > 0 else float("nan")
    # iou = intersection / union 
    iou = inter / (p + g - inter) if p + g - inter > 0 else float("nan")
    return dice, iou

# function to determine if a models findings should be considered correct
def finding_correct(is_positive: bool, detected: bool, iou: float, iou_correct: float) -> bool:
    if is_positive:
        return bool(detected and iou >= iou_correct)
    return not detected 

'''
This is our 05% confidence interval for the mean
Basically its estimating how reliable the models avg score is by repeatedly creating new samples from your existing results
and calculating the avg of each sample (bootstrapping)
ex:
dice scores = [0.80, 0.85, 0.90, 0.75, 0.88]
We raandomly select five scores from the og list, its fine if a score is selected more than once or not at all
Then calculate the avg of those 5m repeat this n times and collect all the averages and sort them
Then find the 2.5th and 97.5th percentiles to create the estimated confidence interval
'''
def bootstrap_ci(values, n: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    # filter out any NaN values
    v = np.asarray([x for x in values if not math.isnan(x)], dtype=float)
    # bootstrapping requrires at least two valid observations 
    if len(v) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    '''
    rng.integers(0, len(v), size=(n, len(v))) generates random int indices that refer to positions inside v so 0 is the lowest and len(v)
        is the upper bound (exclusive) while size=(n, len(v)) creates a two dimensional array with n rows and len(v) columns
    the v[] with all that inside uses those random indices to retrieve the corresponding values from the og array
    then .mean(axis=1) calculates the mean across each row rather than down each column 
    So our result is an array with n diff means 
    '''
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    # this calculates the lower and upper bounds of the confidence interval creating our 95% bootstap ci 
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))

# calculates the avg of the valid metric values, obtains the 95% ci, and puts results in a dict
def _stat(values, n_boot, seed) -> dict:
    v = [x for x in values if not math.isnan(x)]
    lo, hi = bootstrap_ci(v, n_boot, seed)
    return {"mean": float(np.mean(v)) if v else float("nan"), "ci95": [lo, hi], "n": len(v)}

# puts all eval results and combines them into an overall performance report
def summarize(rows: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    # images that contain polyps 
    pos = [r for r in rows if r["is_positive"]]
    # images without polyps 
    neg = [r for r in rows if not r["is_positive"]]
    out = {"n_images": len(rows), "n_polyp": len(pos), "n_polyp_free": len(neg)}
    if pos:
        out["dice"] = _stat([r["dice"] for r in pos], n_boot, seed)
        out["iou"] = _stat([r["iou"] for r in pos], n_boot, seed)
        out["sensitivity"] = _stat([float(r["detected"]) for r in pos], n_boot, seed)
    if neg:
        out["specificity"] = _stat([float(not r["detected"]) for r in neg], n_boot, seed)
    out["finding_correct"] = _stat([float(r["correct"]) for r in rows], n_boot, seed)
    out["mean_confidence"] = float(np.mean([r["confidence"] for r in rows])) if rows else float("nan")
    if rows:
        conf = torch.tensor([r["confidence"] for r in rows])
        ok = torch.tensor([float(r["correct"]) for r in rows])
        out["image_ece"] = ece_binned(conf, ok, n_bins=10)["ece"]
    return out

# runs our model against a dataset and records the results for every image
def evaluate_dataset(predictor: Predictor, name: str, split: str, root, seed: int, iou_correct: float, negatives: bool = False, limit: int | None = None) -> list[dict]:
    ds = PolypDataset(root, name, split, predictor.img_size, False, seed, limit, negatives=negatives)
    rows = []
    for image_path, mask_path, in ds.pairs:
        image, gt = load_pair(image_path, mask_path)
        is_positive = bool(gt.any())
        pred = predictor.predict(image, with_heatmap=False)
        dice, iou = dice_iou(pred.mask, gt) if is_positive else (float("nan"), float("nan"))
        rows.append({
            "dataset": f"{name}:{split}", "name": image_path.name, "is_positive": is_positive,
            "gt_area_frac": float(gt.mean()), "detected": pred.detected, "confidence": pred.confidence,
            "pred_area_frac": pred.details["area_fraction"], "max_prob": pred.details["max_prob"],
            "dice": dice, "iou": iou, "correct": finding_correct(is_positive, pred.detected, iou, iou_correct),
            "processing_ms": pred.details["processing_ms"],
        })
    return rows

def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--test-on", nargs="+", default=None, help="name[:split] ... (default: test split of the first training dataset)")
    p.add_argument("--negatives", nargs="*", default=[], help="name[:split] of folders with polyp-free images (no masks)")
    p.add_argument("--data-root", default=str(ML_DIR / "data"))
    p.add_argument("--out-dir", default=None)
    p.add_argument("--iou-correct", type=float, default=0.5, help="IoU needed for a detection to count as correct")
    p.add_argument("--min-area-frac", type=float, default=None, help="smallest predicted area (fraction of the image) that counts as a polyp. Use the same value in the service (MIN_POLYP_AREA_FRAC)")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=None, help="only the first N images per set (debugging)")
    args = p.parse_args(argv)

    weights = Path(args.weights)
    extra = {} if args.min_area_frac is None else {"min_area_frac": args.min_area_frac}
    predictor = Predictor.from_checkpoint(weights, device=args.device, **extra)
    meta = predictor.meta
    seed, train_on = meta.get("seed", 42), meta.get("train_on", [])
    trained_negatives = meta.get("negatives", [])  
    out_dir = Path(args.out_dir) if args.out_dir else ML_DIR / "results" / weights.parent.name / "eval"

    # * unpacks the tuple returned by parse_spec, specs determines which datasets to evaluate
    specs = [(*parse_spec(s), False) for s in (args.test_on or [f"{train_on[0]}:test"])]
    specs += [(*parse_spec(s, "all"), True) for s in args.negatives]
    # never score the model on images it trained on
    for name, split, _ in specs: 
        if name in train_on + trained_negatives and split in ("train", "all"):
            raise SystemExit(f"Refusing to evaluate on {name}:{split}: the model was trained on those images. Use {name}:test.")

    calibrated = (weights.parent / "calibration.json").exists()
    if not calibrated:
        print("NOTE: no calibration.json next to the weights, so confidences are uncalibrated. Run calibration.py first.")

    rows, summary = [], {}
    for name, split, neg in specs:
        print(f"Evaluating {name}:{split}{' (polyp-free)' if neg else ''} ...")
        part = evaluate_dataset(predictor, name, split, args.data_root, seed, args.iou_correct, neg, args.limit)
        rows += part
        summary[f"{name}:{split}"] = summarize(part, args.bootstrap)

    summary_all = summarize(rows, args.bootstrap)
    result = {"weights": str(weights), "model_version": predictor.version, "train_on": train_on, "negatives_in_training": trained_negatives, "seed": seed, "temperature": predictor.temperature, "calibrated": calibrated, "iou_correct": args.iou_correct, "min_area_frac": predictor.min_area_frac, "datasets": summary, "all": summary_all}

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, CSV_FIELDS)
        w.writeheader()
        for r in rows:
            # 6g is 6 significant digits 
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    # makes a JSON file containing the complete result dict
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))

    # formatting heloer 
    def fmt(s):
        return "   n/a        " if not s else f"{s['mean']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]"

    print(f"\nModel {predictor.version}  (temperature {predictor.temperature:.2f}, {'calibrated' if calibrated else 'UNCALIBRATED'})")
    print(f"{'dataset':<26}{'n':>5}  {'Dice':<22}{'IoU':<22}{'sensitivity':<22}{'specificity'}")
    for key, s in summary.items():
        print(f"{key:<26}{s['n_images']:>5}  {fmt(s.get('dice')):<22}{fmt(s.get('iou')):<22}{fmt(s.get('sensitivity')):<22}{fmt(s.get('specificity'))}")
    print(f"\nWrote {out_dir / 'per_image.csv'} and {out_dir / 'summary.json'}")
    return result


if __name__ == "__main__":
    main()