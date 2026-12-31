'''
Time for the classic Collin wall of text jumpscare
tbh idk how useful this will be for general understanding purposes
this is more so I can look back at this for the paper and know what the hell
I was thinking cuz its late rn and im running on minimal sleep so ggs

Theres three different things to consider to determine how good a heatmap actually is
and the overlap with the polyp only answers one of them so make sure u write about this:

1. Localization: Does the heatmap point at the real polyp?
    - pointing hit: the hottest pixel lies inside the true polyp
    - energy ratio: share of heat inside the polyp, divided by the polyp's share of the image
    - heat IoU: overlap of the hottest region (heat >= 0.5) with the true polyp
    High localization doesnt show that the model uses that region, a model could look at the right place for the wrong reason

2. Faithfulness: Does the model actually depend on the heatmap highlights?
    - deletion gain: hide the hottest pixels first and track the models polyp score. A faithful heatmap makes the score
        fall faster than hiding pixels in random order. Gain = AUC(random) - AUC(heatmap), above 0 is good. AUC here is area under the curve,
        its measuring how quickly the models polyp score decreases as you progessively hide parts of the image
    - insertion gain: start from a blank image and reveal the hottest pixels first. Gain = AUC(heatmap) - AUC(random).

3. Sanity Check: Does the heatmap change when the models learned weights are destoryed>
    - randomization correlation: correlation between the trained models heatmap and one from the same architecture with random weights. Close to 
        1 means the heatmap mostly reflects the image and not the model

Methods (--method). Basically what the heatmap is will decide what these numbers mean:
    - probability: the models own polyp probability per pixel (what the portal is gonna show by default). It is an output, not an explanatio, so 
        localization restates segmentation quality and the faithfulness checks are circular
    - gradcam: Seg-Grad-CAM at --cam-layer. At the default last decoder layer ("up1") it reproduces the output map since at deeper layers it could come out blank
    - ig (Integrated Gradients): which input pixels drive the polyp score. A real attribution so the faitfhulness checks are informative. 

Only polyp images the model detects are scored since there is no heatmap otherwise.
Runs about 25 forward passes so use --limit on a CPU as needed

python explain_eval.py --weights weights/<run>/best.pt --datasets kvasir-seg:test etis-larib:all --out-dir results/<run>/explain
'''
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from datasets import PolypDataset
from evaluate import bootstrap_ci
from explain import DEFAULT_CAM_LAYER, GradCAM, integrated_gradients
from inference import Predictor
from model import ResNetUNet

ML_DIR = Path(__file__).resolve().parent
FIELDS = ["dataset", "name", "pointing_hit", "energy_in_polyp", "energy_ratio", "heat_iou", "deletion_auc", "deletion_auc_random", "deletion_gain", "insertion_auc", "insertion_auc_random", "insertion_gain", "randomization_corr"]

# below is the localization stuff talked about in the big comment above
# function to tell us how well the models explanation heatmap lines up with the actual polyp location (ground truth mask)
def localization_metircs(heat: np.ndarray, gt: np.ndarray, iou_threshold: float = 0.5) -> dict:
    nan = float("nan")
    total = float(heat.sum())
    '''
    finds the hottest pixel 
    np.argmax(heat) finds index of largest value in the flattened array 
    the np.unravel_index(..., heat.shape) converts the flattened index back into the original row and column coords
    '''
    peak = np.unravel_index(int(np.argmax(heat)), heat.shape)
    # calculates what percent of the heatmaps total importance falls inside the actual polyp
    energy = float(heat[gt].sum()) / total if total > 0 else nan
    # bool mask to find which pixels are important
    hot = heat >= iou_threshold
    # union aka stuff in hot or gt which we need for IoU
    union = float((hot | gt).sum())
    return {
        "pointing_hit": bool(gt[peak]),
        "energy_in_polyp": energy,
        "energy_ratio": energy / float(gt.mean()) if total > 0 and gt.any() else nan,
        "heat_iou": float((hot & gt).sum()) / union if union > 0 else nan,
    }

# next couple functions are for the faithfulness part of the big comment
# creates an ordered list of pixel indices, starting with pixels that have the highest heatmap values
def order_pixels(heat: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    # converts the heatmap into a one-dimensional tensor
    flat = heat.flatten()
    # adds a tiny raandom number to break ties when multiple pxs have the exact same heatmap value
    key = flat + torch.rand(flat.numel(), generator=generator) * 1e-6
    return torch.argsort(key, descending=True)

# calculates area under a prediction-score curve
def auc(fractions: np.ndarray, scores: np.ndarray) -> float:
    # the math part is using the trapezodial rule to approximate the area under the curve, might be in the paper might not be idk
    return float(np.trapezoid(scores, fractions)) if hasattr(np, "trapezoid") else float(np.trapz(scores, fractions))

# creates modified versions of the original img, sends them through the model and collects resulting pred scores
def perturbation_scores(score_fn, x: torch.Tensor, order: torch.Tensor, steps: int, mode: str) -> np.ndarray:
    c, h, w = x.shape[1:]
    flat = x.reshape(1, c, h*w)
    batch = []
    # loop is determining how many pixels to modify at each step
    for k in range(steps + 1):
        n = round(k / steps * h * w)
        idx = order[:n]
        # deletion experiment see big comment
        if mode == "deletion":
            # creates copy of img
            xp = flat.clone()
            # sets all selected pixel pos to zero accross all color channels
            xp[..., idx] = 0
        # insertion mode see big comment
        else:
            xp = torch.zeros_like(flat)
            xp[..., idx] = flat[..., idx]
        batch.append(xp.reshape(1, c, h, w))
    # combines all modified imgs and evaluates them
    return score_fn(torch.cat(batch)).cpu().numpy()

# runs the compelete insertion and deletion stuff then compares heatmap guided pixel selection against random pixel selection and calculates final metrics
def faithfulness_metrics(score_fn, x, heat, steps: int, random_trials: int, seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    # creates all quarter numbers so 0.0, 0.25, 0.5, 0.75, 1.0
    fractions = np.linspace(0, 1, steps + 1)
    # get the original model score
    full = float(score_fn(x)[0])
    if not full > 0:
        return {k: float("nan") for k in ("deletion_auc", "deletion_auc_random", "deletion_gain", "insertion_auc", "insertion_auc_random", "insertion_gain")}

    # helper function to simplify our calculations, runs auc and divides by full to make it relative to og pred
    def curve(order, mode):
        return auc(fractions, perturbation_scores(score_fn, x, order, steps, mode) / full)

    guided = order_pixels(heat, gen)
    rand_orders = [torch.randperm(heat.numel(), generator=gen) for _ in range(random_trials)]
    out = {"deletion_auc": curve(guided, "deletion"), "insertion_auc": curve(guided, "insertion"), "deletion_auc_random": float(np.mean([curve(o, "deletion") for o in rand_orders])), "insertion_auc_random": float(np.mean([curve(o, "insertion") for o in rand_orders]))}
    out["deletion_gain"] = out["deletion_auc_random"] - out["deletion_auc"]
    out["insertion_gain"] = out["insertion_auc"] - out["insertion_auc_random"]
    return out

# below function is the sanity check part
# calculates pearson correlation coefficent between two sensors, used to meaure how closely two outputs correspond to each other
def correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    # check for 0 standard deviation (all same values)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    # stack combines the two tensors into one two dimensional tensor, [0,1] extracts the correlation between the first and second tensors
    return float(torch.corrcoef(torch.stack([a, b]))[0,1])

HEAT_METHODS = ("probability", "gradcam", "ig")

# chooses how to calculate the heatmap based off the chosen method
def compute_heat(model, x, method: str = "probability", layer: str = DEFAULT_CAM_LAYER, region=None, ig_steps: int = 16):
    if method == "gradcam":
        return heatmap_and_region(model, x, layer, region)
    with torch.no_grad():
        logits = model(x)
    if region is None:
        region = logits > 0
    if method =="probability":
        return torch.sigmoid(logits)[0,0], region, logits
    if method == "ig":
        if not region.any():
            return None, region, logits
        heat, _ = integrated_gradients(model, x, region, steps=ig_steps)
        return heat, region, logits
    raise ValueError(f"Method must be one of {HEAT_METHODS}")

# handles calculating the gradcam 
def heatmap_and_region(model, x, layer: str = DEFAULT_CAM_LAYER, region: torch.Tensor | None = None):
    with GradCAM(model, layer) as cam:
        logits = cam.forward(x)
        if region is None:
            region = logits.detach() > 0
        heat = cam.heatmap(logits, region) if region.any() else None
    return heat, region, logits.detach()

# runs explainability eval across the entire dataset split
def evaluate_explanations(predictor: Predictor, name: str, split: str, root, seed: int, steps: int, random_trials: int, limit: int | None, sanity: bool = True, layer: str = DEFAULT_CAM_LAYER, method: str = "gradcam", ig_steps: int = 16) -> tuple[list[dict], int, int]:
    model, dev = predictor.model, predictor.device
    random_model = None
    # same arch but with untrained weights
    if sanity:
        torch.manual_seed(seed + 1)
        random_model = ResNetUNet(predictor.meta.get("encoder", "resnet18"), pretrained=False).to(dev).eval()

    ds = PolypDataset(root, name, split, predictor.img_size, False, seed, limit)
    rows, skipped, empty = [], 0, 0
    for i in range(len(ds)):
        item = ds[i]
        x = item["image"].unsqueeze(0).to(dev)
        gt = item["mask"][0].numpy() > 0.5
        heat, region, _ = compute_heat(model, x, method, layer, None, ig_steps)
        if heat is None or region.float().mean().item() < predictor.min_area_frac:
            skipped += 1
            continue
        if heat.max() <= 0:
            empty += 1
            continue

        # our scoring function, it calculates the models avg polyp probability inside the selected region
        def score_fn(batch, region=region[0,0]):
            with torch.no_grad():
                # [:, 0] selects first output channel for every img in the batch, [:, region] only selects px belonging to polyp region
                return torch.sigmoid(model(batch.to(dev)))[:, 0][:, region].mean(dim=1)

        # localization metrics 
        row = {"dataset": f"{name}:{split}", "name": item[name], **localization_metircs(heat.cpu().numpy(), gt)}
        row.update(faithfulness_metrics(score_fn, x, heat.cpu(), steps, random_trials, seed + i))

        if sanity:
            rand_heat, _, _ = compute_heat(random_model, x, method, layer, region, ig_steps)
            row["randomization_corr"] = correlation(heat.cpu(), rand_heat.cpu()) if rand_heat is not None else float("nan")
        else:
            row["randomization_corr"] = float("nan")
        rows.append(row)
    return rows, skipped, empty 

# takes img eval results and combines them into one summary
def summarize(rows: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    out = {"n_scored": len(rows)}
    for key in FIELDS[2:]:
        vals = [float(r[key]) for r in rows if not math.isnan(float(r[key]))]
        # direction doesnt matter, only how strongly the two heatmaps agree
        if key == "randomization_corr":
            vals = [abs(v) for v in vals]
        lo, hi = bootstrap_ci(vals, n_boot, seed)
        out[key] = {"mean": float(np.mean(vals)) if vals else float("nan"), "ci95": [lo, hi], "n": len(vals)}
    return out 

def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--datasets", nargs="+", default=None, help="name[:split] ... (default: test split of the first training dataset)")
    p.add_argument("--data-root", default=str(ML_DIR / "data"))
    p.add_argument("--out-dir", default=None)
    p.add_argument("--steps", type=int, default=10, help="points on each deletion / insertion curve")
    p.add_argument("--random-trials", type=int, default=3, help="random orderings averaged for the baseline")
    p.add_argument("--method", default="probability", choices=HEAT_METHODS, help="which heatmap to evaluate (see above)")
    p.add_argument("--ig-steps", type=int, default=16, help="steps for Integrated Gradients (more = more exact, slower)")
    p.add_argument("--cam-layer", default=DEFAULT_CAM_LAYER, help="layer to take the heatmap from (up1, stem, layer4, ...)")
    p.add_argument("--no-sanity", action="store_true", help="skip the weight randomization check")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args(argv)

    weights = Path(args.weights)
    predictor = Predictor.from_checkpoint(weights, device=args.device)
    seed, train_on = predictor.meta.get("seed", 42), predictor.meta.get("train_on", [])
    out_dir = Path(args.out_dir) if args.out_dir else ML_DIR / "results" / weights.parent.name / "explain"

    specs = []
    for s in args.datasets or [f"{train_on[0]}:test"]:
        name, _, split = s.partition(":")
        split = split or "test"
        if name in train_on and split in ("train", "all"):
            raise SystemExit(f"Refusing to evaluate on {name}:{split}: the model was trained on those images. Use {name}:test.")
        specs.append((name, split))

    if args.method == "probability":
        print("NOTE: 'probability' is the model's own output, so overlap with the polyp restates segmentation quality and the deletion/insertion checks are circular. Also run --method ig for a real attribution.")
    all_rows, summary = [], {}
    for name, split in specs:
        print(f"Explaining {name}:{split} ...")
        rows, skipped, empty = evaluate_explanations(predictor, name, split, args.data_root, seed, args.steps, args.random_trials, args.limit, not args.no_sanity, args.cam_layer, args.method, args.ig_steps)
        all_rows += rows
        summary[f"{name}:{split}"] = {**summarize(rows, args.bootstrap), "n_skipped_not_detected": skipped, "n_empty_heatmap": empty}
        if empty:
            print(f"  WARNING: {empty} image(s) gave a blank heatmap with this method" + (f" (layer '{args.cam_layer}'); try another --cam-layer." if args.method == "gradcam" else "."))

    result = {"weights": str(weights), "model_version": predictor.version, "method": args.method, "cam_layer": args.cam_layer if args.method == "gradcam" else None, "steps": args.steps, "random_trials": args.random_trials, "datasets": summary}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "explain_per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    (out_dir / "explain_summary.json").write_text(json.dumps(result, indent=2))

    # formatting helper, just gets mean for requested metric 
    def m(s, k):
        v = s[k]["mean"]
        return "  n/a" if math.isnan(v) else f"{v:6.3f}"

    print(f"\nHeatmap method: {args.method}")
    print(f"\n{'dataset':<24}{'scored':>7}{'skipped':>8}{'blank':>6}{'point':>7}{'energy×':>9}{'heatIoU':>9}{'delGain':>9}{'insGain':>9}{'randCorr':>9}")
    for key, s in summary.items():
        print(f"{key:<24}{s['n_scored']:>7}{s['n_skipped_not_detected']:>8}{s['n_empty_heatmap']:>6}{m(s, 'pointing_hit'):>7}{m(s, 'energy_ratio'):>9} {m(s, 'heat_iou'):>9}{m(s, 'deletion_gain'):>9}{m(s, 'insertion_gain'):>9}{m(s, 'randomization_corr'):>9}")
    print(f"\nWrote {out_dir / 'explain_summary.json'}")
    return result


if __name__ == "__main__":
    main()