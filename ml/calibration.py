'''
This will be our temp scaling script to keep the models probabilites honest

We dont want a overconfident model cuz I would rather not be responsible for someones death
The script fits the temp on the validation datasets by dividing the models raw scores by the temp
    before turning them into probabilities. It writes calibration.json next to best.pt which we had 
    already built the inference script to pick up

python calibration.py --weights weights/<run>/best.pt
python calibration.py --weights weights/<run>/best.pt --eval-on kvasir-seg:test etis-larib:all

Pixel calibration error (ECE) is reported before and after, it measures whether a models confidence 
matches how often its predictions are actually correct
'''
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch 
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

from datasets import  PolypDataset
from model import load_checkpoint

ML_DIR = Path(__file__).resolve().parent
N_BINS = 15

# helper function that splits a string into a name and dataset split
def parse_spec(spec: str, default_split: str) -> tuple[str, str]:
    # splits the string at the first colon so kvasir:train becomes kvasir and train
    name, _, split = spec.partition(":")
    return name, split or default_split

@torch.no_grad()
# helper function that collects the models predictions (logits) and correct ansers (target masks) across the dataset
def collect_logits(model, datasets: list, device, batch_size: int = 8, max_pixels: int | None = None, seed: int = 0):
    # joins all the datasets into one big dataset
    ds = ConcatDataset(datasets)
    # limits the number of pixels if theres a max pixels 
    cap = None if not max_pixels else max(1, max_pixels // max(len(ds), 1))
    # fixed random number generator 
    gen = torch.Generator().manual_seed(seed)
    logits, targets = [], []
    for batch in DataLoader(ds, batch_size, shuffle=False, num_workers=0):
        out = model(batch["image"].to(device)).float().cpu()
        # lg is logits produced by the model, tg is the correct segmentation mask from the dataset
        for lg, tg in zip(out, batch["mask"]):
            # converts each 2d image prediction and mask into a 1d tensor
            lg, tg = lg.flatten(), tg.flatten()
            # lg.numel() is total number of elements in the tensor 
            if cap and lg.numel() > cap:
                # selects a random number of pixels limited by the cap
                idx = torch.randperm(lg.numel(), generator=gen)[:cap]
                lg, tg = lg[idx], tg[idx]
            logits.append(lg)
            targets.append(tg.to(torch.uint8))
    return torch.cat(logits), torch.cat(targets)

# helper function that calculates binary cross entropy loss using a temp adjusted set of logits so we can eval diff temps, nll is negative log-likelihood
def nll(logits: torch.Tensor, targets_f: torch.Tensor, temperature: float) -> float:
    # if temp is 1 then no change to logits, if >1 then prediction is less confident, <1 = more confident predictions 
    return F.binary_cross_entropy_with_logits(logits / temperature, targets_f).item()

# function to find the best temp value for calibrating the segmentation model by testing diff temps and finding which produces the lowest nll
def fit_temperature(logits: torch.Tensor, targets: torch.Tensor, lo: float = 0.05, hi: float = 20.0, iters: int = 60):
    # converts target tensor into floating point values cuz the binary_cross_entropy_with_logits expects floating point targets
    t = targets.float()
    # converts min and max temps into log values because the optimazation searchs in log temp space instead of direct search
    a, b = math.log(lo), math.log(hi)
    # calculates the golden ration used by golden selection search, which decides the best temps within the current search range
    gr = (math.sqrt(5) - 1) / 2
    # chooses two points inside the current search range
    c, d = b - gr * (b - a), a + gr * (b - a)
    # calculates initial losses from our two points
    fc, fd = nll(logits, t, math.exp(c)), nll(logits, t, math.exp(d))
    # runs through the golden section search looking for the best temp with low nll being better
    for _ in range(iters):
        # keeps the left portion of the search, moving the upper bound to d and using c as the new d and makes a new c
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = nll(logits, t, math.exp(c))
        # moves lower bound to c, makes prev d the new c and calculates a new d
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = nll(logits, t, math.exp(d))
    # returns the optimal temp, the (a+b)/2 finds the midpoint in the log space and then the math.exp converts it back to an actual temp
    return math.exp((a + b) / 2)

# measures expect calibration error (ece) to see how close the pixel probs match the actual freq of positive (polyp) pixels
def ece_binned(probs: torch.Tensor, targets: torch.Tensor, n_bins: int = N_BINS) -> dict:
    # both tensors are converted to double precision floating point values so we get more precise calculations
    probs = probs.double()
    y = targets.double()
    '''
    assigns the probability each pixel belongs to. bins are just like buckets that group predictions with similar confidence level
    so with n_bins = 10 then we split up the probability range into 10 equal size groups so bin 0 would be 0.0-0.1 and so on, so 0.04 would go in that bin
    ex:
    probability bin
    0.05        0
    0.18        1
    0.34        3
    0.56        5
    0.82        8
    0.99        9
    '''
    bins = torch.clamp((probs * n_bins).long(), max=n_bins - 1)
    # counts how many predictions belongs to each bin
    count = torch.bincount(bins, minlength=n_bins).double()
    # adds up predicted probabilites so we can eventually calculate the avg predicted probability for each bin
    sum_p = torch.bincount(bins, weights=probs, minlength=n_bins)
    # same thing but with ground-truth values
    sum_y = torch.bincount(bins, weights=y, minlength=n_bins)
    # total number of predictions across all bins
    n = count.sum().clamp(min=1)
    # calculates ece calculation which im not even going to try to write in a comment, it might be in the paper tho
    ece = ((sum_y - sum_p).abs().sum() / n).item()
    # tensor that keeps track of which bins are empty so we dont ever divide by 0
    nonzero = count > 0
    # bottom one is stats for the non empty bins which are the number of pixels in that bin, avg predicted prob, and actual fraction of pos pixels in that bin 
    return {
        "ece": ece,
        "n": int(count.sum().item()),
        "bins": [{"count": int(c), "mean_pred": (sp /c).item(), "frac_positive": (sy / c).item()} for c, sp, sy in zip(count[nonzero], sum_p[nonzero], sum_y[nonzero])],
    }

# summarizes out ece and nll calculations 
def summarize(logits, targets, temperature: float) -> dict:
    probs = torch.sigmoid(logits / temperature)
    out = ece_binned(probs, targets)
    out["nll"] = nll(logits, targets.float(), temperature)
    out["temperature"] = temperature
    return out

# makes a reliability diagram that lets us visually compare the models calibration after temp scaling
def plot_reliability(before: dict, after: dict, path: Path, title: str = "") -> None:
    try: 
        # only doing it this way cuz im not trying to get a full crash atp
        import matplotlib
        # just lets us generate and save graphs without opening a window which I think we will need for expanse
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping reliability diagram")
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, res, label in ((axes[0], before, "Before (T=1)"), (axes[1], after, f"After (T={after['temperature']:.2f})")):
        xs = [b["mean_pred"] for b in res["bins"]]
        ys = [b["frac_positive"] for b in res["bins"]]
        sizes = [20 + 12 * math.log10(b["count"] + 1) ** 2 for b in res["bins"]]
        ax.plot([0, 1], [0, 1], "--", color="grey", label="perfectly calibrated")
        ax.plot(xs, ys, "-", color="tab:blue", alpha=0.5)
        ax.scatter(xs, ys, s=sizes, color="tab:blue", label="model (size = pixel count)")
        ax.set_title(f"{label}\nECE {res['ece']:.4f}")
        ax.set_xlabel("predicted polyp probability")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("fraction of pixels that really are polyp")
    axes[0].legend(loc="upper left", fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)

def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--data-root", default=str(ML_DIR / "data"))
    p.add_argument("--fit-on", nargs="*", default=None, help="name[:split] to fit on. Default: val split of the training datasets")
    p.add_argument("--eval-on", nargs="*", default=[], help="name[:split] to report calibration on (not used for fitting)")
    p.add_argument("--fit-negatives", nargs="*", default=None, help="polyp-free folders name[:split] to fit on. Default: val split of the polyp-free folders used in training")
    p.add_argument("--eval-negatives", nargs="*", default=[], help="polyp-free folders name[:split] to report calibration on")
    p.add_argument("--max-pixels", type=int, default=8_000_000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-dir", default=None, help="default: results/<run-name>")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="use only the first N images per split (debugging)")
    args = p.parse_args(argv)

    weights = Path(args.weights)
    model, meta = load_checkpoint(weights, args.device)
    seed, size = meta.get("seed", 42), meta["img_size"]
    run = weights.parent.name
    out_dir = Path(args.out_dir) if args.out_dir else ML_DIR / "results" / run

    # this might get changed later, idk how im handling neg images yet as all the datasets have positive only I think
    trained_negatives = meta.get("negatives", [])
    # if we do fit on then use those datasets otherwise use the ones recorded in the checkpoints metadata
    fit_specs = [parse_spec(s, "val") for s in (args.fit_on or meta["train_on"])]
    fit_neg_specs = [parse_spec(s, "val") for s in (args.fit_negatives if args.fit_negatives is not None else trained_negatives)]
    for name, split in fit_specs + fit_neg_specs:
        if split in ("test", "all") and name in meta["train_on"] + trained_negatives:
            raise SystemExit(f"Refusing to fit the temperature on {name}:{split}. Fit on validation images only.")

    # helper function to stop us from needing to call PolypDataset everytime we need a dataset
    def load(name, split, negatives=False):
        return PolypDataset(args.data_root, name, split, size, False, seed, args.limit, negatives=negatives)

    # creates a complete list of datasets for calibration 
    fit_sets = [load(n, s) for n, s in fit_specs] + [load(n, s, True) for n, s in fit_neg_specs]
    logits, targets = collect_logits(model, fit_sets, args.device, args.batch_size, args.max_pixels)
    temperature = fit_temperature(logits, targets)
    if temperature < 0.06 or temperature > 19.5:
        print(f"WARNING: fitted temperature {temperature:.3f} is at the edge of the search range. Check the model and data.")

    before, after = summarize(logits, targets, 1.0), summarize(logits, targets, temperature)
    report = {"weights": str(weights), "temperature": temperature, "fitted_on": [f"{n}:{s}" for n, s in fit_specs + fit_neg_specs],
              "n_pixels": int(targets.numel()), "fit_set": {"before": before, "after": after}, "eval_sets": {}}

    for spec in args.eval_on:
        name, split = parse_spec(spec, "test")
        lg, tg = collect_logits(model, [load(name, split)], args.device, args.batch_size, args.max_pixels)
        report["eval_sets"][f"{name}:{split}"] = {"before": summarize(lg, tg, 1.0), "after": summarize(lg, tg, temperature)}
    for spec in args.eval_negatives:
        name, split = parse_spec(spec, "test")
        lg, tg = collect_logits(model, [load(name, split, True)], args.device, args.batch_size, args.max_pixels)
        report["eval_sets"][f"{name}:{split}"] = {"before": summarize(lg, tg, 1.0), "after": summarize(lg, tg, temperature)}

    # The inference service reads this file automatically
    cal_path = weights.parent / "calibration.json"
    cal_path.write_text(json.dumps({"temperature": temperature, "fitted_on": report["fitted_on"], "img_size": size}, indent=2))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "calibration_report.json").write_text(json.dumps(report, indent=2))
    if not args.no_plot:
        plot_reliability(before, after, out_dir / "calibration_reliability.png", f"Validation pixels: {', '.join(report['fitted_on'])}")

    print(f"Temperature {temperature:.3f}  (written to {cal_path})")
    print(f"  fit set  : ECE {before['ece']:.5f} -> {after['ece']:.5f}   NLL {before['nll']:.4f} -> {after['nll']:.4f}")
    for k, v in report["eval_sets"].items():
        print(f"  {k:<22}: ECE {v['before']['ece']:.5f} -> {v['after']['ece']:.5f}   NLL {v['before']['nll']:.4f} -> {v['after']['nll']:.4f}")
    return report


if __name__ == "__main__":
    main()