from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from datasets import PolypDataset, write_split_files
from metrics import bce_dice_loss, dice_iou_per_image
from model import ResNetUNet, count_parameters, save_checkpoint

# just determines where the current file is
ML_DIR = Path(__file__).resolve().parent

# all the possible arguments that can be supplied when you run the script
def parse_args(argv=None) -> argparse.Namespace:
    # sets up the argument parser using pytons documentation string as the desc for displaying help
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # im not going over all of these but the first is the cl option, nargs="+" lets you supply multiple args
    p.add_argument("--train-on", nargs="+", default=["kvasir-seg"], help="dataset folder names under --data-root")
    p.add_argument("--negatives", nargs="*", default=[], help="polyp-free folder names under --data-root; their train split is added to training")
    p.add_argument("--data-root", default=str(ML_DIR / "data"))
    p.add_argument("--out-root", default=str(ML_DIR / "weights"))
    p.add_argument("--splits-dir", default=str(ML_DIR / "results" / "splits"))
    p.add_argument("--run-name", default=None)
    p.add_argument("--encoder", default="resnet18", choices=["resnet18", "resnet34"])
    p.add_argument("--no-pretrained", action="store_true", help="random init instead of ImageNet weights")
    p.add_argument("--img-size", type=int, default=352, help="multiple of 32. Use 256 for a faster CPU run")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--freeze-encoder-epochs", type=int, default=2, help="train only the decoder for the first N epochs")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    p.add_argument("--limit", type=int, default=None, help="use only the first N images per split (quick debugging)")
    return p.parse_args(argv)

# chooses where we're training
def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    # nivida gpu
    if torch.cuda.is_available():
        return torch.device("cuda")
    # apple gpu
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

# makes our training reproducably with a seed so we cant recreate the random stuff
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# runs through the entire training dataset once with the model 
def train_one_epoch(model, loader, optimizer, device) -> float:
    model.train()
    # total will hold the total loss, weighted by the number of images in each batch and count will count how many imgs have been processed
    total, count = 0.0, 0
    for batch in loader:
        # puts our images and masks on the device that you're using 
        images, masks = batch["image"].to(device), batch["mask"].to(device)
        # clear any previous gradients so previous batches dont accumlate with the current batches gradients
        optimizer.zero_grad(set_to_none=True)
        # model(images) has U-Net recieve the images and generate segmentation predictions (logits) and then runs the loss function to compare those predictions against the actual mask
        loss = bce_dice_loss(model(images), masks)
        # backpropagation
        loss.backward()
        # this updates the models trainable weights using the gradients we got from the backpropagation
        optimizer.step()
        total += loss.item() * images.size(0)
        count += images.size(0)
    # returns avg training loss across the epoch, max is in case a loader somehow becomes empty or smth
    return total / max(count, 1)

# calculates how well our trained U-Net works without changing its weights hence torch.no_grad()
@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    loss_sum, dice_all, iou_all = 0.0, [], []
    for batch in loader:
        images, masks = batch["image"].to(device), batch["mask"].to(device)
        # passes the images through our U-Net which returns logits aka the raw prediciton scores for each pixels
        logits = model(images)
        # calculates the loss but doesnt do backproagation so the weights arent updated
        loss_sum += bce_dice_loss(logits, masks).item() * images.size(0)
        # calculates dice and iou
        dice, iou = dice_iou_per_image(logits, masks)
        # moves our metrics to the cpu and stores them so we can compare them later
        dice_all.append(dice.cpu())
        iou_all.append(iou.cpu())
    # combines all tensors into one larger tensor
    dice_all, iou_all = torch.cat(dice_all), torch.cat(iou_all)
    # final dict with all our metrics so we can watch for improvement 
    return {"loss": loss_sum / len(dice_all), "dice": dice_all.mean().item(), "iou": iou_all.mean().item()}

def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.img_size % 32:
        raise SystemExit("--img-size must be a multiple of 32")
    set_seed(args.seed)
    device = pick_device(args.device)

    run_name = args.run_name or f"unet-{args.encoder}-{'+'.join(args.train_on)}-seed{args.seed}"
    run_dir = Path(args.out_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # records exactly what images are in each split for every dataset used
    for name in args.train_on:
        write_split_files(args.data_root, name, args.splits_dir, args.seed)
    for name in args.negatives:
        splits_dir = Path(args.splits_dir)
        splits_dir.mkdir(parents=True, exist_ok=True)
        for split in ("train", "val", "test"):
            ds = PolypDataset(args.data_root, name, split, args.img_size, False, args.seed, negatives=True)
            (splits_dir / f"{name}_{split}.txt").write_text("\n".join(img.name for img, _ in ds.pairs) + "\n")

    # helper function that makes seperate PolypDataset for every dataset we're training on
    def build(split: str, augment: bool):
        return ConcatDataset([PolypDataset(args.data_root, n, split, args.img_size, augment, args.seed, args.limit) for n in args.train_on])

    # builds the training and val datasets
    train_ds, val_ds = build("train", True), build("val", False)
    # polyp free imgs go into training only so val Dice (used to pick best.pt) stays comparable
    if args.negatives:
        neg = [PolypDataset(args.data_root, n, "train", args.img_size, True, args.seed, args.limit, negatives=True) for n in args.negatives]
        train_ds = ConcatDataset([train_ds, *neg])
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=pin, drop_last=len(train_ds) > args.batch_size)
    val_loader = DataLoader(val_ds, args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin)

    model = ResNetUNet(args.encoder, pretrained=not args.no_pretrained).to(device)
    # AdamW is just an optimization algo that adjusts model weights to reduce training loss
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # scheduler gradually adjusts the learning rate throughout training using a cosine-shaped curve
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    print(f"Run: {run_name} | device: {device} | train {len(train_ds)} / val {len(val_ds)} images | " f"{count_parameters(model) / 1e6:.1f}M parameters")

    meta_base = {"encoder": args.encoder, "img_size": args.img_size, "train_on": list(args.train_on), "negatives": list(args.negatives), "seed": args.seed, "pretrained": not args.no_pretrained, "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}}

    log_path = run_dir / "train_log.csv"
    best_dice, best_epoch = -1.0, 0
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_dice", "val_iou", "lr", "encoder_frozen", "seconds"])

        for epoch in range(1, args.epochs + 1):
            start = time.time()
            frozen = epoch <= args.freeze_encoder_epochs
            model.set_encoder_trainable(not frozen)

            train_loss = train_one_epoch(model, train_loader, optimizer, device)
            val = evaluate(model, val_loader, device)
            lr = optimizer.param_groups[0]["lr"]
            scheduler.step()
            seconds = time.time() - start

            writer.writerow([epoch, f"{train_loss:.4f}", f"{val['loss']:.4f}", f"{val['dice']:.4f}", f"{val['iou']:.4f}", f"{lr:.2e}", int(frozen), f"{seconds:.1f}"])
            f.flush()
            print(f"epoch {epoch:>3}/{args.epochs}  train loss {train_loss:.4f}  val loss {val['loss']:.4f}  " f"val Dice {val['dice']:.4f}  IoU {val['iou']:.4f}  ({seconds:.0f}s{', encoder frozen' if frozen else ''})")

            meta = {**meta_base, "epoch": epoch, "val_dice": val["dice"], "val_iou": val["iou"]}
            save_checkpoint(run_dir / "last.pt", model, meta)
            if val["dice"] > best_dice:
                best_dice, best_epoch = val["dice"], epoch
                save_checkpoint(run_dir / "best.pt", model, meta)

    print(f"Done. Best validation Dice {best_dice:.4f} at epoch {best_epoch}. Weights: {run_dir / 'best.pt'}")
    return {"run_dir": str(run_dir), "best_dice": best_dice, "best_epoch": best_epoch, "log": str(log_path)}

if __name__ == "__main__":
    main()