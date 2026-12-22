'''
This runs from the ml folder w python -m pytest -q
Tests the reg pipeline with small fake data and random weights so it doesnt need any downloads
First time im doing tests since 427, lowk kinda scary 
'''
import csv
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

# lets us also look in the ml directory so it can find the files in there
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import PolypDataset, find_pairs, make_splits, write_split_files
from make_fake_data import make_dataset
from metrics import bce_dice_loss, dice_iou_per_image
from model import ResNetUNet, load_checkpoint
import train as train_module

'''
pytest fixtures just is a way to prep resources/data before tests, kind of like BeforeEach in junit
scope="module" means it creates the fixture once per test module (per test file) instead of before every test
tmp_path_factory is a built in pytest thing that lets us make temp directories 
'''
@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    # makes a temp directory called data
    root = tmp_path_factory.mktemp("data")
    make_dataset(root, "synthetic", n=48, size=96, seed=1)
    make_dataset(root, "cvc-clinicdb", n=100, size=96, seed=2, layout="clinicdb")
    return root

# test for if the find_pairs function identifies and matches images with the correct masks in the standard dataset layout
def test_pairs_match_standard_layout(data_root):
    pairs = find_pairs(data_root, "synthetic")
    assert len(pairs) == 48
    assert all(img.stem == mask.stem for img, mask in pairs)

# tests if find_pairs handles CVC-ClinicDB folder struct, filename matching, and natural sorting
def test_pairs_match_clinicdb_aliases_and_natural_order(data_root):
    pairs = find_pairs(data_root, "cvc-clinicdb")
    assert len(pairs) == 100
    # natural order should be 1, 2, 3 not 1, 10, 100
    assert [p[0].stem for p in pairs[:3]] == ["1", "2", "3"]
    assert pairs[-1][0].stem == "100"

# tests that find pairs matches ETIS masks with a "p" prefix in their name
def test_etis_style_p_prefixed_masks(tmp_path):
    (tmp_path / "etis" / "images").mkdir(parents=True)
    (tmp_path / "etis" / "masks").mkdir()
    for i in (1, 2):
        Image.new("RGB", (32, 32)).save(tmp_path / "etis" / "images" / f"{i}.tif")
        Image.new("L", (32, 32)).save(tmp_path / "etis" / "masks" / f"p{i}.tif")
    assert len(find_pairs(tmp_path, "etis")) == 2

# tests that find_pairs raises a clear error when an image does not have a matching mask
def test_missing_mask_gives_clear_error(tmp_path):
    (tmp_path / "bad" / "images").mkdir(parents=True)
    (tmp_path / "bad" / "masks").mkdir()
    Image.new("RGB", (32, 32)).save(tmp_path / "bad" / "images" / "a.png")
    with pytest.raises(FileNotFoundError, match="no mask"):
        find_pairs(tmp_path, "bad")

# tests that find_pairs raises a clear error when the requested dataset directory doesnt exist
def test_missing_dataset_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        find_pairs(tmp_path, "nope")

# tests that random dataset splitting is deterministic, produces the correct sizes, and has no overlapping or missing indicies
def test_random_split_is_disjoint_complete_deterministic_and_sized():
    a = make_splits(1000, "random", seed=7)
    assert a == make_splits(1000, "random", seed=7)
    assert a != make_splits(1000, "random", seed=8)
    all_idx = a["train"] + a["val"] + a["test"]
    assert sorted(all_idx) == list(range(1000)) and len(set(all_idx)) == 1000
    assert (len(a["train"]), len(a["val"]), len(a["test"])) == (800, 100, 100)

# tests that block based splitting keeps consecutive frames together in the same split while maintaining approx the correct split sizes
def test_block_split_keeps_consecutive_frames_together():
    n, block = 612, 20  # CVC-ClinicDB sized
    s = make_splits(n, "blocks", seed=3, block_size=block)
    assert sorted(s["train"] + s["val"] + s["test"]) == list(range(n))
    owner = {i: name for name, idx in s.items() for i in idx}
    for start in range(0, n, block):  # every block lives entirely inside one split
        members = range(start, min(start + block, n))
        assert len({owner[i] for i in members}) == 1, f"block at {start} straddles splits"
    assert abs(len(s["train"]) - 0.8 * n) <= block and len(s["val"]) > 0 and len(s["test"]) > 0

# tests that split files are successfully created and contain the same img filenames as the matching PolypDataset splits
def test_split_files_written_and_match_dataset(data_root, tmp_path):
    paths = write_split_files(data_root, "synthetic", tmp_path, seed=5)
    for split in ("train", "val", "test"):
        names = paths[split].read_text().split()
        ds = PolypDataset(data_root, "synthetic", split, img_size=64, seed=5)
        assert names == [p[0].name for p in ds.pairs]

# tests that PolypDataset returns correctly shaped and yped images and binary masks, supports augmentation, and handles "all" and limit options
def test_dataset_items(data_root):
    # this runs the test twice, once with no augment, and once with augment
    for augment in (False, True):
        ds = PolypDataset(data_root, "synthetic", "train", img_size=64, augment=augment)
        item = ds[0]
        # checks that the image tensor is in the form (C, H, W) which should be (3, 64, 64)
        assert item["image"].shape == (3, 64, 64) and item["image"].dtype == torch.float32
        # mask should be grayscale so it should be (1, 64, 64)
        assert item["mask"].shape == (1, 64, 64)
        # just chekcs that masks are only 1's and 0's
        assert set(item["mask"].unique().tolist()) <= {0.0, 1.0}
        # mask shouldnt be empty, it should have some polyps in it
        assert item["mask"].sum() > 0 
    assert len(PolypDataset(data_root, "synthetic", "all", img_size=64)) == 48
    assert len(PolypDataset(data_root, "synthetic", "train", img_size=64, limit=5)) == 5

# test that PolypDataset does not place the same image in more than one of train, val, test
def test_no_overlap_between_splits_in_dataset(data_root):
    names = {s: {p[0].name for p in PolypDataset(data_root, "synthetic", s, 64).pairs} for s in ("train", "val", "test")}
    assert not (names["train"] & names["val"]) and not (names["train"] & names["test"]) and not (names["val"] & names["test"])

# converts binary mask values from 0 and 1 into logits -10 and +10, we use this so we dont need to run the model
def _logits_from_mask(mask):
    return (mask * 2 - 1) * 10

# checks if dice_iou_per_image correctly calculates Dice and IoU scores based off a perfect prediction, wrong prediction, and partial prediction
def test_metrics_perfect_disjoint_and_half():
    # creates a 4x4 mask filled with zeros
    target = torch.zeros(1, 1, 4, 4)
    # changes the first two rows to ones
    target[..., :2, :] = 1
    d, i = dice_iou_per_image(_logits_from_mask(target), target)
    # this is our perfect test, the approx is saying it should be around 1 with a tiny margin of error
    assert d.item() == pytest.approx(1, abs=1e-4) and i.item() == pytest.approx(1, abs=1e-4)

    # flips every number so its now a completely incorrect prediction
    other = 1 - target
    d, i = dice_iou_per_image(_logits_from_mask(other), target)
    # since its wrong now, we should have a number thats approx 0
    assert d.item() < 1e-4 and i.item() < 1e-4

    half = torch.zeros(1, 1, 4, 4)
    # only makes the first row as ones so this is a partitally correct prediction
    half[..., :1, :] = 1
    d, i = dice_iou_per_image(_logits_from_mask(half), target)
    # dice score should be approx 2.3 and IoU should be 0.5 approx, check my math if u dont trust me
    assert d.item() == pytest.approx(2 / 3, abs=1e-4) and i.item() == pytest.approx(0.5, abs=1e-4)

# tests that our loss function gives a lower loss to better predictions than worse
def test_loss_is_lower_for_better_predictions():
    # creates 2 maks with dimensions 2x8x8
    target = torch.zeros(2, 1, 8, 8)
    # creates a 4x4 square of pixels in each mask thats 1
    target[..., 2:6, 2:6] = 1
    # the first one uses the actual mask to make predictions so it should have a very low loss, the other flips it completely so it should have a much higher loss
    assert bce_dice_loss(_logits_from_mask(target), target) < bce_dice_loss(_logits_from_mask(1 - target), target)

# parametrize runs the same test multiple times with different input 
@pytest.mark.parametrize("encoder", ["resnet18", "resnet34"])
# tests that the model produces the correct output shaoe
def test_forward_shape(encoder):
    model = ResNetUNet(encoder, pretrained=False).eval()
    with torch.no_grad():
        # the model should return 2 predictions, 1 output channel, 64px height, and 96px width
        assert model(torch.randn(2, 3, 64, 96)).shape == (2, 1, 64, 96)

# tests that an invalid encoder gets rejected 
def test_bad_encoder_rejected():
    with pytest.raises(ValueError):
        ResNetUNet("resnet50", pretrained=False)

# tests the freezing the encoder prevents encoder updates
def test_encoder_freezing_stops_encoder_updates_only():
    model = ResNetUNet("resnet18", pretrained=False)
    model.set_encoder_trainable(False)
    model.train()
    enc_before = model.layer1[0].conv1.weight.clone()
    dec_before = model.head.weight.clone()
    bn_before = model.layer1[0].bn1.running_mean.clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(3):
        opt.zero_grad()
        bce_dice_loss(model(torch.randn(2, 3, 64, 64)), torch.ones(2, 1, 64, 64)).backward()
        opt.step()
    assert torch.equal(model.layer1[0].conv1.weight, enc_before)
    assert torch.equal(model.layer1[0].bn1.running_mean, bn_before)
    assert not torch.equal(model.head.weight, dec_before)
    model.set_encoder_trainable(True)
    model.train()
    assert all(p.requires_grad for p in model.parameters())

# tests whether the model can still learn a simple pattern for a very small dataset
def test_can_overfit_a_tiny_batch():
    torch.manual_seed(0)
    # makes 4 random rgb images
    images = torch.randn(4, 3, 64, 64)
    # makes four empty segmentation masks
    masks = torch.zeros(4, 1, 64, 64)
    # adds a square foregorund to each region in rows and columns 20-43
    masks[:, :, 20:44, 20:44] = 1
    '''
    Selects the red channel and foreground mask of every image and multiplies by 2 which makes the foreground region brighter in the red channel
    Basically we're making a relationship between images and their makss where the bright square is related to the foreground
    images[:, 0] selects the red channel and masks[:, 0] selects the foreground mask
    '''
    images[:, 0] += masks[:, 0] * 2
    model = ResNetUNet("resnet18", pretrained=False)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    first = None
    model.train()
    # trains for 40 iterations
    for step in range(40):
        opt.zero_grad()
        loss = bce_dice_loss(model(images), masks)
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    # to see if the model learned the final loss should be less than half the initial loss
    assert loss.item() < 0.5 * first

# helper function that lets us the train our models with args 
def _train(data_root, tmp_path, **extra):
    args = ["--train-on", "synthetic", "--data-root", str(data_root), "--out-root", str(tmp_path / "w"), "--splits-dir", str(tmp_path / "splits"), "--no-pretrained", "--img-size", "64", "--batch-size", "4", "--workers", "0", "--device", "cpu", "--seed", "1"]
    for k, v in extra.items():
        args += [f"--{k.replace('_', "-")}", str(v)]
    return train_module.main(args)

# tests whether a complete trainign run works and generates all the expected output files
def test_train_end_to_end_writes_checkpoints_log_and_splits(data_root, tmp_path):
    # runs training for 3 epochs with the encoder being frzoen for the first
    out = _train(data_root, tmp_path, epochs=3, limit=12, freeze_encoder_epochs=1, run_name="smoke")
    # saves our results returned by the training script
    run = Path(out["run_dir"])
    # the best validation performance and the checkpoint for the final training epoch should be saved
    assert (run / "best.pt").exists() and (run / "last.pt").exists()
    rows = list(csv.DictReader(open(run / "train_log.csv")))
    assert len(rows) == 3
    assert [r["encoder_frozen"] for r in rows] == ["1", "0", "0"]
    assert all(0 <= float(r["val_dice"]) <= 1 for r in rows)
    assert (tmp_path / "splits" / "synthetic_train.txt").exists()

    model, meta = load_checkpoint(run / "best.pt")  # what the inference service will do
    assert meta["encoder"] == "resnet18" and meta["img_size"] == 64 and meta["train_on"] == ["synthetic"]
    assert not model.training
    with torch.no_grad():
        assert model(torch.randn(1, 3, 64, 64)).shape == (1, 1, 64, 64)

# tests that our model can be reproduiced 
def test_training_is_reproducible_with_same_seed(data_root, tmp_path):
    a = _train(data_root, tmp_path / "a", epochs=2, limit=8, run_name="r")
    b = _train(data_root, tmp_path / "b", epochs=2, limit=8, run_name="r")
    ra = list(csv.DictReader(open(Path(a["run_dir"]) / "train_log.csv")))
    rb = list(csv.DictReader(open(Path(b["run_dir"]) / "train_log.csv")))
    assert [r["train_loss"] for r in ra] == [r["train_loss"] for r in rb]

# tests that images with invalid sizes get rejected
def test_rejects_bad_image_size(data_root, tmp_path):
    with pytest.raises(SystemExit):
        _train(data_root, tmp_path, epochs=1, img_size=100)

# uses our custom marker since any training run will take longer
@pytest.mark.slow
# tests whether the model is actually learning
def test_model_actually_learns_on_easy_synthetic_data(data_root, tmp_path):
    out = _train(data_root, tmp_path, epochs=14, img_size=96, batch_size=8, lr=2e-3, freeze_encoder_epochs=0, run_name="learn")
    assert out["best_dice"] > 0.6, f"validation Dice only {out['best_dice']:.3f}; the pipeline is not learning"