import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from make_fake_data import make_dataset
from datasets import PolypDataset, find_images_only, find_pairs, load_pair, write_split_files
from model import load_checkpoint
import train as train_module
import calibration
import evaluate

# makes n many random images without any special item to detect
def make_normal(root: Path, name: str, n: int, size=64, seed=0):
    folder = root / name / "images"
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(n):
        '''
        I hate testing so much
        The rng.normal(0.45, 0.06, (size, size, 3)) is doing a couple things but its generating numbers with a norm distribution
            0.45 is the avg px value before conversion, 0.06 is the stdev or how much the the values vary, (size, size, 3) is just 
            the image dimensions and the three color channels rgb
        .clip(0, 1) keeps our values between 0 and 1 then the * 255 converts it to 0-255
        .astype("uint8") is the same as the other times, it just converts the values to unsigned 8 bit ints since thats standard pixel format for most imgs
        The whole image.fromarray converts the above to a Pillow image and then its saved with 3 numbers in the file name
        '''
        Image.fromarray((rng.normal(0.45, 0.06, (size, size, 3)).clip(0, 1) * 255).astype("uint8")).save(folder / f"n{i:03d}.png")
    
@pytest.fixture(scope="module")
# makes the data we will be using for our tests 
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("neg") / "data"
    make_dataset(root, "synthetic", n=40, size=64, seed=1)
    make_normal(root, "normal", 30, seed=2)
    return root

# launches our training pipeline
def run_train(data, tmp, *extra, name="r"):
    return train_module.main(["--train-on", "synthetic", "--data-root", str(data), "--out-root", str(tmp / "w"), "--splits-dir", str(tmp / "s"), "--no-pretrained", "--img-size", "64", "--batch-size", "4", "--epochs", "2", "--workers", "0", "--device", "cpu", "--seed", "3", "--run-name", name, *extra])

# tests that find_images works without needing makss
def test_polyp_free_folder_needs_no_masks_and_gives_empty_masks(data):
    pairs = find_images_only(data, "normal")
    assert len(pairs) == 30 and all(mask is None for _, mask in pairs)
    with pytest.raises(FileNotFoundError, match="no mask|masks folder"):
        find_pairs(data, "normal")

    ds = PolypDataset(data, "normal", "train", img_size=64, negatives=True)
    item = ds[0]
    assert item["mask"].shape == (1, 64, 64) and item["mask"].sum() == 0 and item["image"].shape == (3, 64, 64)
    assert len(PolypDataset(data, "normal", "all", 64, negatives=True)) == 30

# tests that no splits will overlap and are reproduciable 
def test_polyp_free_splits_are_disjoint_complete_and_follow_the_seed(data):
    # dictonary containing img filenames assigned to each dataset split
    names = {s: {p[0].name for p in PolypDataset(data, "normal", s, 64, seed=5, negatives=True).pairs} for s in ("train", "val", "test")}
    assert sum(len(v) for v in names.values()) == 30
    # & is set intersection here
    assert not (names["train"] & names["val"]) and not (names["train"] & names["test"]) and not (names["val"] & names["test"])
    # tests that split using the same seed to make sure its reproduciable 
    again = {p[0].name for p in PolypDataset(data, "normal", "test", 64, seed=5, negatives=True).pairs}
    assert again == names["test"]

# tests that we can still use write_split_files on polyp images
def test_split_files_for_polyp_free_images(data, tmp_path):
    paths = write_split_files(data, "normal", tmp_path, 5, negatives=True)
    listed = set(paths["test"].read_text().split())
    assert listed == {p[0].name for p in PolypDataset(data, "normal", "test", 64, seed=5, negatives=True).pairs}

# tests that load_pair makes empty masks when there is no mask
def test_load_pair_gives_an_empty_mask_for_polyp_free_images(data):
    image, mask = load_pair(find_images_only(data, "normal")[0][0], None)
    assert mask.shape == (image.height, image.width) and not mask.any()

# tests that training works for negative images and records them in the checkpoint metadata while keeping splits seperate
def test_training_with_polyp_free_images_records_them_and_keeps_test_images_out(data, tmp_path):
    out = run_train(data, tmp_path, "--negatives", "normal")
    run = Path(out["run_dir"])
    assert (run / "best.pt").exists()
    _, meta = load_checkpoint(run / "best.pt")
    assert meta["train_on"] == ["synthetic"] and meta["negatives"] == ["normal"]
    for split in ("train", "val", "test"):
        assert (tmp_path / "s" / f"normal_{split}.txt").exists()
    train_names = set((tmp_path / "s" / "normal_train.txt").read_text().split())
    test_names = set((tmp_path / "s" / "normal_test.txt").read_text().split())
    assert train_names and test_names and not train_names & test_names
    rows = list(csv.DictReader(open(run / "train_log.csv")))
    # >= is to check if the lefthand set is a superset of the righthand set
    assert len(rows) == 2 and set(rows[0]) >= {"encoder_frozen", "seconds"}

# tests that polyp free imgs actually shows up in training 
def test_training_sees_the_polyp_free_images(data, tmp_path):
    only_polyps = run_train(data, tmp_path / "a", name="a")
    with_normal = run_train(data, tmp_path / "b", "--negatives", "normal", name="b")
    count = lambda out: sum(1 for _ in open(Path(out["run_dir"]) / "train_log.csv")) - 1
    assert count(only_polyps) == count(with_normal) == 2
    # the run name tells you which kind of model it is
    assert Path(with_normal["run_dir"]).name == "b"
    default = train_module.main(["--train-on", "synthetic", "--negatives", "normal", "--data-root", str(data), "--out-root", str(tmp_path / "c"), "--splits-dir", str(tmp_path / "s2"), "--no-pretrained", "--img-size", "64", "--batch-size", "4", "--epochs", "1", "--workers", "0", "--device", "cpu", "--seed", "3"])
    assert Path(default["run_dir"]).name == "unet-resnet18-synthetic+neg-seed3"

# tests that a dataset cant be both polyp and polyp free
def test_a_folder_cannot_be_both_polyp_and_polyp_free(data, tmp_path):
    with pytest.raises(SystemExit, match="cannot be both"):
        run_train(data, tmp_path, "--negatives", "synthetic")

# tests that our old models from before I added negatives still works
def test_old_checkpoints_without_the_negatives_field_still_work(data, tmp_path):
    out = run_train(data, tmp_path)
    _, meta = load_checkpoint(Path(out["run_dir"]) / "best.pt")
    assert meta["negatives"] == []

# tests that calibration uses polyp free validation imgs and allows polyp test imgs for eval
def test_calibration_includes_polyp_free_validation_images_and_never_their_test_images(data, tmp_path):
    out = run_train(data, tmp_path, "--negatives", "normal")
    weights = Path(out["run_dir"]) / "best.pt"
    report = calibration.main(["--weights", str(weights), "--data-root", str(data), "--out-dir", str(tmp_path / "res"), "--no-plot", "--eval-negatives", "normal:test"])
    assert report["fitted_on"] == ["synthetic:val", "normal:val"]
    assert "normal:test" in report["eval_sets"]
    assert json.loads((weights.parent / "calibration.json").read_text())["fitted_on"] == ["synthetic:val", "normal:val"]
    for bad in ("normal:test", "normal:all"):
        with pytest.raises(SystemExit, match="validation"):
            calibration.main(["--weights", str(weights), "--data-root", str(data), "--fit-negatives", bad, "--out-dir", str(tmp_path / "x"), "--no-plot"])

# tests that eval correctly scores polyp free test imgs, records where that datset was used, and refuses to eval on imgs the model trained on
def test_evaluation_scores_polyp_free_test_images_and_refuses_ones_it_trained_on(data, tmp_path):
    out = run_train(data, tmp_path, "--negatives", "normal")
    weights = Path(out["run_dir"]) / "best.pt"
    res = evaluate.main(["--weights", str(weights), "--data-root", str(data), "--test-on", "synthetic:test", "--negatives", "normal:test", "--out-dir", str(tmp_path / "ev"), "--bootstrap", "20"])
    held_out = len(PolypDataset(data, "normal", "test", 64, seed=3, negatives=True))
    neg = res["datasets"]["normal:test"]
    assert neg["n_polyp_free"] == held_out and "specificity" in neg and 0 <= neg["specificity"]["mean"] <= 1
    assert res["negatives_in_training"] == ["normal"]
    for spec in ("normal:all", "normal:train"): 
        with pytest.raises(SystemExit, match="trained on"):
            evaluate.main(["--weights", str(weights), "--data-root", str(data), "--negatives", spec, "--out-dir", str(tmp_path / "ev2")])

# tests that a completely seperate polyp free dataset that was never trained on can be evaluated with all of its imgs
def test_a_separate_polyp_free_set_the_model_never_saw_can_still_use_all(data, tmp_path):
    make_normal(data, "other-normal", 12, seed=9)
    out = run_train(data, tmp_path, "--negatives", "normal")
    res = evaluate.main(["--weights", str(Path(out["run_dir"]) / "best.pt"), "--data-root", str(data), "--test-on", "synthetic:test", "--negatives", "other-normal:all", "--out-dir", str(tmp_path / "ev3"), "--bootstrap", "20"])
    assert res["datasets"]["other-normal:all"]["n_images"] == 12