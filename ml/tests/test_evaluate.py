import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import calibration
import evaluate
from datasets import PolypDataset
from evaluate import bootstrap_ci, dice_iou, finding_correct, summarize
from inference import Predictor
from make_fake_data import make_dataset
import train as train_module

# tests that dice_iou correclty calculates by checking manually
def test_dice_iou_by_hand():
    gt = np.zeros((4, 4), bool)
    gt[:2] = True           
    pred = np.zeros((4, 4), bool)
    pred[:1] = True         
    dice, iou = dice_iou(pred, gt)
    assert dice == pytest.approx(2 / 3) and iou == pytest.approx(0.5)
    assert dice_iou(np.zeros((4, 4), bool), gt) == (0.0, 0.0) 
    assert all(math.isnan(x) for x in dice_iou(np.zeros((4, 4), bool), np.zeros((4, 4), bool))) 

# this has pytest run the same test multiple times with these different scenarios
@pytest.mark.parametrize("is_pos,detected,iou,expected", [
    (True, True, 0.8, True), (True, True, 0.5, True), (True, True, 0.49, False), # found but in the wrong place
    (True, False, 0.9, False), # mask overlaps but did not count as detected
    (False, False, float("nan"), True), (False, True, float("nan"), False), # false alarm
])
# tests if finding_correct correctly determines if a model found a polyp, localized it wiell, and avoided detecting anything in a polyp free img
def test_finding_correct_rules(is_pos, detected, iou, expected):
    assert finding_correct(is_pos, detected, iou, 0.5) is expected

# tests whether our bootstrap ci interval contains sample mean, becomes narrower with more observations, handles a single observation, produces reproducible results
def test_bootstrap_interval_contains_the_mean_and_shrinks_with_more_data():
    rng = np.random.default_rng(0)
    small, large = rng.random(20), rng.random(2000)
    lo, hi = bootstrap_ci(small)
    assert lo <= small.mean() <= hi
    lo2, hi2 = bootstrap_ci(large)
    assert (hi2 - lo2) < (hi - lo)
    assert all(math.isnan(x) for x in bootstrap_ci([0.5])) 
    assert bootstrap_ci(small, seed=1) == bootstrap_ci(small, seed=1)  

# helper function that creates a dict representing eval results for one img
def row(positive, detected, conf, dice=0.8, iou=0.7, correct=None):
    return {"is_positive": positive, "detected": detected, "confidence": conf, "dice": dice if positive else float("nan"), "iou": iou if positive else float("nan"), "correct": finding_correct(positive, detected, iou, 0.5) if correct is None else correct}

# tests whether summarize correctly calculates img count, sensitivity, specificity, dice, and overall finding correctness with both polyp and polyp free imgs present
def test_summarize_separates_sensitivity_and_specificity():
    rows = [row(True, True, 0.9), row(True, True, 0.8), row(True, False, 0.2, dice=0.0, iou=0.0), row(False, False, 0.95), row(False, True, 0.6)]
    s = summarize(rows, n_boot=200)
    assert (s["n_images"], s["n_polyp"], s["n_polyp_free"]) == (5, 3, 2)
    assert s["sensitivity"]["mean"] == pytest.approx(2 / 3)
    assert s["specificity"]["mean"] == pytest.approx(0.5)
    assert s["dice"]["mean"] == pytest.approx((0.8 + 0.8 + 0.0) / 3)
    assert s["finding_correct"]["mean"] == pytest.approx(3 / 5)  

# tests that summarize avoids reporting specificty when the eval dataset has no polyp-free imgs
def test_summarize_without_polyp_free_images_reports_no_specificity():
    s = summarize([row(True, True, 0.9)] * 3, n_boot=100)
    assert "specificity" not in s


@pytest.fixture(scope="module")
# preps dataset, trains a small model, and returns paths needed for eval tests
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ev")
    data = tmp / "data"
    make_dataset(data, "synthetic", n=50, size=64, seed=21)
    make_dataset(data, "other", n=14, size=80, seed=22)
    neg = data / "normal" / "images"
    neg.mkdir(parents=True)
    rng = np.random.default_rng(5)
    # creates 12 polyp free imgs
    for i in range(12):
        Image.fromarray((rng.normal(0.45, 0.05, (64, 64, 3)).clip(0, 1) * 255).astype("uint8")).save(neg / f"n{i}.png")
    out = train_module.main(["--train-on", "synthetic", "--data-root", str(data), "--out-root", str(tmp / "w"), "--splits-dir", str(tmp / "s"), "--no-pretrained", "--img-size", "64", "--batch-size", "4", "--epochs", "4", "--workers", "0", "--device", "cpu", "--run-name", "ev", "--lr", "2e-3", "--seed", "3"])
    return tmp, data, Path(out["run_dir"])

# helper function that converts csv into a dict with the header being the keys
def read_csv(path):
    return list(csv.DictReader(open(path)))

# tests if the eval script processes multiple datasets, calculates expected metrics, and generates correct CSV and JSON reports
def test_evaluate_end_to_end_files_and_numbers(setup):
    tmp, data, run = setup
    out = tmp / "out"
    res = evaluate.main(["--weights", str(run / "best.pt"), "--data-root", str(data), "--test-on", "synthetic:test", "other:all", "--negatives", "normal:all", "--out-dir", str(out), "--bootstrap", "100"])
    rows = read_csv(out / "per_image.csv")
    n_test = len(PolypDataset(data, "synthetic", "test", 64, seed=3))
    assert len(rows) == n_test + 14 + 12
    assert set(rows[0]) == set(evaluate.CSV_FIELDS)
    assert {r["dataset"] for r in rows} == {"synthetic:test", "other:all", "normal:all"}
    # the CSV agrees with the summary
    syn = [r for r in rows if r["dataset"] == "synthetic:test"]
    assert res["datasets"]["synthetic:test"]["n_images"] == len(syn)
    assert res["datasets"]["synthetic:test"]["dice"]["mean"] == pytest.approx(np.mean([float(r["dice"]) for r in syn]), abs=1e-5)
    # polyp-free images are scored as negatives
    neg = [r for r in rows if r["dataset"] == "normal:all"]
    assert all(r["is_positive"] == "False" and r["dice"] == "nan" for r in neg)
    assert res["datasets"]["normal:all"]["n_polyp_free"] == 12 and "specificity" in res["datasets"]["normal:all"]
    assert json.loads((out / "summary.json").read_text())["train_on"] == ["synthetic"]
    for r in rows:
        assert 0 <= float(r["confidence"]) <= 1

# tests if eval recreates the exact same dataset split used during training which prevents imgs from being accidentally evaluated using the wrong split
def test_uses_the_training_seed_so_the_test_split_matches(setup):
    tmp, data, run = setup
    out = tmp / "out_seed"
    evaluate.main(["--weights", str(run / "best.pt"), "--data-root", str(data), "--test-on", "synthetic:test", "--out-dir", str(out), "--bootstrap", "50"])
    evaluated = {r["name"] for r in read_csv(out / "per_image.csv")}
    listed = set((tmp / "s" / "synthetic_test.txt").read_text().split())  
    assert evaluated == listed
    train_names = set((tmp / "s" / "synthetic_train.txt").read_text().split())
    assert not evaluated & train_names

# tests the the eval script calculates dice and conf correclty for a single omg
def test_matches_an_independent_calculation_for_one_image(setup):
    tmp, data, run = setup
    out = tmp / "out_one"
    evaluate.main(["--weights", str(run / "best.pt"), "--data-root", str(data), "--test-on", "synthetic:test", "--out-dir", str(out), "--limit", "1", "--bootstrap", "50"])
    r = read_csv(out / "per_image.csv")[0]
    ds = PolypDataset(data, "synthetic", "test", 64, seed=3)
    img_path, mask_path = ds.pairs[0]
    gt = np.array(Image.open(mask_path).convert("L")) > 127
    # generates independent prediction through our prediction service with same img
    pred = Predictor.from_checkpoint(run / "best.pt").predict(Image.open(img_path), with_heatmap=False)
    inter = (pred.mask & gt).sum()
    assert float(r["dice"]) == pytest.approx(2 * inter / (pred.mask.sum() + gt.sum()), abs=1e-5)
    assert float(r["confidence"]) == pytest.approx(pred.confidence, abs=1e-5)

# tests that eval script prevents models from being evaluated on datasets or splits they were trained on
def test_refuses_to_evaluate_on_training_images(setup):
    tmp, data, run = setup
    for spec in ("synthetic:all", "synthetic:train"):
        with pytest.raises(SystemExit, match="trained on"):
            evaluate.main(["--weights", str(run / "best.pt"), "--data-root", str(data), "--test-on", spec, "--out-dir", str(tmp / "x")])

# tests that the eval script detects a saved calibration temp, applies it, and reports the model is calibrated
def test_picks_up_calibration_and_reports_it(setup):
    tmp, data, run = setup
    calibration.main(["--weights", str(run / "best.pt"), "--data-root", str(data), "--out-dir", str(tmp / "calres"), "--no-plot"])
    try:
        res = evaluate.main(["--weights", str(run / "best.pt"), "--data-root", str(data), "--test-on", "synthetic:test", "--out-dir", str(tmp / "out_cal"), "--bootstrap", "50"])
        assert res["calibrated"] is True and res["temperature"] != 1.0
    finally:
        (run / "calibration.json").unlink()

# tests that changing min predicted polyp area changes which predictions count as detections and if the eval report records that setting
def test_min_area_setting_changes_what_counts_as_a_detection_and_is_recorded(setup):
    tmp, data, run = setup
    res = evaluate.main(["--weights", str(run / "best.pt"), "--data-root", str(data), "--test-on", "synthetic:test", "--out-dir", str(tmp / "out_area"), "--min-area-frac", "1.5", "--bootstrap", "20"])   # impossible to reach: nothing can count as a polyp
    s = res["datasets"]["synthetic:test"]
    assert res["min_area_frac"] == 1.5 and s["sensitivity"]["mean"] == 0.0 and s["finding_correct"]["mean"] == 0.0