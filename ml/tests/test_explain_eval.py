import csv
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import explain_eval as ee
from make_fake_data import make_dataset
from model import ResNetUNet
import train as train_module

# helper that makes a boolean mask with a rectangluar region of True to represent a polyp
def square(h=20, w=20, r0=5, r1=10, c0=5, c1=10):
    m = np.zeros((h,w), bool)
    m[r0:r1, c0:c1] = True
    return m

# tests that a heatmap overlapping the polyp perfectly recieves perfect localization scores
def test_heat_on_the_polyp_scores_well():
    gt = square()
    heat = np.zeros((20, 20), np.float32)
    heat[gt] = 1.0
    m = ee.localization_metrics(heat, gt)
    assert m["pointing_hit"] is True
    assert m["energy_in_polyp"] == pytest.approx(1.0)
    # 16x better than spreading heat evenly
    assert m["energy_ratio"] == pytest.approx(1 / gt.mean()) 
    assert m["heat_iou"] == pytest.approx(1.0)

# tests that a heatmap highlighting an area outside the polyp gets poor localization scores
def test_heat_elsewhere_scores_badly():
    gt = square()
    heat = np.zeros((20, 20), np.float32)
    heat[15:19, 15:19] = 1.0
    m = ee.localization_metrics(heat, gt)
    assert m["pointing_hit"] is False and m["energy_in_polyp"] == 0 and m["heat_iou"] == 0

# tests that an evenly distributed heat produces an energy ratio of 1.0
def test_uniform_heat_has_energy_ratio_one():
    gt = square()
    m = ee.localization_metrics(np.ones((20, 20), np.float32), gt)
    assert m["energy_ratio"] == pytest.approx(1.0)

# tests that an empty heatmap returns nan
def test_all_zero_heat_gives_nan_not_a_crash():
    m = ee.localization_metrics(np.zeros((20, 20), np.float32), square())
    assert math.isnan(m["energy_in_polyp"]) and math.isnan(m["energy_ratio"])

# tests that pixels are orders from hottest to coldest and that values are shuffled consistently using the same random seed
def test_order_is_hottest_first_and_ties_are_random_but_reproducible():
    heat = torch.tensor([[0.1, 0.9], [0.5, 0.0]])
    assert ee.order_pixels(heat, torch.Generator().manual_seed(0)).tolist() == [1, 2, 0, 3]
    flat = torch.zeros(10, 10)
    a = ee.order_pixels(flat, torch.Generator().manual_seed(1))
    b = ee.order_pixels(flat, torch.Generator().manual_seed(1))
    c = ee.order_pixels(flat, torch.Generator().manual_seed(2))
    assert torch.equal(a, b) and not torch.equal(a, c)

# helper that creates a scoring function that measures the avg pixel intenstity within a specified region
def linear_score_fn(region):
    return lambda batch: batch[:, 0][:, region].mean(dim=1)

# tests that deletion and insertion curves start and end with the expected model scores
def test_curves_have_the_right_endpoints():
    x = torch.ones(1, 3, 16, 16)
    region = torch.zeros(16, 16, dtype=torch.bool)
    region[4:12, 4:12] = True
    order = torch.arange(256)
    dele = ee.perturbation_scores(linear_score_fn(region), x, order, 8, "deletion")
    ins = ee.perturbation_scores(linear_score_fn(region), x, order, 8, "insertion")
     # all pixels hidden = no signal left
    assert dele[0] == pytest.approx(1.0) and dele[-1] == pytest.approx(0.0)
    assert ins[0] == pytest.approx(0.0) and ins[-1] == pytest.approx(1.0)

# tests that a correct heatmap produces better deletion and insertion scores than random px ordering
def test_a_heatmap_that_marks_the_pixels_the_model_uses_has_positive_gains():
    torch.manual_seed(0)
    x = torch.ones(1, 3, 16, 16)
    region = torch.zeros(16, 16, dtype=torch.bool)
    # the model only looks at the left half (50% of pixels)
    region[:, :8] = True
    # a perfect explanation
    good_heat = region.float()
    m = ee.faithfulness_metrics(linear_score_fn(region), x, good_heat, steps=16, random_trials=5, seed=0)
    # score hits 0 once the left half is gone
    assert m["deletion_auc"] == pytest.approx(0.25, abs=0.04)
    # random order = score falls steadily
    assert m["deletion_auc_random"] == pytest.approx(0.5, abs=0.08)
    assert m["deletion_gain"] > 0.15 and m["insertion_gain"] > 0.15

# tests that a incorrect heatmap highlighting irrelvant pixels produces worse faithfulness score than random ordering
def test_a_heatmap_that_marks_the_wrong_pixels_has_negative_gains():
    x = torch.ones(1, 3, 16, 16)
    region = torch.zeros(16, 16, dtype=torch.bool)
    region[:, :8] = True
    # points at pixels the model ignores
    bad_heat = (~region).float()
    m = ee.faithfulness_metrics(linear_score_fn(region), x, bad_heat, steps=16, random_trials=5, seed=0)
    assert m["deletion_gain"] < -0.15 and m["insertion_gain"] < -0.15

# tests that faithfulness metrics return nan when the og img produces a zero score
def test_zero_score_image_gives_nan_instead_of_dividing_by_zero():
    x = torch.zeros(1, 3, 8, 8)
    region = torch.ones(8, 8, dtype=torch.bool)
    m = ee.faithfulness_metrics(linear_score_fn(region), x, torch.rand(8, 8), steps=4, random_trials=1, seed=0)
    assert all(math.isnan(v) for v in m.values())

# tests that correlation function correctly identifies perfect positive, perfect negative, and unrelated correlations
def test_correlation_helper():
    a = torch.rand(10, 10)
    assert ee.correlation(a, a) == pytest.approx(1.0)
    assert ee.correlation(a, -a) == pytest.approx(-1.0)
    assert math.isnan(ee.correlation(a, torch.zeros(10, 10)))

# tests that the same model produces consistent heatmaps while models with diff random weights produce diff heatmaps
def test_randomizing_the_weights_changes_the_heatmap():
    torch.manual_seed(0)
    x = torch.randn(1, 3, 64, 64)
    m1 = ResNetUNet("resnet18", pretrained=False).eval()
    m2 = ResNetUNet("resnet18", pretrained=False).eval()
    h1, region, _ = ee.heatmap_and_region(m1, x)
    # a random model may call nothing a polyp, so explain a fixed area instead
    if h1 is None: 
        region = torch.ones(1, 1, 64, 64, dtype=torch.bool)
        h1, _, _ = ee.heatmap_and_region(m1, x, region=region)
    h1b, _, _ = ee.heatmap_and_region(m1, x, region=region)
    # same area, different weights
    h2, _, _ = ee.heatmap_and_region(m2, x, region=region) 
    # same model, same heatmap
    assert ee.correlation(h1, h1b) == pytest.approx(1.0, abs=1e-5)
     # different weights, different heatmap
    assert abs(ee.correlation(h1, h2)) < 0.999 


@pytest.fixture(scope="module")
# creates datasets, trains a model, provides temp dir and model path for other tests
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("exp")
    make_dataset(tmp / "data", "synthetic", n=40, size=64, seed=31)
    make_dataset(tmp / "data", "other", n=8, size=64, seed=32)
    out = train_module.main(["--train-on", "synthetic", "--data-root", str(tmp / "data"), "--out-root", str(tmp / "w"), "--splits-dir", str(tmp / "s"), "--no-pretrained", "--img-size", "64", "--batch-size", "4", "--epochs", "6", "--workers", "0", "--device", "cpu", "--run-name", "ex", "--lr", "2e-3"])
    return tmp, Path(out["run_dir"])

# tests the complete explanation eval pipeline verifying output files, dataset counts, and that generated metrics contain valid vals
def test_end_to_end_writes_files_with_sane_values(run):
    tmp, run_dir = run
    res = ee.main(["--weights", str(run_dir / "best.pt"), "--data-root", str(tmp / "data"), "--datasets", "synthetic:test", "other:all", "--steps", "4", "--random-trials", "1", "--out-dir", str(tmp / "out"), "--bootstrap", "50"])
    rows = list(csv.DictReader(open(tmp / "out" / "explain_per_image.csv")))
    assert set(rows[0]) == set(ee.FIELDS)
    total = sum(s["n_scored"] + s["n_skipped_not_detected"] for s in res["datasets"].values())
    assert total == len(__import__("datasets").PolypDataset(tmp / "data", "synthetic", "test", 64, seed=42)) + 8
    assert len(rows) == sum(s["n_scored"] for s in res["datasets"].values())
    for r in rows:
        assert r["pointing_hit"] in ("True", "False")
        assert 0 <= float(r["energy_in_polyp"]) <= 1
        assert 0 <= float(r["heat_iou"]) <= 1
        assert -1 <= float(r["randomization_corr"]) <= 1
    for s in res["datasets"].values():
        if s["n_scored"]:
            assert 0 <= s["pointing_hit"]["mean"] <= 1

# tests that the eval pipeline refuses to generate explanations for imgs used to train the model
def test_refuses_to_explain_training_images(run):
    tmp, run_dir = run
    with pytest.raises(SystemExit, match="trained on"):
        ee.main(["--weights", str(run_dir / "best.pt"), "--data-root", str(tmp / "data"), "--datasets", "synthetic:train"])


@pytest.fixture(scope="module")
# creates a 96x96 synthetic dataset, trains a model, and verifies that it achieves a dice score above 0.8 for slower tests
def trained_96(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("exp96")
    make_dataset(tmp / "data", "synthetic", n=60, size=96, seed=31)
    out = train_module.main(["--train-on", "synthetic", "--data-root", str(tmp / "data"), "--out-root", str(tmp / "w"), "--splits-dir", str(tmp / "s"), "--no-pretrained", "--img-size", "96", "--batch-size", "8", "--epochs", "10", "--workers", "0", "--device", "cpu", "--run-name", "r96", "--lr", "2e-3"])
    assert out["best_dice"] > 0.8
    return tmp, Path(out["run_dir"])


@pytest.mark.slow
@pytest.mark.parametrize("method", ["probability", "gradcam", "ig"])
# tests that prob, gradcam, and integrated gradients produce non empty, accurately localized, and faithful heatmaps on a trained model
def test_every_method_gives_non_blank_well_placed_and_faithful_maps_on_a_trained_model(trained_96, method):
    tmp, run_dir = trained_96
    from inference import Predictor
    predictor = Predictor.from_checkpoint(run_dir / "best.pt")
    rows, skipped, empty = ee.evaluate_explanations(predictor, "synthetic", "all", tmp / "data", 42, 6, 2, 16, True, "up1", method, 12)
    assert empty == 0 and len(rows) >= 12
    s = ee.summarize(rows, 50)
    assert s["pointing_hit"]["mean"] > 0.9
    assert s["energy_ratio"]["mean"] > 2.5
    assert s["deletion_gain"]["mean"] > 0.1 and s["insertion_gain"]["mean"] > 0.05
    assert -1 <= s["randomization_corr"]["mean"] <= 1


@pytest.mark.slow
# tests that using resnets deepest layer for gradcam produces mostly blank heatmaps on the trained model
def test_deepest_gradcam_layer_is_blank_on_a_trained_model_which_is_why_it_is_not_used(trained_96):
    tmp, run_dir = trained_96
    from inference import Predictor
    predictor = Predictor.from_checkpoint(run_dir / "best.pt")
    _, _, empty = ee.evaluate_explanations(predictor, "synthetic", "all", tmp / "data", 42, 4, 1, 12, False, "layer4", "gradcam")
    # records the measured behaviour so nobody switches layers without checking
    assert empty >= 8

# tests that every supported heatmap method produces correctly shapped, normalized outputs and that unsupoorted methods raise a valueerror
def test_compute_heat_shapes_and_unknown_method():
    torch.manual_seed(0)
    model = ResNetUNet("resnet18", pretrained=False).eval()
    x = torch.randn(1, 3, 64, 64)
    region = torch.ones(1, 1, 64, 64, dtype=torch.bool)
    for method in ee.HEAT_METHODS:
        heat, reg, logits = ee.compute_heat(model, x, method, region=region, ig_steps=4)
        assert heat.shape == (64, 64) and 0 <= heat.min() and heat.max() <= 1 and logits.shape == (1, 1, 64, 64)
    with pytest.raises(ValueError):
        ee.compute_heat(model, x, "magic")

# tests that the cli runs integrated gradients and correctly records the selected method
def test_cli_with_ig_runs_and_records_the_method(run):
    tmp, run_dir = run
    res = ee.main(["--weights", str(run_dir / "best.pt"), "--data-root", str(tmp / "data"), "--datasets", "other:all", "--method", "ig", "--ig-steps", "4", "--steps", "3", "--random-trials", "1", "--limit", "3", "--out-dir", str(tmp / "o_ig"), "--bootstrap", "20"])
    assert res["method"] == "ig" and res["cam_layer"] is None