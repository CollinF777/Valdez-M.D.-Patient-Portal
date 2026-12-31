import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import calibration
from calibration import ece_binned, fit_temperature, nll
from inference import Predictor
from make_fake_data import make_dataset
import train as train_module

# generates model scores and corresponding binary labels, true_scale=3 simulates a model that is 3x too confident
def make_scores(n=200000, true_scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    # generates random scores, *2.5 is for increasing the stdev to 2.5, the values represent simulated model logits
    z = torch.randn(n, generator=g) * 2.5
    # generates true labels
    y = (torch.rand(n, generator=g) < torch.sigmoid(z)).to(torch.uint8)
    # true_scale lets us simulate predictions that are incorrecly scalled compared to the probabilites that generated the labels
    return z * true_scale, y

# tests whether fit_temperature can identify and correct an overconfident models logits
def test_fit_recovers_the_temperature_of_an_overconfident_model():
    logits, y = make_scores(true_scale=3.0)
    assert fit_temperature(logits, y) == pytest.approx(3.0, rel=0.05)

# tests whether temp fitting can also correct an underconfident model
def test_fit_recovers_an_underconfident_model_too():
    logits, y = make_scores(true_scale=0.5)
    assert fit_temperature(logits, y) == pytest.approx(0.5, rel=0.05)

# tests if temp fitting recognizes when a models predictions are already calibrated and aovids uncessarily changing them
def test_fit_leaves_a_calibrated_model_alone():
    logits, y = make_scores(true_scale=1.0)
    assert fit_temperature(logits, y) == pytest.approx(1.0, rel=0.05)

# tests if applying the fitted temperated improves the models nll
def test_fitting_lowers_the_loss():
    logits, y = make_scores(true_scale=4.0)
    T = fit_temperature(logits, y)
    assert nll(logits, y.float(), T) < nll(logits, y.float(), 1.0)

# tests if ece is low for properly calibrated predictions and increases when those same predictions become artifically overconfident
def test_ece_is_near_zero_when_calibrated_and_large_when_overconfident():
    logits, y = make_scores(true_scale=1.0)
    good = ece_binned(torch.sigmoid(logits), y)["ece"]
    bad = ece_binned(torch.sigmoid(logits * 4), y)["ece"]
    assert good < 0.01 < 0.05 < bad

# tests if temp scaling reduces ece by atleast 80% for an overconfident set of predictions
def test_temperature_scaling_fixes_the_ece():
    logits, y = make_scores(true_scale=3.0)
    T = fit_temperature(logits, y)
    assert ece_binned(torch.sigmoid(logits / T), y)["ece"] < 0.2 * ece_binned(torch.sigmoid(logits), y)["ece"]

# tests if ece_binned calculates correct ece for a small ex where we can manually work it out
def test_ece_known_value_by_hand():
    probs = torch.tensor([0.9, 0.9, 0.9, 0.9])   
    y = torch.tensor([1, 1, 0, 0])              
    res = ece_binned(probs, y)
    assert res["ece"] == pytest.approx(0.4, abs=1e-6)  
    assert res["n"] == 4 and len(res["bins"]) == 1 and res["bins"][0]["frac_positive"] == 0.5

# tests if ece_binned correclty includes every pred even those with a prob of 1.0
def test_ece_bins_cover_every_pixel_even_at_probability_one():
    res = ece_binned(torch.tensor([0.0, 1.0, 0.5, 1.0]), torch.tensor([0, 1, 1, 1]))
    assert sum(b["count"] for b in res["bins"]) == 4


@pytest.fixture(scope="module")
# fixture that sets up our temp datasets, trained model, and directory with saved weights
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cal")
    make_dataset(tmp / "data", "synthetic", n=40, size=64, seed=11)
    make_dataset(tmp / "data", "other", n=20, size=64, seed=12)
    out = train_module.main(["--train-on", "synthetic", "--data-root", str(tmp / "data"), "--out-root", str(tmp / "w"), "--splits-dir", str(tmp / "s"), "--no-pretrained", "--img-size", "64", "--batch-size", "4", "--epochs", "3", "--workers", "0", "--device", "cpu", "--run-name", "cal", "--lr", "2e-3"])
    return tmp, Path(out["run_dir"])

# tests that the calibration script correcly saves its fitted temp and that the inference temp loads and uses it
def test_script_writes_calibration_json_that_the_service_reads(run):
    tmp, run_dir = run
    report = calibration.main(["--weights", str(run_dir / "best.pt"), "--data-root", str(tmp / "data"), "--eval-on", "synthetic:test", "other:all", "--out-dir", str(tmp / "res"), "--batch-size", "4"])
    cal = json.loads((run_dir / "calibration.json").read_text())
    assert cal["temperature"] == pytest.approx(report["temperature"]) and cal["fitted_on"] == ["synthetic:val"]
    assert Predictor.from_checkpoint(run_dir / "best.pt").temperature == pytest.approx(report["temperature"])
    assert set(report["eval_sets"]) == {"synthetic:test", "other:all"}
    fit = report["fit_set"]
    assert fit["after"]["nll"] <= fit["before"]["nll"] + 1e-6 
    assert (tmp / "res" / "calibration_report.json").exists() and (tmp / "res" / "calibration_reliability.png").exists()

# tests that the calibration script prevents us from fitting a temp using test data
def test_refuses_to_fit_on_test_images(run):
    tmp, run_dir = run
    with pytest.raises(SystemExit, match="validation"):
        calibration.main(["--weights", str(run_dir / "best.pt"), "--data-root", str(tmp / "data"), "--fit-on", "synthetic:test", "--out-dir", str(tmp / "res2"), "--no-plot"])
    with pytest.raises(SystemExit, match="validation"):
        calibration.main(["--weights", str(run_dir / "best.pt"), "--data-root", str(tmp / "data"), "--fit-on", "synthetic:all", "--out-dir", str(tmp / "res2"), "--no-plot"])