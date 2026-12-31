import csv
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import threshold_analysis as ta
from threshold_analysis import (auroc_low_confidence_means_error, choose_tau, stats_at, sweep)

# helper that converts float to floating point numpy arr and correct to bool numpy arr
def arr(conf, correct):
    return np.array(conf, dtype=float), np.array(correct, dtype=bool)

# tests that stats_at calcuates review rates correc;y and how many model mistakes are captured at a given conf threshold
def test_stats_on_a_toy_case_by_hand():
    conf, ok = arr([0.1, 0.2, 0.9, 0.95], [False, False, True, True])
    s = stats_at(conf, ok, 0.5)
    assert s["n_flagged"] == 2 and s["flag_rate"] == 0.5
    assert s["error_capture"] == 1.0 and s["flag_precision"] == 1.0 and s["residual_error_rate"] == 0.0
    assert s["baseline_error_rate"] == 0.5
    # a threshold that flags only one of the two mistakes
    s = stats_at(conf, ok, 0.15)
    assert s["error_capture"] == 0.5 and s["residual_error_rate"] == pytest.approx(1 / 3)

# tests that a prediction is flagged only when its confidence is less than the threshold
def test_flagging_uses_strictly_below_the_threshold():
    conf, ok = arr([0.5, 0.5], [False, True])
     # confidence equal to the threshold is not flagged
    assert stats_at(conf, ok, 0.5)["n_flagged"] == 0  
    assert stats_at(conf, ok, 0.51)["n_flagged"] == 2

# tests that increasing conf threshold never decteases percent of preds flagged or percent of mistakes captured
def test_sweep_is_monotonic():
    rng = np.random.default_rng(0)
    conf = rng.random(500)
    ok = rng.random(500) < conf  
    t = sweep(conf, ok)
    assert [r["flag_rate"] for r in t] == sorted(r["flag_rate"] for r in t)
    assert [r["error_capture"] for r in t] == sorted(r["error_capture"] for r in t)
    assert t[0]["flag_rate"] == 0 and t[-1]["flag_rate"] == 1 and t[-1]["error_capture"] == 1 

# tests that choose_tau selects the lowest threshold that captures at least the requested percent of mistakes
def test_choose_lowest_threshold_meeting_the_capture_target():
    conf, ok = arr([0.1, 0.2, 0.9, 0.95], [False, False, True, True])
    t = sweep(conf, ok)
    chosen = choose_tau(t, target_capture=1.0)
    # just above the highest-confidence mistake (0.2)
    assert chosen["tau"] == pytest.approx(0.21)
    assert chosen["error_capture"] == 1.0
    half = choose_tau(t, target_capture=0.5)
    assert half["tau"] == pytest.approx(0.11) and half["flag_rate"] == 0.25

# tests that when the system has a max review budget it captures as many mistakes as possible without exceeding budget
def test_choose_with_a_flag_budget_catches_as_much_as_it_can():
    conf, ok = arr([0.1, 0.2, 0.9, 0.95], [False, False, True, True])
    chosen = choose_tau(sweep(conf, ok), max_flag_rate=0.25)
    assert chosen["flag_rate"] <= 0.25 and chosen["error_capture"] == 0.5
    # the highest tau that still flags only one case
    assert chosen["tau"] == pytest.approx(0.2)    

# tests that the system handles a target that cannot be achieved and reports it couldnt meet it
def test_unreachable_target_flags_everything_and_says_so():
    conf, ok = arr([0.9, 0.95], [True, True]) 
    chosen = choose_tau(sweep(conf, ok), target_capture=0.9)
    assert "no threshold reached" in chosen["policy"] and chosen["flag_rate"] == 1

# tests that AUROC calc correctly measures how well low conf identifies incorrect predictions  
def test_auroc_perfect_random_and_inverted():
    assert auroc_low_confidence_means_error(*arr([0.1, 0.2, 0.8, 0.9], [False, False, True, True])) == 1.0
    assert auroc_low_confidence_means_error(*arr([0.8, 0.9, 0.1, 0.2], [False, False, True, True])) == 0.0
    assert auroc_low_confidence_means_error(*arr([0.5, 0.5, 0.5, 0.5], [False, False, True, True])) == 0.5   
    rng = np.random.default_rng(1)
    c = rng.random(4000)
    assert auroc_low_confidence_means_error(c, rng.random(4000) < 0.5) == pytest.approx(0.5, abs=0.03)
    assert math.isnan(auroc_low_confidence_means_error(*arr([0.5, 0.6], [True, True])))

# helper that writes a list of dicts into a csv file
def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, ["dataset", "confidence", "correct"])
        w.writeheader()
        w.writerows(rows)

# helper the generates artificial eval records, allows test to control how useful conf is at predicting mistakes
def synthetic_rows(dataset, n, seed, skill=1.0):
    rng = np.random.default_rng(seed)
    conf = rng.random(n)
    ok = rng.random(n) < (0.5 + skill * (conf - 0.5))
    return [{"dataset": dataset, "confidence": f"{c:.4f}", "correct": bool(o)} for c, o in zip(conf, ok)]

# tests that the complete threshold selection script reads val and test csv files, chooses a threshold, evals each dataset, and generates expected output files
def test_cli_end_to_end_writes_outputs_and_reports_each_test_dataset(tmp_path):
    write_csv(tmp_path / "val.csv", synthetic_rows("a:val", 600, 1))
    write_csv(tmp_path / "test.csv", synthetic_rows("a:test", 300, 2) + synthetic_rows("b:all", 200, 3, skill=0.2))
    res = ta.main(["--val", str(tmp_path / "val.csv"), "--test", str(tmp_path / "test.csv"), "--target-error-capture", "0.9", "--out-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "threshold.json").exists() and (tmp_path / "out" / "sweep_validation.csv").exists()
    assert (tmp_path / "out" / "threshold_curve.png").exists()
    assert res["validation"]["error_capture"] >= 0.9
    assert set(res["test"]) == {"ALL", "a:test", "b:all"}
    assert res["test"]["a:test"]["n"] == 300 and res["test"]["b:all"]["n"] == 200
    assert res["env_line"] == f"LOW_CONFIDENCE_THRESHOLD={res['chosen']['tau']:.2f}"
    # a dataset where confidence is uninformative shows a weaker AUROC than one where it is informative
    assert res["test"]["b:all"]["confidence_auroc_for_errors"] < res["test"]["a:test"]["confidence_auroc_for_errors"]

# tests that users are warned when there isnt enough validation data to reliably choose a threshold hold or when conf doesnt meaninfully distinguish mistakes from predictions
def test_warns_when_there_are_too_few_mistakes_and_when_confidence_is_useless(tmp_path):
    write_csv(tmp_path / "few.csv", [{"dataset": "a:val", "confidence": f"{0.5 + i / 100:.2f}", "correct": i != 3} for i in range(40)])
    res = ta.main(["--val", str(tmp_path / "few.csv"), "--out-dir", str(tmp_path / "o1")])
    assert any("Only 1 mistakes" in w for w in res["warnings"])

    write_csv(tmp_path / "noise.csv", synthetic_rows("a:val", 800, 5, skill=0.0))
    res = ta.main(["--val", str(tmp_path / "noise.csv"), "--out-dir", str(tmp_path / "o2")])
    assert any("barely separates" in w for w in res["warnings"])