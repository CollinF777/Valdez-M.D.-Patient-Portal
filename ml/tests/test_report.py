import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import report

# helper that creates a dict containing metrics avg val, 95% ci, and sample size
def stat(mean, lo, hi, n=100):
    return {"mean": mean, "ci95": [lo, hi], "n": n}

# helper that creates a dict containing model training info, calibration settings, and eval results for diff datasets
def summary(train_on, datasets, calibrated=True):
    return {"train_on": train_on, "calibrated": calibrated, "temperature": 1.7, "iou_correct": 0.5, "datasets": datasets}


A = summary(["kvasir-seg"], {
    "kvasir-seg:test": {"n_images": 100, "dice": stat(0.90, 0.88, 0.92), "iou": stat(0.83, 0.81, 0.85), "sensitivity": stat(0.99, 0.97, 1.0)},
    "etis-larib:all": {"n_images": 196, "dice": stat(0.55, 0.50, 0.60, 196), "iou": stat(0.45, 0.40, 0.50, 196), "sensitivity": stat(0.80, 0.74, 0.85, 196)},
})
B = summary(["kvasir-seg", "cvc-clinicdb"], {
    "kvasir-seg:test": {"n_images": 100, "dice": stat(0.89, 0.87, 0.91), "iou": stat(0.82, 0.80, 0.84)},
    "etis-larib:all": {"n_images": 196, "dice": stat(0.62, 0.57, 0.67, 196), "iou": stat(0.52, 0.47, 0.57, 196)},
    "normal:all": {"n_images": 50, "specificity": stat(0.94, 0.86, 0.99, 50), "finding_correct": stat(0.94, 0.86, 0.99, 50)},
}, calibrated=False)

# tests that generated markdown report contains required metric tables, identifies in-dist datasets, labels uncal mode, and saves md file
def test_tables_have_rows_columns_and_in_distribution_marks(tmp_path):
    for name, data in (("a.json", A), ("b.json", B)):
        (tmp_path / name).write_text(json.dumps(data))
    md = report.main([str(tmp_path / "a.json"), str(tmp_path / "b.json"), "--out", str(tmp_path / "t")])
    assert "### Dice" in md and "### IoU" in md and "### Sensitivity" in md and "### Specificity" in md
    # in-distribution cell is marked
    assert "| kvasir-seg | 0.900 [0.880, 0.920] †" in md
    # held-out dataset is not
    assert "0.550 [0.500, 0.600] |" in md and "0.550 [0.500, 0.600] †" not in md
    # uncalibrated runs are labelled as such
    assert "| kvasir-seg + cvc-clinicdb (uncalibrated) |" in md
    assert "etis-larib:all (n=196)" in md
    assert (tmp_path / "t.md").read_text() == md

# tests that missing metrics and datasets were never evaluated and are clearly labeled 
def test_missing_metrics_and_untested_datasets_are_labelled_not_blank(tmp_path):
    for name, data in (("a.json", A), ("b.json", B)):
        (tmp_path / name).write_text(json.dumps(data))
    md = report.main([str(tmp_path / "a.json"), str(tmp_path / "b.json"), "--out", str(tmp_path / "t")])
    spec = md.split("### Specificity")[1].split("###")[0]
    # run A never saw the polyp-free set, run B did
    assert "not tested" in spec and "0.940 [0.860, 0.990]" in spec
    dice = md.split("### Dice")[1].split("###")[0]
    # polyp-free set has no Dice
    assert "n/a" in dice

# tests that the generated csv contains every available metric in long format, with the correct values, sample sizes, and in dist labels
def test_csv_has_every_number_in_long_format(tmp_path):
    for name, data in (("a.json", A), ("b.json", B)):
        (tmp_path / name).write_text(json.dumps(data))
    report.main([str(tmp_path / "a.json"), str(tmp_path / "b.json"), "--out", str(tmp_path / "t")])
    rows = list(csv.DictReader(open(tmp_path / "t.csv")))
    # A: 3 metrics x 2 sets B: Dice+IoU on 2 sets, specificity+findings-correct on the polyp-free set
    assert len(rows) == 3 * 2 + (2 + 2 + 2)
    one = next(r for r in rows if r["trained_on"] == "kvasir-seg" and r["tested_on"] == "etis-larib:all" and r["metric"] == "dice")
    assert float(one["mean"]) == 0.55 and one["in_distribution"] == "False" and one["n"] == "196"