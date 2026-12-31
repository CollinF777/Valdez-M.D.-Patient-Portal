'''
Combines eval results from several training runs into the papers cross dataset tables

python report.py results/kvasir/test/summary.json results/clinicdb/test/summary.json results/both/test/summary.json --out results/cross_dataset

rows are the models (what each were trained on). Columns are the datasets it was tested on. A dagger marks a test set drawn from the same dataset
the model was trained on (in-dstribution), the unmarked cells are the cross-dataset results that shows whether or not the model generalizes.
Writes <out>.md for the tables and <out>.csv for every number in long format
'''
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

METRICS = [("dice", "Dice"), ("iou", "IoU"), ("sensitivity", "Sensitivity (polyp images where a polyp was found)"), ("specificity", "Specificity (polyp-free images left clear)"), ("finding_correct", "Findings correct")]

# loads multiple json result files and combines them into one list
def load(paths) -> list[dict]:
    runs = []
    for p in paths:
        data = json.loads(Path(p).read_text())
        data["_path"] = str(p)
        runs.append(data)
    return runs

# creates a readable label describing which datasets were used to train a model and whether it was calibrated
def row_label(run: dict) -> str:
    return " + ".join(run["train_on"]) + (" (uncalibrated)" if not run.get("calibrated", True) else "")

# determines whether an eval dataset was used during model training 
def in_distribution(run: dict, dataset_key: str) -> bool:
    return dataset_key.split(":")[0] in run["train_on"]

# formats a metrics mean and conf interval into a readable string for a table
def cell(stat: dict | None) -> str:
    if not stat or math.isnan(stat["mean"]):
        return "n/a"
    lo, hi = stat["ci95"]
    ci = "" if math.isnan(lo) else f" [{lo:.3f}, {hi:.3f}]"
    return f"{stat['mean']:.3f}{ci}"

# takes eval results from multiple model runs and combines them into one cross dataset comparison report
def build(runs: list[dict]) -> tuple[str, list[dict]]:
    columns = []
    # collects aall dataset names
    for run in runs:
        for key in run["datasets"]:
            if key not in columns:
                columns.append(key)

    md = ["Values are the mean over images with a 95% confidence interval (bootstrap). † = test set from the model's own training dataset.", ""]
    long_rows = []
    for metric, title in METRICS:
        # checks if the metric exists
        present = any(metric in run["datasets"][k] for run in runs for k in run["datasets"])
        if not present:
            continue
        # creates a sepearate markdown table for each metric
        md += [f"### {title}", "", "| Trained on | " + " | ".join(f"{c} (n={max((r['datasets'][c]['n_images'] for r in runs if c in r['datasets']), default=0)})" for c in columns) + " |", "|---|" + "---|" * len(columns)]
        # build each models result rows
        for run in runs:
            cells = []
            for c in columns:
                s = run["datasets"].get(c)
                text = cell(s.get(metric)) if s else "not tested"
                # adds dagger symbol if the model was tested on this dataset, the eval dataset is one of the datasets used to train the model, and theres an actual result to disply
                cells.append(text + (" †" if s and in_distribution(run, c) and text not in ("n/a", "not tested") else ""))
                if s and s.get(metric):
                    long_rows.append({"trained_on": row_label(run), "tested_on": c, "metric": metric, "mean": s[metric]["mean"], "ci_low": s[metric]["ci95"][0], "ci_high": s[metric]["ci95"][1], "n": s[metric]["n"], "in_distribution": in_distribution(run, c), "temperature": run.get("temperature"), "iou_correct": run.get("iou_correct")})
            md.append(f"| {row_label(run)} | " + " | ".join(cells) + " |")
        md.append("")

    notes = ["Notes:", f"- A finding counts as correct when a polyp is detected with IoU of at least {runs[0].get('iou_correct', 0.5)} against the true polyp (polyp images) or nothing is detected (polyp-free images).", "- Specificity appears only when polyp-free images were included (evaluate.py --negatives). Polyp-only datasets cannot show false alarms."]
    return "\n".join(md + notes) + "\n", long_rows


def main(argv=None) -> str:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("summaries", nargs="+", help="summary.json files written by evaluate.py")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "cross_dataset"))
    args = p.parse_args(argv)

    markdown, rows = build(load(args.summaries))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(markdown)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ["trained_on", "tested_on", "metric", "mean", "ci_low", "ci_high", "n", "in_distribution", "temperature", "iou_correct"])
        w.writeheader()
        w.writerows(rows)
    print(markdown)
    print(f"Wrote {out.with_suffix('.md')} and {out.with_suffix('.csv')}")
    return markdown


if __name__ == "__main__":
    main()