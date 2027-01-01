'''
Chooses the portals low conf threshold and shows what it costs

A case should get flagged for closer review when its confidence is below the threshold.
Lower threshold would result in fewer cases but could also lead to more mistakes going through
So this script goes through the threshold and reports for each value:
- flag rate: how many cases get flagged
- error capture: how many of the models mistakes that got flagged
- flag precision: how many flagged cases were actually mistakes

Threshold is chosen on validation results only and then reported on test results including any datasets the model never saw

python threshold_analysis.py --val results/<run>/val/per_image.csv --test results/<run>/test/per_image.csv --target-error-capture 0.90 --out-dir results/<run>/threshold
'''
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

ML_DIR = Path(__file__).resolve().parent
# potential threshold values, 0.00 to 1.00 increasing by 0.01, can be 1.01 to flag everything
GRID = [round(i * 0.01, 2) for i in range(0, 101)] + [1.01]

# reads eval results and adds appropiate fields to a dict
def load_rows(path) -> list[dict]:
    rows = []
    for r in csv.DictReader(open(path)):
        rows.append({"dataset": r["dataset"], "confidence": float(r["confidence"]), "correct": r["correct"] == "True"})
    if not rows:
        raise SystemExit(f"{path} has no rows")
    return rows

# calculates a couple eval metrics using a particular confidence threshold (tau, its greek i think)
def stats_at(conf: np.ndarray, correct: np.ndarray, tau: float) -> dict:
    # identify flagged predictions (confidence < threshold)
    flagged = conf < tau
    # numpy shorthand for flipping bools
    error = ~correct
    n, n_err, n_flag = len(conf), int(error.sum()), int(flagged.sum())
    caught = int((flagged * error).sum())
    unflagged = n - n_flag
    nan = float("nan")
    return {
        "tau": tau, "n": n, "n_errors": n_err, "n_flagged": n_flag,
        "flag_rate": n_flag / n,
        "error_capture": caught / n_err if n_err else nan,
        "flag_precision": caught / n_flag if n_flag else nan,
        "residual_error_rate": (n_err - caught) / unflagged if unflagged else nan,
        "baseline_error_rate": n_err / n,
    }

# calls previous function for every threshold in GRID so we can compare the thesholds
def sweep(conf: np.ndarray, correct: np.ndarray, taus=GRID) -> list[dict]:
    return [stats_at(conf, correct, t) for t in taus]

# selects best conf threshold based on chosen policy (max flag rate provided or not)
def choose_tau(table: list[dict], target_capture: float = 0.9, max_flag_rate: float | None = None) -> dict:
    # this is for if you have a max percent of cases youre willing to flag
    if max_flag_rate is not None:
       # list that contains only thresholds that flag no more than the allow percent of cases
       within = [r for r in table if r["flag_rate"] <= max_flag_rate]
       # creates a new dict that contains all the metrics from the selected threshold and policy desc. [-1] since that should catch the most review errors
       return {**within[-1], "policy": f"most errors caught while flagging at most {max_flag_rate:.0%} of cases"}
    for r in table:
        # looks for the first threshold that catches the desired percent of incorrect predictions
        if not math.isnan(r["error_capture"]) and r["error_capture"] >= target_capture:
            return {**r, "policy": f"lowest threshold catching at least {target_capture:.0%} of errors"}
    # if no qualifying threshold is refreshed then we return the 1.01 in grid since that flags everything
    return {**table[-1], "policy": "no threshold reached the target so everything is flagged"}

'''
calculates area under the reciver operating characteristic curve (AUROC) 
to measure how well the models conf scores distinguish incorrect predictions from correct ones
To be specfic, its measuring whether incorrect predictions tend to have lower confidence scores than correct predictions
'''
def auroc_low_confidence_means_error(conf: np.ndarray, correct: np.ndarray) -> float:
    # seperates incorrect and correct predictions
    err, ok = conf[~correct], conf[correct]
    if len(err) == 0 or len(ok) == 0:
        return float("nan")
    # sorts all conf scores by grouping both groups into one array then using merge sort, merge since its table to values retain relative order (W data structures class retention)
    order = np.argsort(np.concatenate([err, ok]), kind="mergesort")
    # just makes an empty array
    ranks = np.empty(len(order))
    # uses the sorted indicies to arrange the confidence scores
    vals = np.concatenate([err, ok])[order]
    # Dans naming convention has had a bad effect on me
    i = 0
    # everything in here is assigning a ranking to each confidence score with the lowest reciving rank 1
    while i < len(vals):
        j = i
        # groups of equal value get assigned their avg rank
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        # assigns rank to each confidence score
        ranks[order[i:j+1]] = (i + j) / 2 + 1
        i = j + 1
    # Mann-Whitney U statistic, measures how often scores from one group rank above or below scores from another group
    u = ranks[:len(err)].sum() - len(err) * (len(err) + 1) / 2
    # converts u stat into AUROC value, an AUROC of 1 means incorrect preds have consitently lower confidence, below .5 means conf tends to rank bad predictions higher than correct
    return float(1 - u / (len(err) * len(ok)))

# takes list of dicts and converts conf and correctness values into two numpy arrs
def arrays(rows):
    return np.array([r["confidence"] for r in rows]), np.array([r["correct"] for r in rows], dtype=bool)

# two panel plot showing how well confidence based flagging works
def plot(val_table, chosen, test_tables: dict, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping the plot")
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "--", color="grey", label="flagging at random")
    ax.plot([r["flag_rate"] for r in val_table], [r["error_capture"] for r in val_table], color="black", lw=2, label="validation")
    for name, table in test_tables.items():
        ax.plot([r["flag_rate"] for r in table], [r["error_capture"] for r in table], alpha=0.8, label=name)
    ax.scatter([chosen["flag_rate"]], [chosen["error_capture"]], color="red", zorder=5, label=f"chosen (threshold {chosen['tau']:.2f})")
    ax.set_xlabel("share of cases flagged (extra work for the doctor)")
    ax.set_ylabel("share of mistakes caught")
    ax.set_title("What flagging buys")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")

    ax = axes[1]
    taus = [r["tau"] for r in val_table if r["tau"] <= 1.0]
    ax.plot(taus, [r["flag_rate"] for r in val_table if r["tau"] <= 1.0], label="flag rate", color="tab:orange")
    ax.plot(taus, [r["error_capture"] for r in val_table if r["tau"] <= 1.0], label="error capture", color="tab:blue")
    ax.plot(taus, [r["residual_error_rate"] for r in val_table if r["tau"] <= 1.0], label="residual error rate (unflagged)", color="tab:red")
    ax.axvline(chosen["tau"], color="red", ls=":")
    ax.set_xlabel("low-confidence threshold")
    ax.set_title("Validation, by threshold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)

def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val", required=True, help="per_image.csv from evaluate.py run on VALIDATION images")
    p.add_argument("--test", default=None, help="per_image.csv from evaluate.py run on test / held-out images")
    p.add_argument("--target-error-capture", type=float, default=0.90)
    p.add_argument("--max-flag-rate", type=float, default=None, help="alert-fatigue budget; overrides the capture target")
    p.add_argument("--out-dir", default=str(ML_DIR / "results" / "threshold"))
    args = p.parse_args(argv)

    val_rows = load_rows(args.val)
    conf, correct = arrays(val_rows)
    table = sweep(conf, correct)
    chosen = choose_tau(table, args.target_error_capture, args.max_flag_rate)

    warnings = []
    n_err = int((~correct).sum())
    if n_err < 10:
        warnings.append(f"Only {n_err} mistakes in the validation results. The threshold is not reliable. Use more validation "
                        "images, and include polyp-free images (evaluate.py --negatives) so false alarms are counted.")
    if chosen["flag_rate"] > 0.5:
        warnings.append(f"The chosen threshold flags {chosen['flag_rate']:.0%} of cases. At that rate flagging stops being useful.")
    auroc = auroc_low_confidence_means_error(conf, correct)
    if not math.isnan(auroc) and auroc < 0.6:
        warnings.append(f"Confidence barely separates mistakes from correct findings (AUROC {auroc:.2f}). Flagging will not work well.")

    result = {"chosen": chosen, "target_error_capture": args.target_error_capture, "max_flag_rate": args.max_flag_rate,
              "confidence_auroc_for_errors_val": auroc, "validation": stats_at(conf, correct, chosen["tau"]),
              "test": {}, "warnings": warnings,
              "env_line": f"LOW_CONFIDENCE_THRESHOLD={min(chosen['tau'], 1.0):.2f}"}

    test_tables = {}
    if args.test:
        test_rows = load_rows(args.test)
        groups = {"ALL": test_rows}
        for r in test_rows:
            groups.setdefault(r["dataset"], []).append(r)
        for name, rows in groups.items():
            c, ok = arrays(rows)
            result["test"][name] = {**stats_at(c, ok, chosen["tau"]), "confidence_auroc_for_errors": auroc_low_confidence_means_error(c, ok)}
            if name != "ALL":
                test_tables[name] = sweep(c, ok)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "threshold.json").write_text(json.dumps(result, indent=2))
    with open(out / "sweep_validation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    plot(table, chosen, test_tables, out / "threshold_curve.png")

    # small helper function to help print the summary
    def line(name, s):
        # lambda function flex that just converts decimal values to percents
        pct = lambda x: "  n/a" if math.isnan(x) else f"{x:5.0%}"
        return (f"{name:<24}{s['n']:>5}  flagged {pct(s['flag_rate'])}   mistakes caught {pct(s['error_capture'])}   "
                f"flag precision {pct(s['flag_precision'])}   residual error {pct(s['residual_error_rate'])}   (error rate {pct(s['baseline_error_rate'])})")

    print(f"Threshold {chosen['tau']:.2f}  ({chosen['policy']})")
    print(line("validation", result["validation"]))
    for name, s in result["test"].items():
        print(line(name, s))
    for w_ in warnings:
        print("WARNING:", w_)
    print(f"\nAdd to server/.env:  {result['env_line']}")
    return result


if __name__ == "__main__":
    main()