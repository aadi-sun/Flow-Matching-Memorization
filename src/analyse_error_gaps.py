
import json
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from configs.config import TRAINING_SIZES, TRAINING_SEEDS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_NAME = "controlled_10bins"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_JSON = METRICS_DIR / "error_gap_analysis_10bins.json"
OUTPUT_CSV = METRICS_DIR / "error_gap_analysis_10bins.csv"
PER_SEED_CSV = METRICS_DIR / "error_gap_per_seed_10bins.csv"


def load_results():
    records = []
    for training_size in TRAINING_SIZES:
        for seed in TRAINING_SEEDS:
            filepath = (METRICS_DIR / f"{EVALUATION_NAME}_n{training_size}_seed{seed}.json")
            if not filepath.exists():
                print(f"WARNING: Missing file: {filepath}")
                continue

            with open(filepath, "r") as f:
                data = json.load(f)

            if "results" not in data:
                print(f"WARNING: No 'results' field in {filepath}")
                continue

            for time_bin, metrics in data["results"].items():
                member_error = metrics["member_mean_error"]
                nonmember_error = metrics["nonmember_mean_error"]

                # Positive gap means member error is lower.
                error_gap = nonmember_error - member_error

                records.append({
                    "training_size": training_size,
                    "seed": seed,
                    "time_bin": time_bin,
                    "member_mean_error": member_error,
                    "nonmember_mean_error": nonmember_error,
                    "mean_error_gap": error_gap,
                    "roc_auc": metrics.get("roc_auc", None)
                })

    if not records:
        raise RuntimeError("No evaluation results were loaded. " "Check the JSON filenames and metrics directory.")

    return records


def bin_start(time_bin):
    return float(time_bin.split("-")[0])


def aggregate_results(records)
    grouped = defaultdict(list)

    for record in records:
        key = (record["training_size"], record["time_bin"])
        grouped[key].append(record)

    aggregated = []

    for (training_size, time_bin), group in grouped.items():
        member_errors = [x["member_mean_error"] for x in group]
        nonmember_errors = [x["nonmember_mean_error"] for x in group]
        gaps = [x["mean_error_gap"] for x in group]
        aucs = [x["roc_auc"] for x in group if x["roc_auc"] is not None]

        aggregated.append({
            "training_size": training_size,
            "time_bin": time_bin,
            "member_mean_error": float(np.mean(member_errors)),
            "member_std": float(np.std(member_errors, ddof=1))
                if len(member_errors) > 1 else 0.0,
            "nonmember_mean_error": float(np.mean(nonmember_errors)),
            "nonmember_std": float(np.std(nonmember_errors, ddof=1))
                if len(nonmember_errors) > 1 else 0.0,
            "mean_error_gap": float(np.mean(gaps)),
            "gap_std": float(np.std(gaps, ddof=1))
                if len(gaps) > 1 else 0.0,
            "mean_roc_auc": float(np.mean(aucs))
                if aucs else None,
            "num_seeds": len(group)
        })

    aggregated.sort(key=lambda x: (x["training_size"], bin_start(x["time_bin"])))

    return aggregated


def save_results(records, aggregated):
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # Save individual seed results.
    if records:
        with open(PER_SEED_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

    # Save aggregated results as CSV.
    if aggregated:
        with open(OUTPUT_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(aggregated[0].keys()))
            writer.writeheader()
            writer.writerows(aggregated)

    # Save aggregated results as JSON.
    output = {}

    for row in aggregated:
        size = str(row["training_size"])
        time_bin = row["time_bin"]
        if size not in output:
            output[size] = {}
        output[size][time_bin] = row

    with open(OUTPUT_JSON, "w") as f:
        json.dump(output, f, indent=4)

    print("\nSaved analysis results:")
    print(f"  Per-seed CSV: {PER_SEED_CSV}")
    print(f"  Aggregate CSV: {OUTPUT_CSV}")
    print(f"  Aggregate JSON: {OUTPUT_JSON}")


def print_results(aggregated):

    print("\n")
    print("MEMBER VS NON-MEMBER VELOCITY PREDICTION ERROR")
    print("\n")

    for training_size in TRAINING_SIZES:
        print(f"\nTraining size: N = {training_size}")
        print("\n")
        print(f"{'Time':<12}" f"{'Member MSE':<18}" f"{'Non-member MSE':<20}" f"{'Error Gap':<16}" f"{'AUC':<10}")

        rows = [x for x in aggregated if x["training_size"] == training_size]

        for row in rows:
            auc = (f"{row['mean_roc_auc']:.4f}" if row["mean_roc_auc"] is not None else "N/A")
            print(f"{row['time_bin']:<12}" f"{row['member_mean_error']:<18.6f}" 
                f"{row['nonmember_mean_error']:<20.6f}" f"{row['mean_error_gap']:<16.6f}" f"{auc:<10}")


def plot_member_nonmember_mse(aggregated):
    fig, axes = plt.subplots(1, len(TRAINING_SIZES), figsize=(18, 5), sharey=False)
    if len(TRAINING_SIZES) == 1:
        axes = [axes]

    for ax, training_size in zip(axes, TRAINING_SIZES):
        rows = [x for x in aggregated if x["training_size"] == training_size]
        rows.sort(key=lambda x: bin_start(x["time_bin"]))
        bins = [x["time_bin"] for x in rows]
        member = [x["member_mean_error"] for x in rows]
        nonmember = [x["nonmember_mean_error"] for x in rows]
        ax.plot(bins, member, marker="o", label="Members")
        ax.plot(bins, nonmember, marker="s", label="Non-members")
        ax.set_title(f"Training size N = {training_size}")
        ax.set_xlabel("Time interval")
        ax.set_ylabel("Mean velocity MSE")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle("Member vs Non-member Velocity Prediction Error", fontsize=14)
    fig.tight_layout()
    output_path = (PLOTS_DIR / "member_nonmember_mse_10bins.png")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved plot: {output_path}")


def plot_error_gap(aggregated):
    plt.figure(figsize=(11, 6))
    for training_size in TRAINING_SIZES:
        rows = [x for x in aggregated if x["training_size"] == training_size]
        rows.sort(key=lambda x: bin_start(x["time_bin"]))
        bins = [x["time_bin"] for x in rows]
        gaps = [x["mean_error_gap"] for x in rows]
        plt.plot(bins, gaps, marker="o", label=f"N = {training_size}")

    plt.axhline(y=0, linestyle="--", label="Equal member/non-member error")
    plt.xlabel("Time interval")
    plt.ylabel("Non-member MSE - Member MSE")
    plt.title("Train-Test Velocity Prediction Error Gap Across Time")
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    output_path = (PLOTS_DIR / "mean_error_gap_10bins.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved plot: {output_path}")


def plot_gap_by_training_size(aggregated):
    plt.figure(figsize=(8, 5))

    for training_size in TRAINING_SIZES:
        rows = [x for x in aggregated if x["training_size"] == training_size]
        rows.sort(key=lambda x: bin_start(x["time_bin"]))
        gaps = [x["mean_error_gap"] for x in rows]

        if not gaps:
            continue

        plt.bar(str(training_size), np.mean(gaps))

    plt.axhline(y=0, linestyle="--")
    plt.xlabel("Training dataset size")
    plt.ylabel("Average error gap")
    plt.title("Average Member vs Non-member Error Gap")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    output_path = (PLOTS_DIR / "average_error_gap_by_training_size_10bins.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved plot: {output_path}")


def main():
    print("\n")
    print("FLOW MATCHING MEMORIZATION: ERROR GAP ANALYSIS")
    print("\n")
    print("\nLoading evaluation results...")

    records = load_results()

    print(f"Loaded {len(records)} per-seed time-bin records.")
    print("\nAggregating results across seeds...")

    aggregated = aggregate_results(records)
    print_results(aggregated)
    save_results(records, aggregated)

    print("\nGenerating plots...")

    plot_member_nonmember_mse(aggregated)
    plot_error_gap(aggregated)
    plot_gap_by_training_size(aggregated)

    print("\n")
    print("ANALYSIS COMPLETE")
    print("\n")


if __name__ == "__main__":
    main()
