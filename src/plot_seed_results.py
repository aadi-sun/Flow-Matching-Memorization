import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from configs.config import TRAINING_SEEDS, TRAINING_SIZES, EXPERIMENT_NAME, METRICS_DIR, PLOT_DIR


def load_seed_results(training_size):
    results_by_seed = {}

    for seed in TRAINING_SEEDS:
        path = METRICS_DIR / f"{EXPERIMENT_NAME}_n{training_size}_seed{seed}.json"

        if not path.exists():
            raise FileNotFoundError(f"Missing result file: {path}")

        with open(path, "r") as file:
            data = json.load(file)

        results = data["results"]
        sorted_intervals = sorted(results.keys(), key=lambda interval: float(interval.split("-")[0]))
        aucs = [results[interval]["roc_auc"] for interval in sorted_intervals]

        results_by_seed[seed] = {
            "intervals": sorted_intervals,
            "aucs": aucs,
        }

    return results_by_seed


def plot_training_size(training_size):
    results_by_seed = load_seed_results(training_size)
    intervals = next(iter(results_by_seed.values()))["intervals"]
    x = np.arange(len(intervals))

    all_auc_values = np.array([results_by_seed[seed]["aucs"] for seed in TRAINING_SEEDS])
    mean_auc = np.mean(all_auc_values, axis=0)

    plt.figure(figsize=(10, 6))

    for seed in TRAINING_SEEDS:
        aucs = results_by_seed[seed]["aucs"]
        plt.plot(x, aucs, marker="o", linewidth=1.8, markersize=6, label=f"Seed {seed}")

    plt.plot(x, mean_auc, marker="s", linewidth=3, markersize=7, color="black", linestyle="--", label="Mean AUC")
    plt.axhline(y=0.5, color="gray", linestyle=":", linewidth=1.8, label="Random classification (AUC = 0.5)")

    plt.xticks(x, intervals)
    plt.xlabel("Time interval")
    plt.ylabel("ROC-AUC")
    plt.title(f"Time-resolved Membership Inference (N={training_size})")
    plt.ylim(0.35, 0.85)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    output_path = PLOT_DIR / f"seed_level_auc_n{training_size}.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved: {output_path}")
    print("\nMean AUC:")

    for interval, auc in zip(intervals, mean_auc):
        print(f"  {interval}: {auc:.4f}")


def main():
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Generating seed-level membership plots")
    print("=" * 60)

    for training_size in TRAINING_SIZES:
        print(f"\nTraining size N={training_size}")
        plot_training_size(training_size)

    print("\nAll plots generated successfully.")


if __name__ == "__main__":
    main()