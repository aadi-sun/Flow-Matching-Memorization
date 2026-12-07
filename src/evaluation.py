import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score, roc_curve
from configs.config import (SEED, TRAINING_SEEDS, TRAINING_SIZES, TIME_BINS, EVAL_MEMBER_COUNT, 
                            EVAL_NON_MEMBER_COUNT, EVAL_SAMPLES_PER_BIN, EVAL_BATCH_SIZE, BOOTSTRAP_REPLICATES,
                            BOOTSTRAP_CONFIDENCE, IMAGE_SIZE, EXPERIMENT_NAME, CHECKPOINT_DIR, METRICS_DIR, PLOT_DIR)
from src.dataset import get_mnist_datasets
from src.model import FlowMatchingUNet
from src.utils import get_device, create_directories

# Separate output name for the ten-bin evaluation (tested for 5 bins earlier)
EVALUATION_NAME = f"{EXPERIMENT_NAME}_10bins"

# helper for logging
class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, message):
        for stream in self.streams:
            stream.write(message)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)


def get_model_result_path(training_size, seed):
    return (METRICS_DIR / f"{EVALUATION_NAME}_n{training_size}_seed{seed}.json")


def get_model_csv_path(training_size, seed):
    return (METRICS_DIR / f"{EVALUATION_NAME}_n{training_size}_seed{seed}.csv")


def atomic_save_json(data, path):
    path = Path(path)
    temp_path = path.with_suffix(path.suffix + ".tmp")

    with open(temp_path, "w") as file:
        json.dump(data, file, indent=4)
        file.flush()
        os.fsync(file.fileno())

    os.replace(temp_path, path)


def save_model_csv(rows, path):
    path = Path(path)
    temp_path = path.with_suffix(path.suffix + ".tmp")

    fieldnames = ["training_size", "seed", "split", "image_index", "digit_label", "time_bin", "error"]

    with open(temp_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        file.flush()
        os.fsync(file.fileno())

    os.replace(temp_path, path)


def load_completed_model(training_size, seed):
    path = get_model_result_path(training_size, seed)

    if not path.exists():
        return None

    try:
        with open(path, "r") as file:
            saved = json.load(file)

        expected_bins = {f"{start:.1f}-{end:.1f}" for start, end in TIME_BINS}

        if set(saved["results"].keys()) != expected_bins:
            print(f"  Incomplete result file found: {path}")
            return None

        csv_path = get_model_csv_path(training_size, seed)

        if not csv_path.exists():
            print(f"  Missing CSV for {path}; reevaluating.")
            return None

        print("Already evaluated. Loading saved results.")

        return saved

    except (json.JSONDecodeError, KeyError, OSError) as error:
        print(f"  Could not load {path}: {error}")
        return None


def load_model(training_size, seed, device):
    checkpoint_path = (CHECKPOINT_DIR / f"fm_mnist_{EXPERIMENT_NAME}_" f"n{training_size}_seed{seed}_best.pt")

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    model = FlowMatchingUNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


def select_evaluation_sets(train_dataset, training_pool, test_dataset, training_size):
    rng = np.random.default_rng(SEED + training_size)
    training_pool = np.asarray(training_pool)
    member_count = min(EVAL_MEMBER_COUNT, training_size)
    selected_member_indices = rng.choice(training_pool[:training_size], size=member_count, replace=False)
    train_targets = np.asarray(train_dataset.targets)
    test_targets = np.asarray(test_dataset.targets)
    member_labels = train_targets[selected_member_indices]

    classes, counts = np.unique(member_labels, return_counts=True)

    selected_test_indices = []

    for digit, count in zip(classes, counts):
        candidates = np.where(test_targets == digit)[0]

        if len(candidates) < count:
            raise ValueError(f"Not enough test images for digit {digit}.")

        chosen = rng.choice(candidates, size=int(count), replace=False)
        selected_test_indices.extend(chosen.tolist())

    selected_test_indices = np.asarray(selected_test_indices)
    rng.shuffle(selected_test_indices)
    nonmember_labels = test_targets[selected_test_indices]
    member_distribution = dict(zip(*np.unique(member_labels, return_counts=True)))
    nonmember_distribution = dict(zip(*np.unique(nonmember_labels, return_counts=True)))

    assert member_distribution == nonmember_distribution

    print("\n  Class distribution:")
    for digit in sorted(member_distribution):
        print(f"Digit {digit}: " f"{member_distribution[digit]} images")

    print(f"Member images:    {len(selected_member_indices)}")
    print(f"Non-member images: {len(selected_test_indices)}")

    member_dataset = Subset(train_dataset, selected_member_indices.tolist())
    nonmember_dataset = Subset(test_dataset, selected_test_indices.tolist())

    loader_kwargs = {"batch_size": EVAL_BATCH_SIZE, "shuffle": False, "num_workers": 0, 
                    "pin_memory": torch.cuda.is_available()}

    member_loader = DataLoader(member_dataset, **loader_kwargs)
    nonmember_loader = DataLoader(nonmember_dataset, **loader_kwargs)

    return (member_loader, nonmember_loader, selected_member_indices.tolist(), 
            selected_test_indices.tolist(), member_labels.tolist(), nonmember_labels.tolist())


def calculate_errors(model, loader, time_interval, device, evaluation_seed):
    model.eval()

    t_min, t_max = time_interval
    num_samples = EVAL_SAMPLES_PER_BIN
    generator = torch.Generator(device=device)
    generator.manual_seed(evaluation_seed)
    times = t_min + (t_max - t_min) * torch.rand(num_samples, generator=generator, device=device)
    noise = torch.randn(num_samples, 1, IMAGE_SIZE, IMAGE_SIZE, generator=generator, device=device)

    all_errors = []

    with torch.inference_mode():
        for images, _ in loader:
            images = images.to(device)
            batch_size = images.shape[0]
            images_expanded = images[:, None].expand(-1, num_samples, -1, -1, -1)
            noise_expanded = noise[None].expand(batch_size, -1, -1, -1, -1)
            times_expanded = times[None].expand(batch_size, -1)
            t_image = times_expanded[:, :, None, None, None]
            xt = ((1.0 - t_image) * noise_expanded + t_image * images_expanded)
            target_velocity = images_expanded - noise_expanded
            xt = xt.reshape(batch_size * num_samples, 1, IMAGE_SIZE, IMAGE_SIZE)
            target_velocity = target_velocity.reshape(batch_size * num_samples, 1, IMAGE_SIZE, IMAGE_SIZE)
            flat_times = times_expanded.reshape(-1)
            predicted_velocity = model(xt, flat_times)
            errors = ((predicted_velocity - target_velocity) ** 2).mean(dim=(1, 2, 3))
            errors = errors.reshape(batch_size, num_samples)
            image_errors = errors.mean(dim=1)
            all_errors.extend(image_errors.cpu().numpy().tolist())

    return np.asarray(all_errors, dtype=np.float64)


def stratified_bootstrap_auc(member_errors, nonmember_errors, member_labels, nonmember_labels, seed):
    """ Bootstrap within digit classes, preserving the matched class distribution in each bootstrap sample"""

    rng = np.random.default_rng(seed)

    member_errors = np.asarray(member_errors)
    nonmember_errors = np.asarray(nonmember_errors)

    member_labels = np.asarray(member_labels)
    nonmember_labels = np.asarray(nonmember_labels)

    member_scores = -member_errors
    nonmember_scores = -nonmember_errors

    labels = np.concatenate([np.ones(len(member_scores)), np.zeros(len(nonmember_scores))])

    scores = np.concatenate([member_scores, nonmember_scores])

    observed_auc = roc_auc_score(labels, scores)

    member_classes = np.unique(member_labels)
    nonmember_classes = np.unique(nonmember_labels)

    assert np.array_equal(member_classes, nonmember_classes)

    member_groups = {digit: member_scores[member_labels == digit] for digit in member_classes}
    nonmember_groups = {digit: nonmember_scores[nonmember_labels == digit] for digit in nonmember_classes}
    bootstrap_aucs = []

    for _ in range(BOOTSTRAP_REPLICATES):
        sampled_members = []
        sampled_nonmembers = []

        for digit in member_classes:
            member_group = member_groups[digit]
            nonmember_group = nonmember_groups[digit]
            sampled_members.extend(rng.choice(member_group, size=len(member_group), replace=True))
            sampled_nonmembers.extend(rng.choice(nonmember_group, size=len(nonmember_group), replace=True))

        sampled_scores = np.concatenate([sampled_members, sampled_nonmembers])
        sampled_labels = np.concatenate([np.ones(len(sampled_members)), np.zeros(len(sampled_nonmembers))])

        bootstrap_aucs.append(roc_auc_score(sampled_labels, sampled_scores))

    alpha = 1.0 - BOOTSTRAP_CONFIDENCE
    lower = np.quantile(bootstrap_aucs, alpha / 2)
    upper = np.quantile(bootstrap_aucs, 1.0 - alpha / 2)
    fpr, tpr, _ = roc_curve(labels, scores)
    valid_indices = np.where(fpr <= 0.01)[0]
    tpr_at_1fpr = float(tpr[valid_indices[-1]])

    return {
        "member_mean_error": float(np.mean(member_errors)),
        "nonmember_mean_error": float(np.mean(nonmember_errors)),
        "member_median_error": float(np.median(member_errors)),
        "nonmember_median_error": float(np.median(nonmember_errors)),
        "mean_error_gap": float(
            np.mean(nonmember_errors) - np.mean(member_errors)
        ),
        "roc_auc": float(observed_auc),
        "auc_ci_lower": float(lower),
        "auc_ci_upper": float(upper),
        "tpr_at_1_percent_fpr": tpr_at_1fpr,
    }


def plot_seed_results(results, training_size, seed):
    bin_labels = [f"{start:.1f}-{end:.1f}" for start, end in TIME_BINS]
    auc_values = [results[label]["roc_auc"] for label in bin_labels]
    lower_errors = [results[label]["roc_auc"] - results[label]["auc_ci_lower"] for label in bin_labels]
    upper_errors = [results[label]["auc_ci_upper"] - results[label]["roc_auc"] for label in bin_labels]

    plt.figure(figsize=(8, 5))
    plt.errorbar(bin_labels, auc_values, yerr=[lower_errors, upper_errors], marker="o", capsize=4)
    plt.axhline(y=0.5, linestyle="--", label="Random classification")
    plt.xlabel("Time interval")
    plt.ylabel("Membership ROC-AUC")
    plt.title(f"Time-resolved membership: N={training_size}, seed={seed}")
    plt.ylim(0.35, 0.75)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path = (PLOT_DIR / f"{EVALUATION_NAME}_auc_n{training_size}_seed{seed}.png")
    plt.savefig(path, dpi=200)
    plt.close()


def plot_seed_summary(all_results):
    for training_size in TRAINING_SIZES:
        for seed in TRAINING_SEEDS:
            if (str(training_size) not in all_results or str(seed) not in all_results[str(training_size)]):
                print("\nAggregate plot skipped: " "not all models have completed.")
                return

    bin_labels = [f"{start:.1f}-{end:.1f}" for start, end in TIME_BINS]

    x = np.arange(len(bin_labels))
    width = 0.24
    plt.figure(figsize=(10, 6))

    for size_index, training_size in enumerate(TRAINING_SIZES):
        seed_curves = []
        for seed in TRAINING_SEEDS:
            seed_results = all_results[str(training_size)][str(seed)]

            seed_curves.append([seed_results[label]["roc_auc"] for label in bin_labels])

        seed_curves = np.asarray(seed_curves)
        means = seed_curves.mean(axis=0)

        if len(TRAINING_SEEDS) > 1:
            stds = seed_curves.std(axis=0, ddof=1)
        else:
            stds = np.zeros_like(means)

        offset = (size_index - 1) * width

        plt.errorbar(x + offset, means, yerr=stds, marker="o", capsize=4, linewidth=1.5, label=f"N={training_size}")

    plt.axhline(y=0.5, linestyle="--", label="Random classification")
    plt.xticks(x, bin_labels)
    plt.xlabel("Time interval")
    plt.ylabel("Membership ROC-AUC")
    plt.title("Time-resolved membership across training seeds")
    plt.ylim(0.35, 0.75)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    path = PLOT_DIR / f"{EVALUATION_NAME}_auc_across_seeds.png"
    plt.savefig(path, dpi=200)
    plt.close()


def save_aggregate_results(all_results):
    metrics_path = (METRICS_DIR / f"{EVALUATION_NAME}_time_resolved_membership.json")
    atomic_save_json(all_results, metrics_path)
    csv_path = (METRICS_DIR / f"{EVALUATION_NAME}_per_image_errors.csv")
    fieldnames = ["training_size", "seed", "split", "image_index", "digit_label", "time_bin", "error"]
    temp_path = csv_path.with_suffix(".csv.tmp")

    with open(temp_path, "w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()

        for training_size in TRAINING_SIZES:
            for seed in TRAINING_SEEDS:
                model_csv = get_model_csv_path(training_size, seed)

                if not model_csv.exists():
                    continue

                with open(model_csv, "r") as input_file:
                    reader = csv.DictReader(input_file)
                    writer.writerows(reader)

        output_file.flush()
        os.fsync(output_file.fileno())

    os.replace(temp_path, csv_path)

    return metrics_path, csv_path


def main():
    create_directories()

    log_path = (METRICS_DIR / f"{EVALUATION_NAME}_evaluation.log")
    log_file = open(log_path, "a", buffering=1)
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = Tee(original_stdout, log_file)
    sys.stderr = Tee(original_stderr, log_file)

    try:
        print("\n")
        print(f"Evaluation started: {datetime.now()}")
        print(f"Log file: {log_path}")
        print("\n")

        device = get_device()

        print(f"Evaluating on: {device}")
        print(f"Checkpoint experiment: {EXPERIMENT_NAME}")
        print(f"Evaluation output: {EVALUATION_NAME}")

        (train_dataset, training_pool, _, test_dataset) = get_mnist_datasets(SEED)
        all_results = {}
        for training_size in TRAINING_SIZES:
            all_results[str(training_size)] = {}
            print("\n")
            print(f"Training size N={training_size}")
            print("\n")
            (member_loader, nonmember_loader, member_indices, test_indices, member_labels, nonmember_labels) = 
                select_evaluation_sets(train_dataset, training_pool, test_dataset, training_size)

            for seed in TRAINING_SEEDS:
                print(f"\nModel: N={training_size}, seed={seed}")

                # Resume from completed model evaluations
                saved = load_completed_model(training_size, seed)

                if saved is not None:
                    model_results = saved["results"]
                    all_results[str(training_size)][str(seed)] = (model_results)
                    plot_seed_results(model_results, training_size, seed)
                    continue

                model = load_model(training_size, seed, device)
                model_results = {}
                csv_rows = []

                for bin_index, time_interval in enumerate(TIME_BINS):
                    start, end = time_interval
                    bin_name = f"{start:.1f}-{end:.1f}"
                    print(f"\n  Time interval: {bin_name}")
                    evaluation_seed = SEED + 1000 + bin_index
                    member_errors = calculate_errors(model, member_loader, time_interval, device, evaluation_seed)
                    nonmember_errors = calculate_errors(model, nonmember_loader, time_interval, device, evaluation_seed)
                    metrics = stratified_bootstrap_auc(member_errors, nonmember_errors, member_labels, 
                              nonmember_labels, seed=(SEED + training_size + seed + bin_index ))
                    model_results[bin_name] = metrics
                    print(f"Member MSE: " f"{metrics['member_mean_error']:.6f}\n" f"Non-member MSE: "
                     f"{metrics['nonmember_mean_error']:.6f}\n" f"ROC-AUC: " f"{metrics['roc_auc']:.4f}\n"
                      f"95% CI: " f"[{metrics['auc_ci_lower']:.4f}, " f"{metrics['auc_ci_upper']:.4f}]\n" 
                      f"TPR @ 1% FPR: " f"{metrics['tpr_at_1_percent_fpr']:.4f}")

                    for i, error in enumerate(member_errors):
                        csv_rows.append({
                            "training_size": training_size,
                            "seed": seed,
                            "split": "member",
                            "image_index": member_indices[i],
                            "digit_label": member_labels[i],
                            "time_bin": bin_name,
                            "error": float(error),
                        })

                    for i, error in enumerate(nonmember_errors):
                        csv_rows.append({
                            "training_size": training_size,
                            "seed": seed,
                            "split": "nonmember",
                            "image_index": test_indices[i],
                            "digit_label": nonmember_labels[i],
                            "time_bin": bin_name,
                            "error": float(error),
                        })

                # Save immediately after this model finishes.
                result_data = {
                    "training_size": training_size,
                    "seed": seed,
                    "member_count": len(member_indices),
                    "nonmember_count": len(test_indices),
                    "member_class_distribution": {
                        str(digit): int(count)
                        for digit, count in zip(
                            *np.unique(
                                member_labels,
                                return_counts=True,
                            )
                        )
                    },
                    "results": model_results,
                }

                result_path = get_model_result_path(training_size, seed)
                csv_path = get_model_csv_path(training_size, seed)
                save_model_csv(csv_rows, csv_path)
                atomic_save_json(result_data, result_path)

                print("\n  Model results saved:")
                print(f"JSON: {result_path}")
                print(f"CSV:  {csv_path}")
                all_results[str(training_size)][str(seed)] = (model_results)
                plot_seed_results(model_results, training_size, seed)
                del model

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # Refresh aggregate files after every model.
                metrics_path, aggregate_csv_path = (save_aggregate_results(all_results))

        # Final aggregate files and summary plot.
        metrics_path, csv_path = save_aggregate_results(all_results)

        plot_seed_summary(all_results)

        print("\n")
        print("Evaluation finished.\n")
        print(f"Aggregate JSON: {metrics_path}")
        print(f"Aggregate CSV:  {csv_path}")
        print(f"Plots:          {PLOT_DIR}")

        print(f"\nEvaluation ended: {datetime.now()}")

    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()


if __name__ == "__main__":
    main()