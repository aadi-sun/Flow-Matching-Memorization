import csv
import json
import sys
from datetime import datetime
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score
from configs.config import (SEED, TIME_BINS, EVAL_MEMBER_COUNT, EVAL_BATCH_SIZE, EVAL_SAMPLES_PER_BIN, 
                            BOOTSTRAP_REPLICATES, BOOTSTRAP_CONFIDENCE, IMAGE_SIZE, CHECKPOINT_DIR, METRICS_DIR,
                            PLOT_DIR)
from src.dataset import get_mnist_datasets
from src.utils import get_device, create_directories

TRAINING_SIZE = 100
MODEL_SEED = 42
SAMPLES_PER_BIN = EVAL_SAMPLES_PER_BIN

# Number of queries processed simultaneously when calculating posterior weights
QUERY_CHUNK_SIZE = 32

OUTPUT_NAME = (f"step5_empirical_n{TRAINING_SIZE}_seed{MODEL_SEED}")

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

def save_json(data, path):
    with open(path, "w") as file:
        json.dump(data, file, indent=4)

def save_csv(rows, path):
    fieldnames = ["split", "image_index", "digit_label", "time_bin", "inclusive_mse", "loo_mse", 
                  "inclusive_neff", "loo_neff", "inclusive_self_weight"]

    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def select_evaluation_sets(train_dataset, training_pool, test_dataset):
    rng = np.random.default_rng(SEED + TRAINING_SIZE)
    training_pool = np.asarray(training_pool)
    member_count = min(EVAL_MEMBER_COUNT, TRAINING_SIZE)
    candidate_indices = training_pool[:TRAINING_SIZE]
    member_indices = rng.choice(candidate_indices, size=member_count, replace=False)
    train_targets = np.asarray(train_dataset.targets)
    test_targets = np.asarray(test_dataset.targets)
    member_labels = train_targets[member_indices]
    classes, counts = np.unique(member_labels, return_counts=True)
    nonmember_indices = []

    for digit, count in zip(classes, counts):
        candidates = np.where(test_targets == digit)[0]
        chosen = rng.choice(candidates, size=int(count), replace=False)
        nonmember_indices.extend(chosen.tolist())

    nonmember_indices = np.asarray(nonmember_indices)
    rng.shuffle(nonmember_indices)
    nonmember_labels = test_targets[nonmember_indices]

    assert (
        dict(zip(*np.unique(member_labels, return_counts=True)))
        == dict(zip(*np.unique(nonmember_labels, return_counts=True)))
    )

    print(f"\nTraining candidates: {len(candidate_indices)}")
    print(f"Member images:       {len(member_indices)}")
    print(f"Non-member images:   {len(nonmember_indices)}")

    member_loader = DataLoader(Subset(train_dataset, member_indices.tolist(),), batch_size=EVAL_BATCH_SIZE,
                                 shuffle=False, num_workers=0, pin_memory=(torch.cuda.is_available()))

    nonmember_loader = DataLoader(Subset(test_dataset, nonmember_indices.tolist(),), batch_size=EVAL_BATCH_SIZE,
                       shuffle=False, num_workers=0, pin_memory=(torch.cuda.is_available()))

    return (candidate_indices, member_indices, nonmember_indices, member_labels, nonmember_labels, 
            member_loader, nonmember_loader)

def calculate_empirical_fields(xt, times, target_velocity, candidate_images, candidate_positions):
    query_count = xt.shape[0]
    inclusive_errors = []
    loo_errors = []
    inclusive_neff = []
    loo_neff = []
    inclusive_self_weights = []

    # Double precision is used for likelihood calculations
    candidate_images = candidate_images.double()

    xt = xt.double()
    times = times.double()
    target_velocity = target_velocity.double()
    candidate_positions = candidate_positions.long()

    for start in range(0, query_count, QUERY_CHUNK_SIZE,):
        end = min(start + QUERY_CHUNK_SIZE, query_count)
        query = xt[start:end]
        t = times[start:end]
        target = target_velocity[start:end]
        excluded_positions = candidate_positions[start:end]
        one_minus_t = (1.0 - t).clamp_min(1e-6)

        difference = (query[:, None, :] - t[:, None, None] * candidate_images[None, :, :])
        squared_distance = (difference.square().sum(dim=2))

        log_weights = (-squared_distance / (2.0 * one_minus_t.square()[:, None]))
        log_weights = (log_weights - log_weights.max(dim=1, keepdim=True).values)
        inclusive_weights = torch.softmax(log_weights, dim=1)

        inclusive_mean_image = (inclusive_weights @ candidate_images)
        inclusive_velocity = (inclusive_mean_image - query) / one_minus_t[:, None]
        inclusive_mse = (inclusive_velocity - target).square().mean(dim=1)

        inclusive_effective_samples = (1.0 / inclusive_weights.square().sum(dim=1))
        loo_log_weights = log_weights.clone()
        valid_exclusions = (excluded_positions >= 0)

        query_rows = torch.arange(len(query), device=query.device)
        loo_log_weights[query_rows[valid_exclusions], excluded_positions[valid_exclusions],] = -torch.inf
        loo_weights = torch.softmax(loo_log_weights, dim=1)

        loo_mean_image = (loo_weights @ candidate_images)
        loo_velocity = (loo_mean_image - query) / one_minus_t[:, None]
        loo_mse = (loo_velocity - target).square().mean(dim=1)
        loo_effective_samples = (1.0 / loo_weights.square().sum(dim=1))

        self_weights = torch.full((len(query),), float("nan"), dtype=torch.float64, device=query.device)

        self_weights[valid_exclusions] = (inclusive_weights[query_rows[valid_exclusions],
                                            excluded_positions[valid_exclusions]])

        inclusive_errors.append(inclusive_mse.cpu())
        loo_errors.append(loo_mse.cpu())
        inclusive_neff.append(inclusive_effective_samples.cpu())
        loo_neff.append(loo_effective_samples.cpu())
        inclusive_self_weights.append(self_weights.cpu())

    return {
        "inclusive_mse": torch.cat(inclusive_errors).numpy(),
        "loo_mse": torch.cat(loo_errors).numpy(),
        "inclusive_neff": torch.cat(inclusive_neff).numpy(),
        "loo_neff": torch.cat(loo_neff).numpy(),
        "inclusive_self_weight": torch.cat(inclusive_self_weights).numpy(),
    }

def evaluate_split(loader, image_indices, candidate_images, candidate_position_map, times, noise, device, split):
    results = {
        "inclusive_mse": [],
        "loo_mse": [],
        "inclusive_neff": [],
        "loo_neff": [],
        "inclusive_self_weight": [],
        "image_indices": [],
        "labels": [],
    }

    cursor = 0

    for images, labels in loader:
        images = images.to(device)

        batch_size = images.shape[0]
        num_samples = len(times)

        batch_indices = image_indices[cursor:cursor + batch_size]
        cursor += batch_size

        images_expanded = images[:, None].expand(-1, num_samples, -1, -1, -1)
        noise_expanded = noise[None].expand(batch_size, -1, -1, -1, -1)
        times_expanded = times[None].expand(batch_size, -1)
        t_image = times_expanded[:, :, None, None, None]
        xt = ((1.0 - t_image) * noise_expanded + t_image * images_expanded)
        target_velocity = (images_expanded - noise_expanded)
        xt = xt.reshape(batch_size * num_samples, -1)

        target_velocity = target_velocity.reshape(batch_size * num_samples, -1)
        flat_times = times_expanded.reshape(-1)
        positions = []

        for image_index in batch_indices:
            if split == "member":
                positions.append(candidate_position_map[int(image_index)])
            else:
                positions.append(-1)

        positions = torch.tensor(positions, dtype=torch.long, device=device)
        positions = positions[:, None].expand(-1, num_samples).reshape(-1)

        field_results = calculate_empirical_fields(xt, flat_times, target_velocity, candidate_images, positions)

        # Average the noise/time samples for each imag
        for key in ["inclusive_mse", "loo_mse", "inclusive_neff", "loo_neff", "inclusive_self_weight"]:
            values = field_results[key].reshape(batch_size, num_samples)
            results[key].extend(values.mean(axis=1).tolist())

        results["image_indices"].extend([int(i) for i in batch_indices])
        results["labels"].extend(labels.cpu().numpy().tolist())

    return results

# Stratified bootstrap AUC

def bootstrap_auc(member_errors, nonmember_errors, member_labels, nonmember_labels, seed):
    member_errors = np.asarray(member_errors)
    nonmember_errors = np.asarray(nonmember_errors)

    member_labels = np.asarray(member_labels)
    nonmember_labels = np.asarray(nonmember_labels)

    member_scores = -member_errors
    nonmember_scores = -nonmember_errors

    labels = np.concatenate([np.ones(len(member_scores)), np.zeros(len(nonmember_scores))])
    scores = np.concatenate([member_scores, nonmember_scores])
    observed_auc = roc_auc_score(labels, scores)
    rng = np.random.default_rng(seed)
    classes = np.unique(member_labels)

    member_groups = {digit: member_scores[member_labels == digit] for digit in classes}
    nonmember_groups = {digit: nonmember_scores[nonmember_labels == digit] for digit in classes}
    bootstrap_values = []

    for _ in range(BOOTSTRAP_REPLICATES):
        sampled_members = []
        sampled_nonmembers = []

        for digit in classes:
            member_group = member_groups[digit]
            nonmember_group = nonmember_groups[digit]

            sampled_members.extend(rng.choice(member_group, size=len(member_group), replace=True))
            sampled_nonmembers.extend(rng.choice(nonmember_group, size=len(nonmember_group), replace=True))

        sampled_scores = np.concatenate([sampled_members, sampled_nonmembers])
        sampled_labels = np.concatenate([np.ones(len(sampled_members)), np.zeros(len(sampled_nonmembers))])

        bootstrap_values.append(roc_auc_score(sampled_labels, sampled_scores))

    alpha = 1.0 - BOOTSTRAP_CONFIDENCE

    return {
        "roc_auc": float(observed_auc),
        "auc_ci_lower": float(np.quantile(bootstrap_values, alpha / 2)),
        "auc_ci_upper": float(np.quantile(bootstrap_values, 1.0 - alpha / 2)),
    }

# Aggregate metrics

def calculate_summary(member_results, nonmember_results, bin_index):
    summary = {}

    for method in ["inclusive", "loo"]:
        error_key = f"{method}_mse"
        neff_key = f"{method}_neff"

        member_errors = np.asarray(member_results[error_key])
        nonmember_errors = np.asarray(nonmember_results[error_key])
        member_neff = np.asarray(member_results[neff_key])
        nonmember_neff = np.asarray(nonmember_results[neff_key])
        auc = bootstrap_auc(member_errors, nonmember_errors, member_results["labels"], 
                nonmember_results["labels"], seed=(SEED + TRAINING_SIZE + MODEL_SEED + bin_index 
                + (0 if method == "inclusive" else 10000)))

        summary[method] = {
            "member_mean_mse": float(member_errors.mean()),
            "nonmember_mean_mse": float(nonmember_errors.mean()),
            "mean_error_gap": float(nonmember_errors.mean() - member_errors.mean()),
            "member_median_mse": float(np.median(member_errors)),
            "nonmember_median_mse": float(np.median(nonmember_errors)),
            "member_mean_neff": float(member_neff.mean()),
            "nonmember_mean_neff": float(nonmember_neff.mean()),
            "member_median_neff": float(np.median(member_neff)),
            "nonmember_median_neff": float(np.median(nonmember_neff)),
            **auc,
        }

    summary["mean_inclusive_self_weight"] = float(np.nanmean(member_results["inclusive_self_weight"]))

    return summary

# Plotting

def plot_error_gaps(results):
    labels = list(results.keys())

    inclusive = [results[label]["inclusive"]["mean_error_gap"] for label in labels]
    loo = [results[label]["loo"]["mean_error_gap"] for label in labels]

    plt.figure(figsize=(10, 6))
    plt.plot(labels, inclusive, marker="o", label="Inclusive")
    plt.plot(labels, loo, marker="s", label="Leave-one-out")
    plt.axhline( 0, linestyle="--", label="No mean error gap")
    plt.xlabel("Time interval")
    plt.ylabel("Non-member MSE - Member MSE")
    plt.title("Empirical velocity-field membership error gap")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path = (PLOT_DIR / f"{OUTPUT_NAME}_error_gap.png")
    plt.savefig(path, dpi=200)
    plt.close()

    print(f"Saved: {path}")

def plot_auc(results):
    labels = list(results.keys())

    inclusive = [results[label]["inclusive"]["roc_auc"] for label in labels]
    loo = [results[label]["loo"]["roc_auc"] for label in labels]

    plt.figure(figsize=(10, 6))
    plt.plot(labels, inclusive, marker="o", label="Inclusive")
    plt.plot(labels, loo, marker="s", label="Leave-one-out")
    plt.axhline(0.5, linestyle="--", label="Random classification")
    plt.xlabel("Time interval")
    plt.ylabel("ROC-AUC")
    plt.title("Empirical velocity-field membership inference")
    plt.ylim(0.0, 1.0)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path = (PLOT_DIR / f"{OUTPUT_NAME}_auc.png")
    plt.savefig(path, dpi=200)
    plt.close()

    print(f"Saved: {path}")

def plot_effective_samples(results):
    labels = list(results.keys())

    plt.figure(figsize=(10, 6))

    for method in ["inclusive", "loo"]:
        member_values = [results[label][method]["member_mean_neff"] for label in labels]
        nonmember_values = [results[label][method]["nonmember_mean_neff"]for label in labels]

        plt.plot(labels, member_values, marker="o", label=f"Members - {method}")
        plt.plot(labels, nonmember_values, marker="s", linestyle="--", label=f"Non-members - {method}")

    plt.xlabel("Time interval")
    plt.ylabel("Effective number of candidates")
    plt.title("Empirical posterior effective sample size")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path = (PLOT_DIR / f"{OUTPUT_NAME}_effective_samples.png")
    plt.savefig(path, dpi=200)
    plt.close()

    print(f"Saved: {path}")

# Main

def main():
    create_directories()

    log_path = (METRICS_DIR / f"{OUTPUT_NAME}.log")
    log_file = open(log_path, "a", buffering=1)

    original_stdout = sys.stdout
    original_stderr = sys.stderr

    sys.stdout = Tee(original_stdout, log_file)
    sys.stderr = Tee(original_stderr, log_file)

    try:
        print("\n")
        print("STEP 5: EMPIRICAL VELOCITY-FIELD ANALYSIS")
        print("\n")

        print(f"Started: {datetime.now()}")
        print(f"Training size: N={TRAINING_SIZE}")
        print(f"Model seed reference: {MODEL_SEED}")
        print(f"Samples per time bin: {SAMPLES_PER_BIN}")

        device = get_device()

        print(f"Device: {device}")

        (train_dataset, training_pool, _, test_dataset) = get_mnist_datasets(SEED)
        (candidate_indices, member_indices, nonmember_indices, member_labels, 
        nonmember_labels, member_loader, nonmember_loader) = select_evaluation_sets(train_dataset, training_pool,
                                                            test_dataset)

        # Load the exact training candidate set

        print("\nLoading empirical training distribution...")

        candidate_images = torch.stack([train_dataset[int(index)][0] for index in candidate_indices])
        candidate_images = candidate_images.to(device).flatten(start_dim=1)
        candidate_position_map = {int(image_index): position for position, image_index in enumerate(
                                    candidate_indices)}

        print(f"Candidate tensor shape: " f"{tuple(candidate_images.shape)}")
        print("Candidate images are the same 100 images " "used to train the N=100 model.")

        all_results = {}
        csv_rows = []

        # Evaluate all ten time bins

        for bin_index, time_interval in enumerate(TIME_BINS):
            start, end = time_interval
            bin_name = (f"{start:.1f}-{end:.1f}")

            print("\n")
            print(f"Time interval: {bin_name}")
            print("\n")

            evaluation_seed = (SEED + 1000 + bin_index)
            generator = torch.Generator(device=device)
            generator.manual_seed(evaluation_seed)
            times = start + (end - start) * torch.rand(SAMPLES_PER_BIN, generator=generator, device=device)

            noise = torch.randn(SAMPLES_PER_BIN, 1, IMAGE_SIZE, IMAGE_SIZE, generator=generator, device=device)

            # Members
            member_results = evaluate_split(member_loader, member_indices, candidate_images, candidate_position_map,
                                times, noise, device, split="member")

            # Non-members
            nonmember_results = evaluate_split(nonmember_loader, nonmember_indices, candidate_images, candidate_position_map, times,
                                 noise, device, split="nonmember")

            # Aggregate metrics
            summary = calculate_summary(member_results, nonmember_results, bin_index)
            all_results[bin_name] = summary

            print("\nInclusive empirical field:")
            print(f"  Member MSE:    " f"{summary['inclusive']['member_mean_mse']:.6f}")
            print(f"  Non-member MSE:" f" {summary['inclusive']['nonmember_mean_mse']:.6f}")
            print(f"  Error gap:     " f"{summary['inclusive']['mean_error_gap']:.6f}")
            print(f"  ROC-AUC:       " f"{summary['inclusive']['roc_auc']:.4f}")
            print(f"  Mean member N_eff: " f"{summary['inclusive']['member_mean_neff']:.3f}")
            print("\nLeave-one-out empirical field:")
            print(f"  Member MSE:    " f"{summary['loo']['member_mean_mse']:.6f}")
            print(f"  Non-member MSE:" f" {summary['loo']['nonmember_mean_mse']:.6f}")
            print(f"  Error gap:     " f"{summary['loo']['mean_error_gap']:.6f}")
            print(f"  ROC-AUC:       " f"{summary['loo']['roc_auc']:.4f}")
            print(f"  Mean member N_eff: " f"{summary['loo']['member_mean_neff']:.3f}")
            print("\nMean inclusive self-weight: " f"{summary['mean_inclusive_self_weight']:.6f}")

            # Store per-image results
            for i in range(len(member_indices)):
                csv_rows.append({
                    "split": "member",
                    "image_index": member_results["image_indices"][i],
                    "digit_label": member_results["labels"][i],
                    "time_bin": bin_name,
                    "inclusive_mse": member_results["inclusive_mse"][i],
                    "loo_mse": member_results["loo_mse"][i],
                    "inclusive_neff": member_results["inclusive_neff"][i],
                    "loo_neff": member_results["loo_neff"][i],
                    "inclusive_self_weight": member_results[
                        "inclusive_self_weight"
                    ][i],
                })

            for i in range(len(nonmember_indices)):
                csv_rows.append({
                    "split": "nonmember",
                    "image_index": nonmember_results["image_indices"][i],
                    "digit_label": nonmember_results["labels"][i],
                    "time_bin": bin_name,
                    "inclusive_mse": nonmember_results["inclusive_mse"][i],
                    "loo_mse": nonmember_results["loo_mse"][i],
                    "inclusive_neff": nonmember_results["inclusive_neff"][i],
                    "loo_neff": nonmember_results["loo_neff"][i],
                    "inclusive_self_weight": "",
                })

        # Save results

        metadata = {
            "experiment": "empirical_velocity_field",
            "training_size": TRAINING_SIZE,
            "model_seed_reference": MODEL_SEED,
            "candidate_count": len(candidate_indices),
            "member_count": len(member_indices),
            "nonmember_count": len(nonmember_indices),
            "samples_per_bin": SAMPLES_PER_BIN,
            "time_bins": [
                [float(start), float(end)]
                for start, end in TIME_BINS
            ],
            "candidate_distribution": (
                "First N images in training_pool"
            ),
            "loo_description": (
                "For members, remove the queried training image. "
                "For non-members, use all N training candidates."
            ),
            "velocity_field": (
                "Finite empirical conditional expectation "
                "under the Gaussian straight-line path."
            ),
            "results": all_results,
        }

        json_path = (METRICS_DIR / f"{OUTPUT_NAME}.json")
        csv_path = (METRICS_DIR / f"{OUTPUT_NAME}.csv")
        save_json(metadata, json_path)
        save_csv(csv_rows, csv_path)

        print("\nResults saved:")
        print(f"  JSON: {json_path}")
        print(f"  CSV:  {csv_path}")

        # Plots
        plot_error_gaps(all_results)
        plot_auc(all_results)
        plot_effective_samples(all_results)

        print("\n")
        print("STEP 5 COMPLETED")
        print("\n")
        print(f"Finished: {datetime.now()}")
        print(f"Log: {log_path}")

    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()

if __name__ == "__main__":
    main()
