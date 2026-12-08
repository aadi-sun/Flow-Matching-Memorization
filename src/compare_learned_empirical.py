import csv
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from configs.config import (SEED, TIME_BINS, EVAL_MEMBER_COUNT, EVAL_SAMPLES_PER_BIN, BOOTSTRAP_REPLICATES,
                            BOOTSTRAP_CONFIDENCE, IMAGE_SIZE, EXPERIMENT_NAME, CHECKPOINT_DIR, METRICS_DIR, PLOT_DIR)
from src.dataset import get_mnist_datasets
from src.model import FlowMatchingUNet
from src.utils import get_device, create_directories


TRAINING_SIZE = 100
MODEL_SEED = 42
IMAGE_BATCH_SIZE = 8
OUTPUT_NAME = "step6_learned_vs_empirical_n100_seed42"


def select_evaluation_data(train_dataset, training_pool, test_dataset):
    rng = np.random.default_rng(SEED + TRAINING_SIZE)
    training_pool = np.asarray(training_pool)
    member_count = min(EVAL_MEMBER_COUNT, TRAINING_SIZE)
    member_indices = rng.choice(training_pool[:TRAINING_SIZE], size=member_count, replace=False)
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

    assert np.array_equal(
        np.unique(member_labels, return_counts=True)[1],
        np.unique(nonmember_labels, return_counts=True)[1],
    )

    print(f"Members:     {len(member_indices)}")
    print(f"Non-members: {len(nonmember_indices)}")

    return member_indices.tolist(), nonmember_indices.tolist(), member_labels.tolist(), nonmember_labels.tolist()


def get_images(dataset, indices):
    images = []

    for index in indices:
        image, _ = dataset[int(index)]
        images.append(image)

    return torch.stack(images)


def load_model(device):
    checkpoint_path = CHECKPOINT_DIR / f"fm_mnist_{EXPERIMENT_NAME}_n{TRAINING_SIZE}_seed{MODEL_SEED}_best.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = FlowMatchingUNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint: {checkpoint_path}")
    return model


def evaluate_method(model, query_images, query_indices, candidate_images, time_interval, evaluation_seed, device):
    t_min, t_max = time_interval
    num_samples = EVAL_SAMPLES_PER_BIN
    generator = torch.Generator(device=device)
    generator.manual_seed(evaluation_seed)

    times = t_min + (t_max - t_min) * torch.rand(num_samples, generator=generator, device=device)
    noise = torch.randn(num_samples, 1, IMAGE_SIZE, IMAGE_SIZE, generator=generator, device=device)

    candidate_flat = candidate_images.reshape(len(candidate_images), -1).to(device=device, dtype=torch.float64)
    candidate_count = candidate_flat.shape[0]
    candidate_norms = candidate_flat.square().sum(dim=1)

    all_model_errors = []
    all_empirical_errors = []
    all_discrepancies = []

    with torch.inference_mode():
        for start in range(0, len(query_images), IMAGE_BATCH_SIZE):
            end = min(start + IMAGE_BATCH_SIZE, len(query_images))
            images = query_images[start:end].to(device)
            indices = query_indices[start:end]
            batch_size = images.shape[0]

            images_expanded = images[:, None].expand(-1, num_samples, -1, -1, -1)
            noise_expanded = noise[None].expand(batch_size, -1, -1, -1, -1)
            times_expanded = times[None].expand(batch_size, -1)
            t_image = times_expanded[:, :, None, None, None]
            xt = (1.0 - t_image) * noise_expanded + t_image * images_expanded
            target_velocity = images_expanded - noise_expanded

            flat_xt = xt.reshape(batch_size * num_samples, 1, IMAGE_SIZE, IMAGE_SIZE)
            flat_times = times_expanded.reshape(-1)

            # U-Net velocity field
            predicted_velocity = model(flat_xt, flat_times)
            predicted_velocity = predicted_velocity.reshape(batch_size, num_samples, -1)

            # LOO velocity field
            xt_flat = xt.reshape(batch_size, num_samples, -1).to(torch.float64)
            t_double = times_expanded.to(torch.float64)

            # ||xt - t*xi||^2
            # Computed using ||xt||^2 + t^2||xi||^2 - 2t(xt . xi)
            xt_norms = xt_flat.square().sum(dim=2)
            dot_products = torch.bmm(xt_flat, candidate_flat.T.expand(batch_size, -1, -1))

            distances = (
                xt_norms[:, :, None]
                + t_double[:, :, None].square() * candidate_norms[None, None, :]
                - 2.0 * t_double[:, :, None] * dot_products
            )
            distances = distances.clamp_min(0.0)
            denominator = (2.0 * (1.0 - t_double).square()).clamp_min(1e-12)
            log_weights = -distances / denominator[:, :, None]

            # Exclude the queried member from its own empirical candidate set
            for local_index, dataset_index in enumerate(indices):
                candidate_positions = np.where(candidate_indices == int(dataset_index))[0]

                if len(candidate_positions) > 0:
                    candidate_position = int(candidate_positions[0])
                    log_weights[local_index, :, candidate_position] = -torch.inf

            weights = torch.softmax(log_weights, dim=2)

            # E[x1 | xt] under the finite empirical training distribution
            empirical_endpoint = torch.bmm(weights, candidate_flat.expand(batch_size, -1, -1))

            # u_hat = (E[x1 | xt] - xt) / (1-t)
            time_denominator = (1.0 - t_double).clamp_min(1e-6)
            empirical_velocity = (empirical_endpoint - xt_flat) / time_denominator[:, :, None]

            # Compare both fields against the same target
            target_flat = target_velocity.reshape(batch_size, num_samples, -1).to(torch.float64)
            model_flat = predicted_velocity.to(torch.float64)

            model_errors = (model_flat - target_flat).square().mean(dim=2)
            empirical_errors = (empirical_velocity - target_flat).square().mean(dim=2)
            discrepancies = (model_flat - empirical_velocity).square().mean(dim=2)

            all_model_errors.extend(model_errors.mean(dim=1).cpu().numpy().tolist())
            all_empirical_errors.extend(empirical_errors.mean(dim=1).cpu().numpy().tolist())
            all_discrepancies.extend(discrepancies.mean(dim=1).cpu().numpy().tolist())

    return {
        "model_errors": np.asarray(all_model_errors, dtype=np.float64),
        "empirical_errors": np.asarray(all_empirical_errors, dtype=np.float64),
        "discrepancies": np.asarray(all_discrepancies, dtype=np.float64),
    }


def calculate_auc_metrics(member_errors, nonmember_errors, member_labels, nonmember_labels, seed):
    rng = np.random.default_rng(seed)

    member_errors = np.asarray(member_errors)
    nonmember_errors = np.asarray(nonmember_errors)
    member_labels = np.asarray(member_labels)
    nonmember_labels = np.asarray(nonmember_labels)

    labels = np.concatenate([np.ones(len(member_errors)), np.zeros(len(nonmember_errors))])
    scores = np.concatenate([-member_errors, -nonmember_errors])

    observed_auc = roc_auc_score(labels, scores)

    member_classes = np.unique(member_labels)
    member_groups = {digit: -member_errors[member_labels == digit] for digit in member_classes}
    nonmember_groups = {digit: -nonmember_errors[nonmember_labels == digit] for digit in member_classes}

    bootstrap_aucs = []

    for _ in range(BOOTSTRAP_REPLICATES):
        sampled_members = []
        sampled_nonmembers = []

        for digit in member_classes:
            sampled_members.extend(rng.choice(member_groups[digit], size=len(member_groups[digit]), replace=True))
            sampled_nonmembers.extend(rng.choice(nonmember_groups[digit], size=len(nonmember_groups[digit]), replace=True))

        sampled_scores = np.concatenate([sampled_members, sampled_nonmembers])
        sampled_labels = np.concatenate([np.ones(len(sampled_members)), np.zeros(len(sampled_nonmembers))])

        bootstrap_aucs.append(roc_auc_score(sampled_labels, sampled_scores))

    alpha = 1.0 - BOOTSTRAP_CONFIDENCE
    lower = np.quantile(bootstrap_aucs, alpha / 2)
    upper = np.quantile(bootstrap_aucs, 1.0 - alpha / 2)

    fpr, tpr, _ = roc_curve(labels, scores)
    valid = np.where(fpr <= 0.01)[0]
    tpr_at_1fpr = float(tpr[valid[-1]])

    return {
        "member_mean_error": float(member_errors.mean()),
        "nonmember_mean_error": float(nonmember_errors.mean()),
        "mean_error_gap": float(nonmember_errors.mean() - member_errors.mean()),
        "roc_auc": float(observed_auc),
        "auc_ci_lower": float(lower),
        "auc_ci_upper": float(upper),
        "tpr_at_1_percent_fpr": tpr_at_1fpr,
    }


def save_results(results, rows):
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    json_path = METRICS_DIR / f"{OUTPUT_NAME}.json"
    csv_path = METRICS_DIR / f"{OUTPUT_NAME}.csv"

    with open(json_path, "w") as file:
        json.dump(results, file, indent=4)

    fieldnames = [
        "time_bin",
        "split",
        "image_index",
        "digit_label",
        "model_error",
        "empirical_error",
        "field_discrepancy",
    ]

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved JSON: {json_path}")
    print(f"Saved CSV:  {csv_path}")


def plot_results(results):
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    bin_labels = list(results.keys())
    x = np.arange(len(bin_labels))

    for method in ["model", "empirical"]:
        auc_values = [results[b]["methods"][method]["roc_auc"] for b in bin_labels]
        lower = [
            results[b]["methods"][method]["roc_auc"] - results[b]["methods"][method]["auc_ci_lower"]
            for b in bin_labels
        ]
        upper = [
            results[b]["methods"][method]["auc_ci_upper"] - results[b]["methods"][method]["roc_auc"]
            for b in bin_labels
        ]

        plt.figure(figsize=(10, 5))
        plt.errorbar(x, auc_values, yerr=[lower, upper], marker="o", capsize=4, label=method.capitalize())
        plt.axhline(0.5, linestyle="--", label="Random classification")
        plt.xticks(x, bin_labels)
        plt.xlabel("Time interval")
        plt.ylabel("Membership ROC-AUC")
        plt.title(f"Learned vs LOO empirical field: {method.capitalize()}")
        plt.ylim(0.3, 0.8)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()

        path = PLOT_DIR / f"{OUTPUT_NAME}_{method}_auc.png"
        plt.savefig(path, dpi=200)
        plt.close()

    # Compare the average error gaps directly.
    model_gaps = [results[b]["methods"]["model"]["mean_error_gap"] for b in bin_labels]
    empirical_gaps = [results[b]["methods"]["empirical"]["mean_error_gap"] for b in bin_labels]

    plt.figure(figsize=(10, 5))
    plt.plot(x, model_gaps, marker="o", label="Learned U-Net")
    plt.plot(x, empirical_gaps, marker="s", label="LOO empirical field")
    plt.axhline(0.0, linestyle="--")
    plt.xticks(x, bin_labels)
    plt.xlabel("Time interval")
    plt.ylabel("Non-member MSE - Member MSE")
    plt.title("Member error advantage: learned vs empirical field")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    path = PLOT_DIR / f"{OUTPUT_NAME}_error_gaps.png"
    plt.savefig(path, dpi=200)
    plt.close()

    # Compare learned field and empirical field directly.
    model_discrepancies = [results[b]["mean_field_discrepancy"] for b in bin_labels]

    plt.figure(figsize=(10, 5))
    plt.plot(x, model_discrepancies, marker="o")
    plt.xticks(x, bin_labels)
    plt.xlabel("Time interval")
    plt.ylabel("Mean squared field discrepancy")
    plt.title("Distance between learned and LOO empirical fields")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    path = PLOT_DIR / f"{OUTPUT_NAME}_field_discrepancy.png"
    plt.savefig(path, dpi=200)
    plt.close()

    print(f"Saved plots under: {PLOT_DIR}")


def main():
    create_directories()
    device = get_device()

    print("=" * 65)
    print("STEP 6: LEARNED VS LOO EMPIRICAL VELOCITY FIELD")
    print("=" * 65)
    print(f"Device: {device}")
    print(f"Training size: {TRAINING_SIZE}")
    print(f"Model seed: {MODEL_SEED}")
    print(f"Samples per time bin: {EVAL_SAMPLES_PER_BIN}")

    train_dataset, training_pool, _, test_dataset = get_mnist_datasets(SEED)

    member_indices, nonmember_indices, member_labels, nonmember_labels = select_evaluation_data(
        train_dataset, training_pool, test_dataset
    )

    # The empirical candidate set is the exact N=100 training subset
    # used by the controlled experiment.
    global candidate_indices
    candidate_indices = np.asarray(training_pool[:TRAINING_SIZE])

    candidate_images = get_images(train_dataset, candidate_indices)
    member_images = get_images(train_dataset, member_indices)
    nonmember_images = get_images(test_dataset, nonmember_indices)

    model = load_model(device)

    results = {}
    csv_rows = []

    for bin_index, time_interval in enumerate(TIME_BINS):
        start, end = time_interval
        bin_name = f"{start:.1f}-{end:.1f}"

        print("\n" + "-" * 65)
        print(f"Time interval: {bin_name}")
        print("-" * 65)

        evaluation_seed = SEED + 1000 + bin_index

        member_outputs = evaluate_method(
            model, member_images, member_indices, candidate_images, time_interval, evaluation_seed, device
        )
        nonmember_outputs = evaluate_method(
            model, nonmember_images, nonmember_indices, candidate_images, time_interval, evaluation_seed, device
        )

        bin_results = {"methods": {}}

        for method, error_key in [("model", "model_errors"), ("empirical", "empirical_errors")]:
            member_errors = member_outputs[error_key]
            nonmember_errors = nonmember_outputs[error_key]

            metrics = calculate_auc_metrics(
                member_errors, nonmember_errors, member_labels, nonmember_labels,
                seed=SEED + TRAINING_SIZE + MODEL_SEED + bin_index,
            )

            bin_results["methods"][method] = metrics

            print(f"\n  {method.upper()}")
            print(f"    Member MSE:     {metrics['member_mean_error']:.6f}")
            print(f"    Non-member MSE: {metrics['nonmember_mean_error']:.6f}")
            print(f"    Error gap:      {metrics['mean_error_gap']:.6f}")
            print(f"    ROC-AUC:        {metrics['roc_auc']:.4f}")
            print(f"    95% CI:         [{metrics['auc_ci_lower']:.4f}, {metrics['auc_ci_upper']:.4f}]")

        all_discrepancies = np.concatenate([
            member_outputs["discrepancies"],
            nonmember_outputs["discrepancies"],
        ])

        bin_results["mean_field_discrepancy"] = float(all_discrepancies.mean())

        print(f"\n  Mean field discrepancy: {bin_results['mean_field_discrepancy']:.6f}")

        results[bin_name] = bin_results

        for split, indices, labels, outputs in [
            ("member", member_indices, member_labels, member_outputs),
            ("nonmember", nonmember_indices, nonmember_labels, nonmember_outputs),
        ]:
            for i, image_index in enumerate(indices):
                csv_rows.append({
                    "time_bin": bin_name,
                    "split": split,
                    "image_index": int(image_index),
                    "digit_label": int(labels[i]),
                    "model_error": float(outputs["model_errors"][i]),
                    "empirical_error": float(outputs["empirical_errors"][i]),
                    "field_discrepancy": float(outputs["discrepancies"][i]),
                })

    save_results(results, csv_rows)
    plot_results(results)

    print("\n" + "=" * 65)
    print("STEP 6 FINISHED")
    print("=" * 65)


if __name__ == "__main__":
    main()