
import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score, roc_curve
from models.flow_model import FlowMatchingUNet
from src.dataset import get_datasets


@torch.no_grad()
def evaluate_dataset(model, dataset, num_images=1000, num_draws=20, batch_size=32, device="cuda"):
    subset = Subset(dataset, range(num_images))
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False)
    scores = []
    model.eval()

    for images, _ in loader:
        images = images.to(device)
        batch_size_actual = images.shape[0]

        # Repeat each image for independent noise/time samples
        x1 = images.repeat_interleave(num_draws, dim=0)

        # Sample Gaussian noise and time
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.shape[0], device=device)

        # Construct interpolated images and target velocities
        t_view = t.view(-1, 1, 1, 1)
        xt = (1 - t_view) * x0 + t_view * x1
        target_velocity = x1 - x0

        # Predict velocity and calculate per-image errors
        predicted_velocity = model(xt, t)

        errors = (predicted_velocity - target_velocity).pow(2)
        errors = errors.flatten(start_dim=1).mean(dim=1)

        # Average the errors across the trials for each image
        errors = errors.view(batch_size_actual, num_draws)
        image_scores = errors.mean(dim=1)

        scores.extend(image_scores.cpu().tolist())

    return np.array(scores)


def main():
    torch.manual_seed(123)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(123)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs("results", exist_ok=True)

    # Load the trained baseline model
    model = FlowMatchingUNet().to(device)

    checkpoint = torch.load("checkpoints/baseline_unet_best.pt", map_location=device, weights_only=True)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Load the same dataset splits used during training
    train_dataset, _, test_dataset = get_datasets()

    print("Evaluating training members...")
    member_scores = evaluate_dataset(model, train_dataset, device=device)

    print("Evaluating unseen test images...")
    nonmember_scores = evaluate_dataset(model, test_dataset, device=device)

    # Combine scores and membership labels
    scores = np.concatenate([member_scores, nonmember_scores])
    labels = np.concatenate([np.ones(len(member_scores)), np.zeros(len(nonmember_scores))])

    # Lower prediction error indicates a stronger membership signal
    auc = roc_auc_score(labels, -scores)

    # Calculate TPR at 1% FPR using the ROC curve
    fpr, tpr, thresholds = roc_curve(labels, -scores)

    valid_indices = np.where(fpr <= 0.01)[0]
    tpr_at_1fpr = tpr[valid_indices[-1]]

    print("\nMembership Evaluation:\n")
    print(f"Member mean error:    {member_scores.mean():.6f}")
    print(f"Non-member mean error:{nonmember_scores.mean():.6f}")
    print(f"Member median error:  {np.median(member_scores):.6f}")
    print(f"Non-member median:    {np.median(nonmember_scores):.6f}")
    print(f"ROC-AUC:              {auc:.4f}")
    print(f"TPR at 1% FPR:        {tpr_at_1fpr:.4f}")

    # Plot score distributions
    plt.figure(figsize=(8, 5))

    plt.hist(member_scores, bins=40, alpha=0.6, label="Members")
    plt.hist(nonmember_scores, bins=40, alpha=0.6, label="Non-members")

    plt.xlabel("Average velocity prediction MSE")
    plt.ylabel("Number of images")
    plt.title("Membership Score Distribution")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/membership_distribution.png", dpi=150)
    plt.close()

    # Plot ROC curve
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "--", label="Random classifier")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Membership Inference ROC Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/membership_roc.png", dpi=150)
    plt.close()

    # Save raw scores and metrics
    results = {
        "member_scores": member_scores.tolist(),
        "nonmember_scores": nonmember_scores.tolist(),
        "roc_auc": float(auc),
        "tpr_at_1_percent_fpr": float(tpr_at_1fpr),
        "member_mean": float(member_scores.mean()),
        "nonmember_mean": float(nonmember_scores.mean())
    }

    with open("results/membership_results.json", "w") as f:
        json.dump(results, f, indent=4)

    print("\nSaved membership results and plots.")


if __name__ == "__main__":
    main()
