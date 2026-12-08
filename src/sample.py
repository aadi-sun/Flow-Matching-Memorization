import os
import torch
from torchvision.utils import save_image
from models.flow_model import FlowMatchingUNet


def load_model(checkpoint_path, device):
    model = FlowMatchingUNet().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def generate_samples(model, num_samples=64, steps=100, device="cuda"):
    model.eval()

    # Begin with Gaussian noise
    x = torch.randn(num_samples, 1, 28, 28, device=device)
    dt = 1.0 / steps

    # Integrate the learned velocity field
    for i in range(steps):
        t_value = i / steps
        t = torch.full((num_samples,), t_value, device=device)
        velocity = model(x, t)
        x = x + dt * velocity

    return x


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results", exist_ok=True)

    # Load the trained model
    model = load_model("checkpoints/baseline_unet_best.pt", device)

    # Generate samples
    samples = generate_samples(model, num_samples=64, steps=100, device=device)

    print("Generated tensor shape:", samples.shape)
    print("Generated value range:", samples.min().item(), samples.max().item())

    # Clamp pixels to the range used by our training images
    samples = samples.clamp(-1, 1)

    save_image(samples, "results/baseline_samples.png", nrow=8, normalize=True, value_range=(-1, 1))
    print("Saved samples to results/baseline_samples.png")


if __name__ == "__main__":
    main()