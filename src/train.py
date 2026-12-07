import torch
import torch.optim as optim
from torch.utils.data import DataLoader, RandomSampler
from tqdm import tqdm
from configs.config import (SEED, TRAINING_SEEDS, TRAINING_SIZES, TRAINING_STEPS, VALIDATION_INTERVAL, 
                            BATCH_SIZE, LEARNING_RATE, WEIGHT_DECAY, NUM_WORKERS, IMAGE_SIZE, 
                            EXPERIMENT_NAME, CHECKPOINT_DIR, METRICS_DIR)
from src.dataset import (get_mnist_datasets, get_training_subset,)
from src.model import FlowMatchingUNet
from src.flow_matching import flow_matching_loss
from src.utils import (set_seed, get_device, create_directories, save_json,)


def validation_loss(model, loader, device, seed):
    model.eval()
    total_loss = 0.0
    total_images = 0
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    with torch.inference_mode():
        for images, _ in loader:
            images = images.to(device)
            batch_size = images.shape[0]
            x0 = torch.randn(images.shape, generator=generator, device=device)
            t = torch.rand(batch_size, generator=generator, device=device)
            t_image = t[:, None, None, None]
            xt = (1.0 - t_image) * x0 + t_image * images
            target_velocity = images - x0
            prediction = model(xt, t)
            loss = torch.mean((prediction - target_velocity) ** 2)
            total_loss += loss.item() * batch_size
            total_images += batch_size

    return total_loss / total_images


def make_training_loader(dataset, seed, device):
    sampler_generator = torch.Generator()
    sampler_generator.manual_seed(seed + 50000)
    sampler = RandomSampler(dataset, replacement=True, num_samples=TRAINING_STEPS * BATCH_SIZE, 
                            generator=sampler_generator)

    return DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler, drop_last=True, 
                        num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"))


def train_model(training_dataset, validation_loader, training_size, seed, device):
    # Same seed gives the same initial model weights across
    # dataset sizes for a given experimental seed.
    set_seed(seed)

    model = FlowMatchingUNet().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,)
    train_loader = make_training_loader(training_dataset, seed, device,)
    best_validation_loss = float("inf")

    history = {"training_loss": [], "validation_loss": [], "validation_steps": []}

    checkpoint_name = (f"fm_mnist_{EXPERIMENT_NAME}_" f"n{training_size}_seed{seed}")

    best_path = CHECKPOINT_DIR / f"{checkpoint_name}_best.pt"
    final_path = CHECKPOINT_DIR / f"{checkpoint_name}_final.pt"

    progress = tqdm(train_loader, total=TRAINING_STEPS, desc=f"N={training_size}, seed={seed}")

    for step, (images, _) in enumerate(progress, start=1):
        model.train()
        images = images.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = flow_matching_loss(model, images)
        loss.backward()
        optimizer.step()
        train_loss = loss.item()
        history["training_loss"].append(train_loss)

        # cool progress bar
        progress.set_postfix(loss=f"{train_loss:.4f}", step=step)

        should_validate = (step % VALIDATION_INTERVAL == 0 or step == TRAINING_STEPS)

        if not should_validate:
            continue

        val_loss = validation_loss(model, validation_loader, device, seed=SEED + 10000)

        history["validation_loss"].append(val_loss)
        history["validation_steps"].append(step)

        print(f"\nN={training_size} | Seed={seed} | " f"Step={step}/{TRAINING_STEPS} | "
             f"Train={train_loss:.6f} | " f"Validation={val_loss:.6f}")

        checkpoint = {"model_state_dict": model.state_dict(), "training_size": training_size, "seed": seed, 
                     "step": step, "validation_loss": val_loss}

        if val_loss < best_validation_loss:
            best_validation_loss = val_loss
            torch.save(checkpoint, best_path)

        if step == TRAINING_STEPS:
            torch.save(checkpoint, final_path)

    history_path = (METRICS_DIR / f"{checkpoint_name}_history.json")

    save_json(history, history_path)

    print(f"Best checkpoint: {best_path}")
    print(f"Final checkpoint: {final_path}")

    return history


def main():
    create_directories()
    set_seed(SEED)

    device = get_device()
    print(f"Training on: {device}")
    print(f"Experiment: {EXPERIMENT_NAME}")
    print(f"Optimizer updates per model: {TRAINING_STEPS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Seeds: {TRAINING_SEEDS}")

    (train_dataset, training_pool, validation_dataset, _) = get_mnist_datasets(SEED)

    validation_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                                    num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"))

    for seed in TRAINING_SEEDS:
        for training_size in TRAINING_SIZES:
            print("\n" + "=" * 65)
            print(f"Training N={training_size}, seed={seed}")
            print("=" * 65)

            subset = get_training_subset(train_dataset, training_pool, training_size)
            train_model(subset, validation_loader, training_size, seed, device)

    print("\nAll controlled training runs completed.")


if __name__ == "__main__":
    main()