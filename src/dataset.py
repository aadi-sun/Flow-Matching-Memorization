import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from configs.config import (DATA_DIR, VALIDATION_SIZE, BATCH_SIZE, NUM_WORKERS)


def get_mnist_datasets(seed=42):
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,)),])
    train_dataset = datasets.MNIST(root=str(DATA_DIR), train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=transform)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(train_dataset), generator=generator).tolist()
    validation_indices = indices[:VALIDATION_SIZE]
    training_pool = indices[VALIDATION_SIZE:]
    validation_dataset = Subset(train_dataset, validation_indices)

    return train_dataset, training_pool, validation_dataset, test_dataset


def get_training_subset(train_dataset, training_pool, size):
    if size > len(training_pool):
        raise ValueError("Training size exceeds available training data.")

    return Subset(train_dataset, training_pool[:size])


def get_dataloaders(train_dataset, validation_dataset):
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())
    validation_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())
    return train_loader, validation_loader