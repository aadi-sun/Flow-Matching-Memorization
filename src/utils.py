import json
import random
from pathlib import Path
import numpy as np
import torch
from configs.config import (CHECKPOINT_DIR, RESULTS_DIR, PLOT_DIR, METRICS_DIR)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_directories():
    directories = [CHECKPOINT_DIR, RESULTS_DIR, PLOT_DIR, METRICS_DIR]
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as file:
        json.dump(data, file, indent=4)