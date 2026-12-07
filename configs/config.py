from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
PLOT_DIR = RESULTS_DIR / "plots"
METRICS_DIR = RESULTS_DIR / "metrics"

# Controlled experiment
EXPERIMENT_NAME = "controlled"
SEED = 42
TRAINING_SEEDS = [42, 43, 44]
TRAINING_SIZES = [100, 1000, 10000]

TRAINING_STEPS = 2000
VALIDATION_INTERVAL = 100
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
NUM_WORKERS = 2

# Dataset
VALIDATION_SIZE = 2000
IMAGE_SIZE = 28

# Model
BASE_CHANNELS = 64
TIME_EMBEDDING_DIM = 256

# Membership evaluation 
TIME_BINS = [
    (0.0, 0.1),
    (0.1, 0.2),
    (0.2, 0.3),
    (0.3, 0.4),
    (0.4, 0.5),
    (0.5, 0.6),
    (0.6, 0.7),
    (0.7, 0.8),
    (0.8, 0.9),
    (0.9, 1.0),
]

EVAL_MEMBER_COUNT = 1000
EVAL_NON_MEMBER_COUNT = 1000
EVAL_SAMPLES_PER_BIN = 100
EVAL_BATCH_SIZE = 16

# Statistical evaluation
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_CONFIDENCE = 0.95