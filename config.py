"""
Configuration file for DDPM Image Generation
"""
import os
from pathlib import Path

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PATHS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

PROJECT_ROOT = Path(__file__).parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
LOGS_DIR = PROJECT_ROOT / "logs"
DATASET_DIR = PROJECT_ROOT / "datasets"

# Create directories
for d in [CHECKPOINT_DIR, OUTPUT_DIR, LOGS_DIR, DATASET_DIR]:
    d.mkdir(exist_ok=True, parents=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# IMAGE CONFIGURATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

IMAGE_SIZE = 128  # 128x128 or 256x256
IMAGE_CHANNELS = 3
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DIFFUSION CONFIGURATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

TIMESTEPS = 300              # 200-500 recommended
BETA_START = 1e-4
BETA_END = 0.02

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MODEL CONFIGURATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

BASE_CHANNELS = 64
TIME_EMBEDDING_DIM = 256
MODEL_DROPOUT = 0.0

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TRAINING CONFIGURATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

BATCH_SIZE = 16
NUM_WORKERS = 2
EPOCHS = 20
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP = 1.0
LR_SCHEDULER = 'cosine'  # 'none', 'cosine', 'step'

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DATASET CONFIGURATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Options: 'celebahq', 'ffhq', 'wikiart', 'manual', 'auto'
DATASET_SOURCE = 'celebahq'
MANUAL_DATASET_ROOT = None
MAX_IMAGES = 30000

KAGGLE_DATASETS = {
    'celebahq': 'denislukovnikov/celebahq256-images-only',
    'ffhq': 'greatgamedota/ffhq-face-data-set',
    'wikiart': 'sairam3/wikiart',
}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# INFERENCE CONFIGURATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

GUIDANCE_SCALE = 0.15       # For target-guided reconstruction
NUM_SAMPLES = 5
SEED = 42

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DEVICE CONFIGURATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

DEVICE = 'cuda'
DTYPE = 'float32'  # 'float32' or 'float16'
USE_MIXED_PRECISION = True
USE_GRADIENT_CHECKPOINTING = False

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LOGGING & MONITORING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

USE_TENSORBOARD = True
TENSORBOARD_DIR = LOGS_DIR
LOG_EVERY_N_STEPS = 10
SAVE_EVERY_N_EPOCHS = 1
EVAL_EVERY_N_EPOCHS = 1

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# EVALUATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

COMPUTE_PSNR = True
COMPUTE_SSIM = True


def print_config():
    """Print all configuration values"""
    config_dict = {k: v for k, v in globals().items() if k.isupper()}
    
    print("\n" + "="*70)
    print(" "*20 + "DDPM CONFIGURATION")
    print("="*70)
    
    sections = {
        "IMAGE": ["IMAGE_SIZE", "IMAGE_CHANNELS"],
        "DIFFUSION": ["TIMESTEPS", "BETA_START", "BETA_END"],
        "MODEL": ["BASE_CHANNELS", "TIME_EMBEDDING_DIM"],
        "TRAINING": ["BATCH_SIZE", "EPOCHS", "LEARNING_RATE", "LR_SCHEDULER"],
        "DATASET": ["DATASET_SOURCE", "MAX_IMAGES"],
        "DEVICE": ["DEVICE", "USE_MIXED_PRECISION"],
        "INFERENCE": ["GUIDANCE_SCALE", "NUM_SAMPLES"],
    }
    
    for section, keys in sections.items():
        print(f"\n{section}:")
        for key in keys:
            if key in config_dict:
                print(f"  {key}: {config_dict[key]}")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    print_config()
