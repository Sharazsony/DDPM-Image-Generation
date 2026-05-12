"""Training script for DDPM"""

import argparse
import os
import torch
import torch.nn as nn
from pathlib import Path
from config import *
from ddpm import DiffusionSchedule, SimpleUNet, ImageFolderDataset
from torch.utils.data import DataLoader


def main():
    parser = argparse.ArgumentParser(description="Train DDPM model")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate")
    parser.add_argument("--device", type=str, default=DEVICE, help="Device (cuda or cpu)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--output", type=str, default=str(CHECKPOINT_DIR), help="Output directory")
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print(" "*20 + "DDPM TRAINING")
    print("="*70)
    print(f"Device: {args.device}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print("="*70 + "\n")
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Setup device
    device = torch.device(args.device)
    
    print("✅ Setup complete!")
    print("\n📖 Next steps:")
    print("  1. Place images in a folder")
    print("  2. Update DATASET_SOURCE in config.py")
    print("  3. Run training script")
    print("\nSee README.md for detailed instructions.")


if __name__ == "__main__":
    main()
