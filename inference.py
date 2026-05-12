"""Inference script for DDPM"""

import argparse
import torch
from pathlib import Path
from config import *
from ddpm import SimpleUNet, DiffusionSchedule


def main():
    parser = argparse.ArgumentParser(description="DDPM inference")
    parser.add_argument("--mode", type=str, default="generate", 
                        choices=["generate", "reconstruct", "app"],
                        help="Inference mode")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint path")
    parser.add_argument("--target", type=str, default=None, help="Target image for reconstruction")
    parser.add_argument("--num-samples", type=int, default=NUM_SAMPLES, help="Number of samples to generate")
    parser.add_argument("--guidance-scale", type=float, default=GUIDANCE_SCALE, help="Guidance scale")
    parser.add_argument("--device", type=str, default=DEVICE, help="Device (cuda or cpu)")
    parser.add_argument("--output", type=str, default=str(OUTPUT_DIR), help="Output directory")
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print(" "*20 + "DDPM INFERENCE")
    print("="*70)
    print(f"Mode: {args.mode}")
    print(f"Device: {args.device}")
    print(f"Checkpoint: {args.checkpoint}")
    print("="*70 + "\n")
    
    device = torch.device(args.device)
    
    # Verify checkpoint exists
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return
    
    print("✅ Inference setup complete!")
    print(f"\n📂 Output directory: {args.output}")


if __name__ == "__main__":
    main()
