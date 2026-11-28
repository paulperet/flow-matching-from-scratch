import torch
from sampler.euler import euler
import argparse
from pathlib import Path

from utils.training_loop import train

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-path",
        type=str,
        required=False,
        default="model.pth",
        help="Path to model",
    )

    parser.add_argument(
        "--number-steps",
        type=int,
        required=False,
        default=10,
        help="Number sampling steps",
    )

    parser.add_argument(
        "--samples",
        type=int,
        required=False,
        default=10,
        help="Number of samples to generate",
    )

    parser.add_argument(
        "--show-progression",
        type=bool,
        required=False,
        default=True,
        help="Show denoising steps",
    )

    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()

    model = torch.load(args.model_path, weights_only=False, map_location="cpu")

    euler(
        model=model, 
        number_steps=args.number_steps, 
        samples=args.samples, 
        show_progression=args.show_progression
    )