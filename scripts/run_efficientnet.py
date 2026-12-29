"""Run EfficientNet-B0 experiments.

Examples:
    python -m scripts.run_efficientnet --experiment e1
    python -m scripts.run_efficientnet --experiment e2
    python -m scripts.run_efficientnet --experiment e2 --split external
"""

import argparse
import json

from src.training.train_efficientnet import run
from src.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Train/evaluate EfficientNet-B0 E1 or E2")
    parser.add_argument("--experiment", choices=["e1", "e2"], required=True)
    parser.add_argument("--split", choices=["val", "test", "external"], default="val")
    parser.add_argument("--config", default="configs/efficientnet.yaml")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-workers", type=int, help="Override DataLoader workers (use 0 if Colab multiprocessing is unstable).")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.num_workers is not None:
        if args.num_workers < 0:
            parser.error("--num-workers must be zero or greater")
        config["data"]["num_workers"] = args.num_workers
    metrics = run(args.experiment, args.split, config)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
