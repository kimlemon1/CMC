import argparse
from pathlib import Path

import torch
import yaml

from cmc.model import VideoModel
from cmc.training import fit


def main():
    root = Path(__file__).resolve().parent
    config = yaml.safe_load((root / "config.yaml").read_text())
    parser = argparse.ArgumentParser(description="Train one CMC motion adapter.")
    parser.add_argument("example", choices=config["examples"])
    parser.add_argument("--steps", type=int, default=config["steps"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or config["save_every"] < 1:
        parser.error("steps and save_every must be positive")
    config["steps"] = args.steps
    example = config["examples"][args.example]
    output = args.output or Path("outputs") / args.example
    if output.exists() and any(output.glob("step-*")):
        parser.error("Checkpoints already exist. Choose a new --output directory.")
    video = root / example["video"]
    if not video.is_file():
        parser.error(f"Missing reference {video}")
    torch.manual_seed(config["seed"])
    model = VideoModel(example["prompt"])
    target = model.reference(video, example["reference"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "prompt.txt").write_text(example["prompt"] + "\n")
    fit(model, target, config, output)


if __name__ == "__main__":
    main()
