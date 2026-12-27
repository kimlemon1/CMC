import argparse
from pathlib import Path

from diffusers.utils import export_to_video

from cmc.config import load_config
from cmc.model import VideoModel


def main():
    parser = argparse.ArgumentParser(description="Sample a video from a CMC adapter.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not (args.checkpoint / "adapter_model.safetensors").is_file():
        parser.error("Pass the step directory containing adapter_model.safetensors")
    prompt_file = args.checkpoint.parent / "prompt.txt"
    if not args.prompt and not prompt_file.is_file():
        parser.error("Provide --prompt when using a standalone adapter")
    prompt = args.prompt or prompt_file.read_text().strip()
    output = args.output or args.checkpoint / f"seed-{args.seed}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    frames = VideoModel(prompt, load_config(), checkpoint=args.checkpoint).generate(args.seed)
    export_to_video(frames, str(output), fps=8)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
