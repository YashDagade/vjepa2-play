import argparse
from pathlib import Path

import torch

from app.vjepa_droid.runpod import VJEPA2_CHECKPOINT_URLS, ensure_directory


def main():
    parser = argparse.ArgumentParser(description="Download official V-JEPA2 checkpoints.")
    parser.add_argument("--model", default="vitg", choices=sorted(VJEPA2_CHECKPOINT_URLS.keys()))
    parser.add_argument("--output-dir", required=True, help="Directory to store checkpoints.")
    parser.add_argument("--filename", default=None, help="Optional override filename.")
    args = parser.parse_args()

    url = VJEPA2_CHECKPOINT_URLS[args.model]
    output_dir = Path(args.output_dir).expanduser().resolve()
    ensure_directory(output_dir)
    filename = args.filename or f"{args.model}.pt"
    destination = output_dir / filename

    if destination.exists():
        print(f"Checkpoint already exists at {destination}")
        return

    print(f"Downloading checkpoint from {url} to {destination}")
    state_dict = torch.hub.load_state_dict_from_url(url, map_location="cpu", progress=True)
    torch.save(state_dict, destination)
    print(f"Saved checkpoint to {destination}")


if __name__ == "__main__":
    main()
