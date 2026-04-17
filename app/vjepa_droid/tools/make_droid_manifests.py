import argparse
from pathlib import Path

from app.vjepa_droid.runpod import discover_droid_trajectories, split_train_qual_manifests, write_manifest


def main():
    parser = argparse.ArgumentParser(description="Generate DROID train/qual manifests from a dataset root.")
    parser.add_argument("--root", required=True, help="Path to DROID root directory.")
    parser.add_argument("--output-dir", required=True, help="Directory to write CSV manifests.")
    parser.add_argument("--qual-count", type=int, default=8, help="Number of trajectories for the qual split.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for deterministic split.")
    args = parser.parse_args()

    trajectories = discover_droid_trajectories(args.root)
    train_paths, qual_paths = split_train_qual_manifests(trajectories, qual_count=args.qual_count, seed=args.seed)

    output_dir = Path(args.output_dir).expanduser().resolve()
    train_csv = write_manifest(train_paths, output_dir / "droid_train_paths.csv")
    qual_csv = write_manifest(qual_paths, output_dir / "droid_qual_paths.csv")

    print(f"Discovered {len(trajectories)} trajectories.")
    print(f"Wrote train manifest: {train_csv}")
    print(f"Wrote qual manifest: {qual_csv}")


if __name__ == "__main__":
    main()
