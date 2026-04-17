import argparse
from pathlib import Path

from app.vjepa_droid.runpod import default_runpod_cleanup_targets, remove_paths


def main():
    parser = argparse.ArgumentParser(description="Delete generated smoke artifacts before a real Runpod training run.")
    parser.add_argument("--repo-root", default=".", help="Repository root used to resolve generated artifact paths.")
    parser.add_argument("--yes", action="store_true", help="Actually delete the discovered targets.")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).expanduser().resolve()
    targets = default_runpod_cleanup_targets(repo_root)

    if not targets:
        print("No generated Runpod cleanup targets were found.")
        return

    print("Cleanup targets:")
    for target in targets:
        print(target)

    if not args.yes:
        print("Dry run only. Re-run with --yes to remove these paths.")
        return

    removed_paths = remove_paths(targets)
    print("Removed paths:")
    for removed_path in removed_paths:
        print(removed_path)


if __name__ == "__main__":
    main()
