import argparse
import json
import os
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from app.vjepa_droid.runpod import (
    discover_droid_trajectories,
    droid_trajectory_supports_clip_sampling,
    droid_raw_public_url,
    ensure_directory,
    split_train_qual_manifests_with_validation,
    write_manifest,
)


def load_selected_episodes(selection_json):
    selection_path = Path(selection_json).expanduser().resolve()
    with selection_path.open("r") as f:
        episodes = json.load(f)
    if not isinstance(episodes, list):
        raise ValueError(f"Expected a list of selected episodes in {selection_path}")
    return episodes


def summarize_selected_episodes(episodes):
    total_bytes = sum(int(episode.get("total_bytes", 0)) for episode in episodes)
    return {
        "episodes": len(episodes),
        "files": sum(len(episode.get("files", [])) for episode in episodes),
        "total_bytes": total_bytes,
        "total_gb": total_bytes / 1024.0**3,
    }


def build_download_records(episodes, output_root):
    output_root = Path(output_root).expanduser().resolve()
    records = []
    for episode in episodes:
        episode_rel_path = episode["episode_rel_path"]
        for file_info in episode["files"]:
            records.append(
                {
                    "episode_rel_path": episode_rel_path,
                    "object_name": file_info["object_name"],
                    "relative_path": file_info["relative_path"],
                    "size": int(file_info["size"]),
                    "destination": output_root / file_info["relative_path"],
                }
            )
    return records


def file_matches_expected_size(path, expected_size):
    path = Path(path)
    return path.exists() and path.is_file() and path.stat().st_size == int(expected_size)


def download_record(record, overwrite=False, timeout=120, chunk_size=1024 * 1024):
    destination = Path(record["destination"])
    expected_size = int(record["size"])
    if not overwrite and file_matches_expected_size(destination, expected_size):
        return {"status": "skipped", "path": str(destination), "bytes": expected_size}

    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_name(destination.name + ".part")
    if tmp_path.exists():
        tmp_path.unlink()

    request = urllib.request.Request(droid_raw_public_url(record["object_name"]), headers={"User-Agent": "vjepa2-droid"})
    with urllib.request.urlopen(request, timeout=timeout) as response, tmp_path.open("wb") as f:
        shutil.copyfileobj(response, f, length=chunk_size)

    actual_size = tmp_path.stat().st_size
    if actual_size != expected_size:
        tmp_path.unlink(missing_ok=True)
        raise IOError(
            f"Downloaded size mismatch for {record['relative_path']}: "
            f"expected {expected_size} bytes, got {actual_size} bytes"
        )

    os.replace(tmp_path, destination)
    return {"status": "downloaded", "path": str(destination), "bytes": expected_size}


def materialize_selected_episodes(episodes, output_root, workers=8, overwrite=False, download_fn=download_record):
    records = build_download_records(episodes, output_root)
    stats = {"downloaded": 0, "skipped": 0, "bytes_downloaded": 0}
    if not records:
        return stats

    max_workers = max(1, int(workers))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(download_fn, record, overwrite=overwrite) for record in records]
        for future in as_completed(futures):
            result = future.result()
            status = result["status"]
            stats[status] += 1
            if status == "downloaded":
                stats["bytes_downloaded"] += int(result.get("bytes", 0))
    return stats


def validate_materialized_subset(episodes, output_root):
    output_root = Path(output_root).expanduser().resolve()
    expected = summarize_selected_episodes(episodes)
    missing_files = []
    mismatched_files = []
    matched_files = 0
    matched_bytes = 0
    complete_episodes = 0

    for episode in episodes:
        episode_complete = True
        for file_info in episode["files"]:
            destination = output_root / file_info["relative_path"]
            expected_size = int(file_info["size"])
            if not destination.exists():
                missing_files.append(file_info["relative_path"])
                episode_complete = False
                continue
            actual_size = destination.stat().st_size
            if actual_size != expected_size:
                mismatched_files.append(
                    {
                        "relative_path": file_info["relative_path"],
                        "expected_size": expected_size,
                        "actual_size": actual_size,
                    }
                )
                episode_complete = False
                continue
            matched_files += 1
            matched_bytes += expected_size
        if episode_complete:
            complete_episodes += 1

    summary = {
        "expected": expected,
        "actual": {
            "episodes": complete_episodes,
            "files": matched_files,
            "total_bytes": matched_bytes,
            "total_gb": matched_bytes / 1024.0**3,
        },
        "missing_files": len(missing_files),
        "mismatched_files": len(mismatched_files),
        "sample_missing_files": missing_files[:20],
        "sample_mismatched_files": mismatched_files[:20],
        "is_complete": (matched_files == expected["files"]) and (complete_episodes == expected["episodes"]),
    }
    return summary


def create_manifests_from_materialized_subset(
    output_root,
    manifests_dir,
    qual_count=8,
    seed=239,
    qual_camera_view="left_mp4_path",
    qual_frames_per_clip=8,
    qual_fps=4,
    qual_video_reader_threads=-1,
    qual_validator=None,
):
    trajectories = discover_droid_trajectories(output_root)
    if qual_validator is None:
        qual_validator = lambda path: droid_trajectory_supports_clip_sampling(
            path,
            camera_view=qual_camera_view,
            frames_per_clip=qual_frames_per_clip,
            fps=qual_fps,
            video_reader_threads=qual_video_reader_threads,
        )
    train_paths, qual_paths = split_train_qual_manifests_with_validation(
        trajectories,
        qual_count=qual_count,
        seed=seed,
        validator=qual_validator,
    )
    manifests_dir = Path(manifests_dir).expanduser().resolve()
    train_manifest = write_manifest(train_paths, manifests_dir / "droid_train_paths.csv")
    qual_manifest = write_manifest(qual_paths, manifests_dir / "droid_qual_paths.csv")
    return {
        "manifest_dir": str(manifests_dir),
        "train_manifest": str(train_manifest),
        "qual_manifest": str(qual_manifest),
        "train_entries": len(train_paths),
        "qual_entries": len(qual_paths),
    }


def write_integrity_summary(
    *,
    selection_json,
    output_root,
    validation_summary,
    manifest_summary,
    download_summary,
    selection_summary_path=None,
):
    output_root = Path(output_root).expanduser().resolve()
    payload = {
        "selection_json": str(Path(selection_json).expanduser().resolve()),
        "output_root": str(output_root),
        "selection_summary_path": None if selection_summary_path is None else str(selection_summary_path),
        "download_summary": download_summary,
        "validation_summary": validation_summary,
        "manifest_summary": manifest_summary,
    }
    summary_path = output_root / "download_integrity_summary.json"
    with summary_path.open("w") as f:
        json.dump(payload, f, indent=2)
    return summary_path


def main():
    parser = argparse.ArgumentParser(description="Download a preselected DROID raw subset from selected_episodes.json.")
    parser.add_argument("--selection-json", required=True, help="Path to selected_episodes.json.")
    parser.add_argument("--output-root", required=True, help="Root directory for the materialized DROID subset.")
    parser.add_argument("--workers", type=int, default=16, help="Number of concurrent download workers.")
    parser.add_argument(
        "--manifests-dir",
        default=None,
        help="Directory for train/qual CSV manifests. Defaults to OUTPUT_ROOT/manifests.",
    )
    parser.add_argument("--qual-count", type=int, default=8, help="Number of trajectories in the qualitative split.")
    parser.add_argument("--seed", type=int, default=239, help="Seed for deterministic manifest splitting.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify files and regenerate manifests.")
    parser.add_argument("--overwrite", action="store_true", help="Force re-download even when file sizes match.")
    args = parser.parse_args()

    output_root = Path(args.output_root).expanduser().resolve()
    ensure_directory(output_root)

    episodes = load_selected_episodes(args.selection_json)
    selection_summary_path = Path(args.selection_json).expanduser().resolve().with_name("subset_selection_summary.json")

    download_summary = {"downloaded": 0, "skipped": 0, "bytes_downloaded": 0}
    if not args.verify_only:
        download_summary = materialize_selected_episodes(
            episodes,
            output_root=output_root,
            workers=args.workers,
            overwrite=args.overwrite,
        )

    validation_summary = validate_materialized_subset(episodes, output_root)
    if not validation_summary["is_complete"]:
        summary_path = write_integrity_summary(
            selection_json=args.selection_json,
            output_root=output_root,
            validation_summary=validation_summary,
            manifest_summary=None,
            download_summary=download_summary,
            selection_summary_path=selection_summary_path if selection_summary_path.exists() else None,
        )
        raise RuntimeError(f"DROID subset is incomplete. Wrote integrity summary to {summary_path}")

    manifests_dir = args.manifests_dir or (output_root / "manifests")
    manifest_summary = create_manifests_from_materialized_subset(
        output_root=output_root,
        manifests_dir=manifests_dir,
        qual_count=args.qual_count,
        seed=args.seed,
    )
    summary_path = write_integrity_summary(
        selection_json=args.selection_json,
        output_root=output_root,
        validation_summary=validation_summary,
        manifest_summary=manifest_summary,
        download_summary=download_summary,
        selection_summary_path=selection_summary_path if selection_summary_path.exists() else None,
    )

    print(json.dumps({"summary_path": str(summary_path), **manifest_summary, **download_summary}, indent=2))


if __name__ == "__main__":
    main()
