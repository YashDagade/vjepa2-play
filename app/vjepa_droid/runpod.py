import posixpath
import random
import shutil
from math import ceil
import json
import os
from pathlib import Path


VJEPA2_CHECKPOINT_URLS = {
    "vitl": "https://dl.fbaipublicfiles.com/vjepa2/vitl.pt",
    "vith": "https://dl.fbaipublicfiles.com/vjepa2/vith.pt",
    "vitg": "https://dl.fbaipublicfiles.com/vjepa2/vitg.pt",
    "vitg-384": "https://dl.fbaipublicfiles.com/vjepa2/vitg-384.pt",
    "vjepa2-ac-vitg": "https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt",
}

DROID_RAW_GCS_BUCKET = "gresearch"
DROID_RAW_GCS_PREFIX = "robotics/droid_raw"
DROID_RAW_DEFAULT_VERSION = "1.0.1"
DROID_RAW_REQUIRED_FILES = ("trajectory.h5",)


def droid_raw_release_prefix(version=DROID_RAW_DEFAULT_VERSION):
    version = str(version).strip("/")
    return f"{DROID_RAW_GCS_PREFIX}/{version}"


def droid_raw_public_url(object_name):
    object_name = str(object_name).lstrip("/")
    return f"https://storage.googleapis.com/{DROID_RAW_GCS_BUCKET}/{object_name}"


def droid_raw_manifest_url(version=DROID_RAW_DEFAULT_VERSION):
    return droid_raw_public_url(f"{droid_raw_release_prefix(version)}/manifest.json")


def droid_raw_manifest_path_to_episode_relpath(manifest_path):
    marker = "/r2d2_full_raw/"
    if marker in manifest_path:
        manifest_path = manifest_path.split(marker, 1)[1]
    manifest_path = str(manifest_path).strip("/")
    parts = manifest_path.split("/")
    if len(parts) < 5:
        raise ValueError(f"Could not parse DROID raw manifest path: {manifest_path}")
    return "/".join(parts[:4])


def droid_raw_episode_object_prefix(episode_rel_path, version=DROID_RAW_DEFAULT_VERSION):
    return f"{droid_raw_release_prefix(version)}/{str(episode_rel_path).strip('/')}/"


def droid_raw_relative_path(object_name, version=DROID_RAW_DEFAULT_VERSION):
    prefix = f"{droid_raw_release_prefix(version)}/"
    if not str(object_name).startswith(prefix):
        raise ValueError(f"Object name does not belong to DROID raw release {version}: {object_name}")
    return str(object_name)[len(prefix) :]


def droid_raw_episode_relpath_from_object_name(object_name, version=DROID_RAW_DEFAULT_VERSION):
    relative_path = droid_raw_relative_path(object_name, version=version)
    parts = relative_path.split("/")
    if len(parts) < 5:
        return None
    return "/".join(parts[:4])


def should_keep_droid_raw_object(object_name):
    object_name = str(object_name)
    basename = posixpath.basename(object_name)
    if basename == "trajectory.h5":
        return True
    if basename.startswith("metadata_") and basename.endswith(".json"):
        return True
    if "/recordings/MP4/" in object_name and basename.endswith(".mp4") and not basename.endswith("-stereo.mp4"):
        return True
    return False


def aggregate_droid_raw_episode_objects(items, version=DROID_RAW_DEFAULT_VERSION):
    aggregated = {}
    for item in items:
        object_name = item["name"]
        if not should_keep_droid_raw_object(object_name):
            continue

        episode_rel_path = droid_raw_episode_relpath_from_object_name(object_name, version=version)
        if episode_rel_path is None:
            continue

        episode = aggregated.setdefault(
            episode_rel_path,
            {
                "episode_rel_path": episode_rel_path,
                "files": [],
                "total_bytes": 0,
                "has_trajectory": False,
                "has_metadata": False,
                "mp4_count": 0,
            },
        )
        file_size = int(item.get("size", 0))
        episode["files"].append(
            {
                "object_name": object_name,
                "relative_path": droid_raw_relative_path(object_name, version=version),
                "size": file_size,
            }
        )
        episode["total_bytes"] += file_size
        basename = posixpath.basename(object_name)
        if basename == "trajectory.h5":
            episode["has_trajectory"] = True
        elif basename.startswith("metadata_") and basename.endswith(".json"):
            episode["has_metadata"] = True
        elif basename.endswith(".mp4"):
            episode["mp4_count"] += 1

    valid_episodes = []
    for episode in aggregated.values():
        if episode["has_trajectory"] and episode["has_metadata"] and episode["mp4_count"] > 0:
            episode["files"] = sorted(episode["files"], key=lambda file_info: file_info["relative_path"])
            valid_episodes.append(episode)
    return sorted(valid_episodes, key=lambda episode: episode["episode_rel_path"])


def select_droid_raw_episode_subset(episodes, max_bytes, seed=0):
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")

    shuffled = list(episodes)
    random.Random(seed).shuffle(shuffled)

    selected = []
    total_bytes = 0
    for episode in shuffled:
        episode_bytes = int(episode["total_bytes"])
        if episode_bytes <= 0:
            continue
        if total_bytes + episode_bytes > max_bytes:
            continue
        selected.append(episode)
        total_bytes += episode_bytes

    if not selected:
        raise RuntimeError("No DROID raw episodes fit within the configured byte budget.")
    return selected, total_bytes


def free_disk_gb(path):
    usage = shutil.disk_usage(Path(path).expanduser().resolve())
    return usage.free / 1024.0**3


def list_timestamped_checkpoints(folder):
    return sorted(Path(folder).glob("checkpoint_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)


def prune_timestamped_checkpoints(folder, keep_last):
    if keep_last is None:
        return []
    keep_last = int(keep_last)
    if keep_last < 0:
        raise ValueError("keep_last must be non-negative")

    removed = []
    for checkpoint_path in list_timestamped_checkpoints(folder)[keep_last:]:
        checkpoint_path.unlink(missing_ok=True)
        removed.append(str(checkpoint_path))
    return removed


def default_runpod_cleanup_targets(repo_root):
    repo_root = Path(repo_root).expanduser().resolve()
    targets = [
        repo_root / ".synthetic_droid",
        repo_root / "runs" / "droid_smoke_vitb16",
        repo_root / "wandb" / "latest-run",
        repo_root / "wandb" / "debug.log",
        repo_root / "wandb" / "debug-internal.log",
    ]
    targets.extend(sorted((repo_root / "wandb").glob("run-*")))
    return [target for target in targets if target.exists()]


def remove_paths(paths):
    removed = []
    for path in paths:
        path = Path(path)
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
            removed.append(str(path))
        elif path.exists() or path.is_symlink():
            path.unlink()
            removed.append(str(path))
    return removed


def discover_droid_trajectories(root_dir):
    root_path = Path(root_dir).expanduser().resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"DROID root does not exist: {root_path}")

    trajectories = []
    for trajectory_h5 in root_path.rglob("trajectory.h5"):
        traj_dir = trajectory_h5.parent
        recordings_dir = traj_dir / "recordings" / "MP4"
        has_json = any(p.suffix == ".json" for p in traj_dir.iterdir())
        if recordings_dir.exists() and has_json:
            trajectories.append(str(traj_dir))

    trajectories = sorted(set(trajectories))
    if not trajectories:
        raise RuntimeError(f"No DROID trajectories were found under: {root_path}")
    return trajectories


def split_train_qual_manifests(paths, qual_count=8, seed=0):
    if qual_count < 0:
        raise ValueError("qual_count must be non-negative")
    if qual_count >= len(paths):
        raise ValueError("qual_count must be smaller than the total number of discovered trajectories")

    shuffled = list(paths)
    random.Random(seed).shuffle(shuffled)
    qual_paths = sorted(shuffled[:qual_count])
    train_paths = sorted(shuffled[qual_count:])
    return train_paths, qual_paths


def droid_trajectory_supports_clip_sampling(
    trajectory_dir,
    camera_view="left_mp4_path",
    frames_per_clip=8,
    fps=4,
    video_reader_threads=-1,
):
    trajectory_dir = Path(trajectory_dir).expanduser().resolve()
    metadata_paths = sorted(trajectory_dir.glob("*.json"))
    if not metadata_paths:
        return False

    with metadata_paths[0].open("r") as f:
        metadata = json.load(f)
    if camera_view not in metadata:
        return False

    mp4_name = str(metadata[camera_view]).split("recordings/MP4/")[-1]
    video_path = trajectory_dir / "recordings" / "MP4" / mp4_name
    if not video_path.exists():
        return False

    from decord import VideoReader, cpu

    vr = VideoReader(str(video_path), num_threads=video_reader_threads, ctx=cpu(0))
    vfps = vr.get_avg_fps()
    vlen = len(vr)
    frame_step = ceil(vfps / fps)
    required_frames = int(frames_per_clip * frame_step)
    return vlen >= required_frames


def split_train_qual_manifests_with_validation(
    paths,
    qual_count=8,
    seed=0,
    validator=None,
):
    if qual_count < 0:
        raise ValueError("qual_count must be non-negative")
    if qual_count >= len(paths):
        raise ValueError("qual_count must be smaller than the total number of discovered trajectories")

    shuffled = list(paths)
    random.Random(seed).shuffle(shuffled)
    validator = validator or (lambda _path: True)

    qual_paths = []
    train_paths = []
    for path in shuffled:
        if len(qual_paths) < qual_count and validator(path):
            qual_paths.append(path)
        else:
            train_paths.append(path)

    if len(qual_paths) != qual_count:
        raise RuntimeError(
            f"Unable to build a qualitative split with {qual_count} valid trajectories; "
            f"only found {len(qual_paths)}."
        )

    return sorted(train_paths), sorted(qual_paths)


def write_manifest(paths, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        for path in paths:
            f.write(f"{path}\n")
    return output_path


def read_manifest(manifest_path):
    with open(manifest_path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def ensure_directory(path):
    os.makedirs(path, exist_ok=True)
    return path
