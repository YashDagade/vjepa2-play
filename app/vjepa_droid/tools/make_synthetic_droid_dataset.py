import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

from app.vjepa_droid.runpod import write_manifest


def make_video(video_path, num_frames=32, height=256, width=256, seed=0):
    rng = np.random.default_rng(seed)
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (width, height))
    for frame_idx in range(num_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        color = int(40 + (frame_idx / max(num_frames - 1, 1)) * 180)
        frame[:, :, 1] = color
        frame[:, :, 2] = (seed * 17 + frame_idx * 5) % 255
        cx = int(width * (frame_idx + 1) / (num_frames + 1))
        cy = int(height * (seed + 1) / 6)
        cv2.circle(frame, (cx, cy), 24, (255, 255, 255), -1)
        noise = rng.integers(0, 10, size=frame.shape, dtype=np.uint8)
        frame = np.clip(frame + noise, 0, 255)
        writer.write(frame)
    writer.release()


def make_h5(h5_path, num_frames=32, seed=0):
    time_axis = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)
    xyz = np.stack(
        [
            0.05 * np.sin(2 * np.pi * time_axis + seed),
            0.05 * np.cos(2 * np.pi * time_axis + seed),
            0.2 + 0.02 * time_axis,
        ],
        axis=1,
    ).astype(np.float32)
    angles = np.stack(
        [
            0.1 * time_axis,
            0.05 * np.sin(np.pi * time_axis),
            0.05 * np.cos(np.pi * time_axis),
        ],
        axis=1,
    ).astype(np.float32)
    gripper = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)
    extrinsics = np.zeros((num_frames, 6), dtype=np.float32)
    extrinsics[:, 2] = 0.5

    with h5py.File(h5_path, "w") as f:
        obs = f.create_group("observation")
        cam = obs.create_group("camera_extrinsics")
        cam.create_dataset("left_left", data=extrinsics)
        robot = obs.create_group("robot_state")
        robot.create_dataset("cartesian_position", data=np.concatenate([xyz, angles], axis=1))
        robot.create_dataset("gripper_position", data=gripper)


def main():
    parser = argparse.ArgumentParser(description="Create a tiny synthetic DROID-like dataset for smoke tests.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-trajectories", type=int, default=10)
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--qual-count", type=int, default=2)
    args = parser.parse_args()

    root = Path(args.output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    train_paths = []
    qual_paths = []
    for idx in range(args.num_trajectories):
        traj_dir = root / f"traj_{idx:03d}"
        mp4_dir = traj_dir / "recordings" / "MP4"
        mp4_dir.mkdir(parents=True, exist_ok=True)
        video_path = mp4_dir / "left.mp4"
        make_video(video_path, num_frames=args.num_frames, height=args.height, width=args.width, seed=idx)
        make_h5(traj_dir / "trajectory.h5", num_frames=args.num_frames, seed=idx)
        with open(traj_dir / "metadata.json", "w") as f:
            json.dump({"left_mp4_path": "recordings/MP4/left.mp4"}, f)

        if idx < args.qual_count:
            qual_paths.append(str(traj_dir))
        else:
            train_paths.append(str(traj_dir))

    manifests_dir = root / "manifests"
    write_manifest(train_paths, manifests_dir / "droid_train_paths.csv")
    write_manifest(qual_paths, manifests_dir / "droid_qual_paths.csv")
    print(f"Created synthetic dataset at {root}")


if __name__ == "__main__":
    main()
