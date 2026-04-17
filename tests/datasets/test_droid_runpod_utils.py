import tempfile
import unittest
from pathlib import Path

from app.vjepa_droid.runpod import (
    aggregate_droid_raw_episode_objects,
    default_runpod_cleanup_targets,
    droid_raw_manifest_path_to_episode_relpath,
    prune_timestamped_checkpoints,
    select_droid_raw_episode_subset,
    split_train_qual_manifests,
    split_train_qual_manifests_with_validation,
)


class TestDroidRunpodUtils(unittest.TestCase):
    def test_split_train_qual_manifests_is_deterministic(self):
        paths = [f"/tmp/traj_{idx}" for idx in range(10)]
        train_a, qual_a = split_train_qual_manifests(paths, qual_count=3, seed=7)
        train_b, qual_b = split_train_qual_manifests(paths, qual_count=3, seed=7)
        self.assertEqual(train_a, train_b)
        self.assertEqual(qual_a, qual_b)
        self.assertEqual(len(train_a), 7)
        self.assertEqual(len(qual_a), 3)
        self.assertEqual(set(train_a).intersection(set(qual_a)), set())

    def test_split_train_qual_manifests_rejects_bad_qual_count(self):
        with self.assertRaises(ValueError):
            split_train_qual_manifests(["/tmp/traj"], qual_count=1, seed=0)

    def test_split_train_qual_manifests_with_validation_replaces_invalid_candidates(self):
        paths = [f"/tmp/traj_{idx}" for idx in range(6)]
        invalid = {paths[0], paths[2]}
        train_paths, qual_paths = split_train_qual_manifests_with_validation(
            paths,
            qual_count=2,
            seed=0,
            validator=lambda path: path not in invalid,
        )
        self.assertEqual(len(qual_paths), 2)
        self.assertTrue(all(path not in invalid for path in qual_paths))
        self.assertEqual(set(train_paths).intersection(set(qual_paths)), set())

    def test_droid_raw_manifest_path_to_episode_relpath(self):
        manifest_path = "/mnt/fsx/surajnair/datasets/r2d2_full_raw/IPRL/success/2023-10-07/demo_a/trajectory_im128.h5"
        relpath = droid_raw_manifest_path_to_episode_relpath(manifest_path)
        self.assertEqual(relpath, "IPRL/success/2023-10-07/demo_a")

    def test_aggregate_droid_raw_episode_objects_filters_stereo_and_svo(self):
        items = [
            {
                "name": "robotics/droid_raw/1.0.1/IPRL/success/2023-10-07/demo_a/metadata_demo_a.json",
                "size": "100",
            },
            {
                "name": "robotics/droid_raw/1.0.1/IPRL/success/2023-10-07/demo_a/trajectory.h5",
                "size": "200",
            },
            {
                "name": "robotics/droid_raw/1.0.1/IPRL/success/2023-10-07/demo_a/recordings/MP4/22008760.mp4",
                "size": "300",
            },
            {
                "name": "robotics/droid_raw/1.0.1/IPRL/success/2023-10-07/demo_a/recordings/MP4/22008760-stereo.mp4",
                "size": "999",
            },
            {
                "name": "robotics/droid_raw/1.0.1/IPRL/success/2023-10-07/demo_a/recordings/SVO/22008760.svo",
                "size": "999",
            },
        ]
        episodes = aggregate_droid_raw_episode_objects(items, version="1.0.1")
        self.assertEqual(len(episodes), 1)
        self.assertEqual(episodes[0]["episode_rel_path"], "IPRL/success/2023-10-07/demo_a")
        self.assertEqual(episodes[0]["total_bytes"], 600)
        self.assertEqual(len(episodes[0]["files"]), 3)

    def test_select_droid_raw_episode_subset_is_deterministic_and_budgeted(self):
        episodes = [
            {"episode_rel_path": "a", "total_bytes": 4},
            {"episode_rel_path": "b", "total_bytes": 5},
            {"episode_rel_path": "c", "total_bytes": 6},
            {"episode_rel_path": "d", "total_bytes": 7},
        ]
        selected_a, total_a = select_droid_raw_episode_subset(episodes, max_bytes=12, seed=13)
        selected_b, total_b = select_droid_raw_episode_subset(episodes, max_bytes=12, seed=13)
        self.assertEqual([episode["episode_rel_path"] for episode in selected_a], [episode["episode_rel_path"] for episode in selected_b])
        self.assertEqual(total_a, total_b)
        self.assertLessEqual(total_a, 12)

    def test_prune_timestamped_checkpoints_keeps_latest_n(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            for idx in range(4):
                checkpoint = tmpdir / f"checkpoint_20260412_08050{idx}.pt"
                checkpoint.write_text(str(idx))
            removed = prune_timestamped_checkpoints(tmpdir, keep_last=2)
            remaining = sorted(path.name for path in tmpdir.glob("checkpoint_*.pt"))
            self.assertEqual(len(removed), 2)
            self.assertEqual(len(remaining), 2)

    def test_default_runpod_cleanup_targets_only_returns_generated_paths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir)
            (repo_root / ".synthetic_droid").mkdir()
            (repo_root / "runs" / "droid_smoke_vitb16").mkdir(parents=True)
            (repo_root / "wandb" / "run-123").mkdir(parents=True)
            (repo_root / "wandb" / "latest-run").write_text("latest")
            targets = default_runpod_cleanup_targets(repo_root)
            target_names = sorted(target.name for target in targets)
            self.assertEqual(target_names, [".synthetic_droid", "droid_smoke_vitb16", "latest-run", "run-123"])
