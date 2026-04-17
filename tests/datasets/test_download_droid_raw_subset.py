import tempfile
import unittest
from pathlib import Path

from app.vjepa_droid.tools.download_droid_raw_subset import (
    create_manifests_from_materialized_subset,
    materialize_selected_episodes,
    summarize_selected_episodes,
    validate_materialized_subset,
)


class TestDownloadDroidRawSubset(unittest.TestCase):
    def setUp(self):
        self.episodes = [
            {
                "episode_rel_path": "Lab/success/2023-01-01/demo_a",
                "total_bytes": 13,
                "files": [
                    {
                        "object_name": "robotics/droid_raw/1.0.1/Lab/success/2023-01-01/demo_a/metadata_demo_a.json",
                        "relative_path": "Lab/success/2023-01-01/demo_a/metadata_demo_a.json",
                        "size": 2,
                    },
                    {
                        "object_name": "robotics/droid_raw/1.0.1/Lab/success/2023-01-01/demo_a/recordings/MP4/100.mp4",
                        "relative_path": "Lab/success/2023-01-01/demo_a/recordings/MP4/100.mp4",
                        "size": 5,
                    },
                    {
                        "object_name": "robotics/droid_raw/1.0.1/Lab/success/2023-01-01/demo_a/trajectory.h5",
                        "relative_path": "Lab/success/2023-01-01/demo_a/trajectory.h5",
                        "size": 6,
                    },
                ],
            },
            {
                "episode_rel_path": "Lab/success/2023-01-01/demo_b",
                "total_bytes": 12,
                "files": [
                    {
                        "object_name": "robotics/droid_raw/1.0.1/Lab/success/2023-01-01/demo_b/metadata_demo_b.json",
                        "relative_path": "Lab/success/2023-01-01/demo_b/metadata_demo_b.json",
                        "size": 2,
                    },
                    {
                        "object_name": "robotics/droid_raw/1.0.1/Lab/success/2023-01-01/demo_b/recordings/MP4/101.mp4",
                        "relative_path": "Lab/success/2023-01-01/demo_b/recordings/MP4/101.mp4",
                        "size": 4,
                    },
                    {
                        "object_name": "robotics/droid_raw/1.0.1/Lab/success/2023-01-01/demo_b/trajectory.h5",
                        "relative_path": "Lab/success/2023-01-01/demo_b/trajectory.h5",
                        "size": 6,
                    },
                ],
            },
        ]

    def test_summarize_selected_episodes_counts_files_and_bytes(self):
        summary = summarize_selected_episodes(self.episodes)
        self.assertEqual(summary["episodes"], 2)
        self.assertEqual(summary["files"], 6)
        self.assertEqual(summary["total_bytes"], 25)

    def test_validate_materialized_subset_reports_missing_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            summary = validate_materialized_subset(self.episodes, tmpdir)
            self.assertFalse(summary["is_complete"])
            self.assertEqual(summary["missing_files"], 6)
            self.assertEqual(summary["actual"]["episodes"], 0)

    def test_materialize_and_manifest_subset(self):
        def fake_download(record, overwrite=False):
            destination = Path(record["destination"])
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"x" * int(record["size"]))
            return {"status": "downloaded", "path": str(destination), "bytes": int(record["size"])}

        with tempfile.TemporaryDirectory() as tmpdir:
            download_summary = materialize_selected_episodes(
                self.episodes,
                output_root=tmpdir,
                workers=2,
                download_fn=fake_download,
            )
            self.assertEqual(download_summary["downloaded"], 6)
            self.assertEqual(download_summary["skipped"], 0)
            self.assertEqual(download_summary["bytes_downloaded"], 25)

            validation_summary = validate_materialized_subset(self.episodes, tmpdir)
            self.assertTrue(validation_summary["is_complete"])
            self.assertEqual(validation_summary["actual"]["episodes"], 2)
            self.assertEqual(validation_summary["actual"]["files"], 6)

            manifests = create_manifests_from_materialized_subset(
                tmpdir,
                Path(tmpdir) / "manifests",
                qual_count=1,
                seed=239,
                qual_validator=lambda _path: True,
            )
            self.assertEqual(manifests["train_entries"], 1)
            self.assertEqual(manifests["qual_entries"], 1)
            self.assertTrue(Path(manifests["train_manifest"]).exists())
            self.assertTrue(Path(manifests["qual_manifest"]).exists())


if __name__ == "__main__":
    unittest.main()
