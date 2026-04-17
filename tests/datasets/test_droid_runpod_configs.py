import unittest
from pathlib import Path

import yaml


class TestDroidRunpodConfigs(unittest.TestCase):
    def test_raw_subset_config_has_integer_worker_count(self):
        config_path = Path("configs/train/vitg16/droid-raw-subset-60gb-runpod.yaml")
        config = yaml.safe_load(config_path.read_text())
        self.assertIsInstance(config["data"]["num_workers"], int)
        self.assertEqual(config["meta"]["checkpoint_keep_last"], 3)
        self.assertEqual(config["wandb"]["media_interval_minutes"], 30)

    def test_generic_runpod_config_num_workers_is_fixed(self):
        config_path = Path("configs/train/vitg16/droid-256px-8f-runpod.yaml")
        config = yaml.safe_load(config_path.read_text())
        self.assertIsInstance(config["data"]["num_workers"], int)
