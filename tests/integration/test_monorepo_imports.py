"""Integration tests verifying monorepo package resolution and path alignment."""

import pathlib
import unittest

import acoustic_snn
from acoustic_snn.utils import config


class TestMonorepoLayout(unittest.TestCase):
    def test_project_root_resolves(self):
        self.assertTrue((config.PROJECT_ROOT / "snn" / "pyproject.toml").is_file())
        self.assertTrue((config.PROJECT_ROOT / "frontend" / "package.json").is_file())

    def test_consolidated_data_paths(self):
        self.assertTrue(config.ORIGINALS_DIR.is_dir())
        self.assertTrue(config.PREPARED_DIR.is_dir())
        self.assertTrue(config.MANIFEST_PATH.is_file())
        self.assertTrue(config.MFCC_EXAMPLES_DIR.is_dir())
        self.assertTrue(config.SPIKE_EXAMPLES_DIR.is_dir())

    def test_package_exports(self):
        self.assertIsNotNone(acoustic_snn.config)
        from acoustic_snn.networks import LIFClassifier
        from acoustic_snn.encoding import rate_encode, latency_encode
        from acoustic_snn.localization import gcc_phat, estimate_direction

        self.assertTrue(callable(LIFClassifier))
        self.assertTrue(callable(rate_encode))
        self.assertTrue(callable(latency_encode))
        self.assertTrue(callable(gcc_phat))
        self.assertTrue(callable(estimate_direction))


if __name__ == "__main__":
    unittest.main()
