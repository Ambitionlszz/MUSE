import tempfile
from pathlib import Path
import unittest
from unittest import mock

from muse_repro.common import atomic_json
from muse_repro.storage import tensor_bytes


class StorageTests(unittest.TestCase):
    def test_ephemeral_progress_has_no_blocking_fsync(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch("os.fsync") as sync:
            atomic_json(Path(directory)/"progress.json",{"step":1})
            sync.assert_not_called()
            atomic_json(Path(directory)/"checkpoint.json",{"step":1})
            self.assertEqual(sync.call_count,2)

    def test_tensor_byte_estimate(self):
        import torch
        self.assertEqual(tensor_bytes({"x":torch.zeros(2,3),"y":[torch.zeros(1,dtype=torch.int64)]}),32)

    def test_resume_key_tracks_config_and_revision(self):
        from muse_repro.common import identity

        config = {"method": "muse", "seed": 42, "esu_variant": "ta_only"}
        key = identity(config, "dataset-a")
        self.assertEqual(key, identity(dict(config), "dataset-a"))
        self.assertNotEqual(key, identity(config, "dataset-b"))
        self.assertNotEqual(key, identity({**config, "seed": 43}, "dataset-a"))

    def test_low_space_fails_without_waiting(self):
        from muse_repro.storage import write_budget

        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "full" / "experiment"
            directory.mkdir(parents=True)
            with self.assertRaises(OSError), write_budget(directory, 1 << 62, "checkpoint"):
                self.fail("write should be refused")
