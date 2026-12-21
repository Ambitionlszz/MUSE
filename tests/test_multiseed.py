from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from muse_repro import multiseed


class MultiSeedTests(unittest.TestCase):
    def test_fifteen_distinct_runs_match_cli(self):
        from muse_repro.ablation import VARIANTS
        from muse_repro.run import parse_args

        jobs = multiseed.FULL_RUNS
        self.assertEqual(len({job.directory for job in jobs}), 15)
        self.assertEqual({job.variant for job in jobs}, set(VARIANTS))
        self.assertEqual(jobs[0].directory.name, "muse_seed42")
        for job in jobs:
            args = parse_args(["--method", "muse", "--seed", str(job.seed), "--esu-variant", job.variant])
            self.assertEqual(job, multiseed.Run(args.esu_variant, args.seed))
            self.assertNotEqual(job.directory, multiseed.Run(job.variant, job.seed, smoke=True).directory)
        for method in ("muse", "din", "sim-hard", "sim-soft", "dien"):
            self.assertEqual(parse_args(["--method", method]).seed, 42)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            parse_args(["--method", "din", "--esu-variant", "ta_only"])

    def test_statistics_require_three_seeds(self):
        self.assertIsNone(multiseed.seed_statistics({42: 0.0, 43: 1.0}))
        self.assertEqual(multiseed.seed_statistics({42: 0.0, 43: 1.0, 44: 2.0}),
                         {"mean": 1.0, "sample_std": 1.0})

    def test_initialization_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(multiseed, "OUT", Path(directory)):
            output = Path(directory)
            embedding = torch.nn.Embedding(4, 3)
            dense = torch.nn.BatchNorm1d(3)
            multiseed.verify_initialization(output, 43, "first", embedding, dense)
            multiseed.verify_initialization(output, 43, "second", embedding, dense)
            dense.weight.detach().zero_()
            with self.assertRaisesRegex(ValueError, "initialization differs"):
                multiseed.verify_initialization(output, 43, "third", embedding, dense)

    def test_contrasts_pair_before_aggregation(self):
        def fixture(job):
            value = job.seed + int(job.variant == "sa_ta_simtier")
            return {"metrics": {metric: value for metric in multiseed.METRICS}}

        with tempfile.TemporaryDirectory() as directory, patch.object(multiseed, "OUT", Path(directory)):
            with patch.object(multiseed, "validate_result", side_effect=fixture), patch.object(multiseed, "validate_predictions"):
                summary = multiseed.summarize()
            self.assertEqual(summary["runs_complete"], 15)
            paired = summary["paired_contrasts"]["MUSE - TA + SimTier"]["gauc"]
            self.assertEqual(paired["statistics"], {"mean": 1.0, "sample_std": 0.0})
