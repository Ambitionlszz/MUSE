import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from analysis import base, bootstrap, group_analysis


class AnalysisTests(unittest.TestCase):
    def test_synthetic_groups_and_paired_bootstrap(self):
        base.validate_rank_reference()
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            np.save(root / "test_items.npy", [1, 1, 2, 2])
            np.save(root / "train_frequency_items.npy", [1])
            np.save(root / "train_frequency_counts.npy", [4])
            np.save(root / "test_history_lengths.npy", [49, 50, 999, 1000])
            with patch.object(group_analysis, "OUT", root):
                frequency, lengths = group_analysis.groups()
                np.testing.assert_array_equal(frequency[1], [1, 1, 0, 0])
                np.testing.assert_array_equal(lengths[1], [1, 2, 4, 5])
            for method in base.METHODS:
                score = 2 if method == "muse" else 1
                np.savez(root / f"user_stats_{method}.npz", uid=[1, 2], denominator=[2, 2], contribution=[score, score])
            with patch.object(bootstrap, "OUT", root), patch.object(base, "OUT", root):
                bootstrap.main()
            comparisons = base.read(root / "bootstrap_results.json")["comparisons"]
            self.assertEqual(len(comparisons), 4)
            for row in comparisons:
                self.assertEqual(row["ci95"], [0.5, 0.5])
