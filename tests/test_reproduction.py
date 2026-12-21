import copy
import io
import tempfile
import hashlib
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from muse_repro.data import SCALARS, batches, convert_batch
from muse_repro.metrics import OfficialMetrics, evaluate_predictions, grouped_auc


def pair_auc(label, score, ties=0.5):
    positive = score[label == 1]
    negative = score[label == 0]
    if not len(positive) or not len(negative):
        return None
    difference = positive[:, None] - negative[None, :]
    return float(((difference > 0) + ties * (difference == 0)).mean())


class MetricTests(unittest.TestCase):
    def test_global_gauc_with_users_across_batches_and_ties(self):
        rng = np.random.default_rng(42)
        uid = rng.integers(0, 13, 300)
        label = rng.integers(0, 2, 300)
        score = rng.integers(0, 8, 300) / 8.0
        for ties in (0.0, 0.5):
            total, weighted = 0, 0.0
            for user in np.unique(uid):
                keep = uid == user
                auc = pair_auc(label[keep], score[keep], ties)
                if auc is not None:
                    total += keep.sum()
                    weighted += keep.sum() * auc
            measured = grouped_auc(uid, label, score, tie_weight=ties)
            self.assertAlmostEqual(measured["gauc"], weighted / total, places=14)
            self.assertEqual(measured["valid_impressions"], total)
        result = evaluate_predictions(uid, label, score)
        self.assertAlmostEqual(result["auc"], pair_auc(label, score), places=14)
        self.assertIsNone(grouped_auc(np.arange(5), np.zeros(5), np.ones(5))["gauc"])

    def test_split_user_is_evaluated_globally(self):
        uid = np.array([1, 2, 1, 2])
        label = np.array([0, 0, 1, 1])
        score = np.array([0.1, 0.1, 0.9, 0.9])
        official = OfficialMetrics()
        official.update(uid[:2], label[:2], score[:2])
        official.update(uid[2:], label[2:], score[2:])
        self.assertIsNone(official.result()["batch_gauc_strict_ties"])
        self.assertEqual(grouped_auc(uid, label, score)["gauc"], 1.0)

    def test_official_formulas_match_upstream(self):
        from muse_repro.model import ROOT
        from utils.utils import _confusion_matrix_at_thresholds, calc_auroc_gpu, calc_gauc_gpu
        uid = np.array([1, 1, 1, 2, 2, 2])
        y = np.array([0, 1, 1, 0, 1, 0])
        score = np.array([0.2, 0.2, 0.8, 0.7, 0.8, 0.1], dtype=np.float32)
        label = torch.from_numpy(np.stack([1 - y, y], axis=1))
        prop = torch.from_numpy(np.stack([1 - score, score], axis=1))
        official = OfficialMetrics()
        official.update(uid, y, score)
        expected = calc_gauc_gpu(label, prop, torch.from_numpy(uid))[0]
        self.assertAlmostEqual(official.result()["batch_gauc_strict_ties"], expected, places=6)
        threshold = torch.tensor(official.thresholds, dtype=torch.float32)
        matrix = _confusion_matrix_at_thresholds(label, prop, threshold)
        self.assertAlmostEqual(official.result()["auc_200_thresholds"], calc_auroc_gpu(*matrix), places=6)


class DataTests(unittest.TestCase):
    def make_fixture(self, directory):
        paths = []
        self.rows = []
        for shard in range(5):
            records = []
            for row in range(3 + shard):
                index = len(self.rows)
                length = (0, 3, 999, 1002)[index % 4]
                record = {key: index + 1 for key in SCALARS}
                record["150_2_180"] = list(range(1, length + 1))
                record["151_2_180"] = list(range(2, length + 2))
                record["label_0"] = [1 - index % 2, index % 2]
                records.append(record)
                self.rows.append(record)
            path = Path(directory) / f"train-shard-{shard:06d}.parquet"
            table = pa.Table.from_pylist(records)
            pq.write_table(table, path, row_group_size=2)
            paths.append(path)
        return paths

    def test_shards_tail_and_resume_at_every_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.make_fixture(directory)
            output = list(batches(paths, batch_size=4))
            self.assertEqual([len(x[0]["label"]) for x in output], [4] * 6 + [1])
            all_ids = torch.cat([x[0]["129_1"] for x in output])
            torch.testing.assert_close(all_ids, torch.arange(1, 26))
            for cursor in (0, 1, 4, 7, 12, 24, 25):
                remaining = list(batches(paths, batch_size=4, start_row=cursor))
                ids = torch.cat([x[0]["129_1"] for x in remaining]) if remaining else torch.empty(0, dtype=torch.int64)
                torch.testing.assert_close(ids, torch.arange(cursor + 1, 26))
            limited = list(batches(paths, batch_size=4, start_row=3, limit=7))
            self.assertEqual([x[1] for x in limited], [7, 10])

    def test_arrow_processing_matches_official(self):
        from muse_repro.model import ROOT
        from utils.muse_dataset import ParquetIterableDataset
        with tempfile.TemporaryDirectory() as directory:
            paths = self.make_fixture(directory)
            original = ParquetIterableDataset(directory, shuffle_shards=False)
            for path in paths:
                table = pq.read_table(path)
                converted = convert_batch(table.combine_chunks().to_batches()[0])
                frame = table.to_pandas()
                for index, (_, row) in enumerate(frame.iterrows()):
                    expected = original._process_row(row)
                    for key, value in expected.items():
                        torch.testing.assert_close(converted[key][index], torch.as_tensor(value))


class AccumulationResumeTests(unittest.TestCase):
    def test_sparseadam_weighted_tail_and_exact_resume(self):
        torch.manual_seed(42)
        embedding = torch.nn.Embedding(20, 4, sparse=True)
        dense = torch.nn.Linear(4, 1)
        ids = torch.tensor([1, 4, 1, 2, 9, 9, 4, 1, 2, 5, 8, 9, 1, 3, 2, 1, 6])
        target = torch.randn(17, 1)
        initial = copy.deepcopy((embedding.state_dict(), dense.state_dict()))
        def run(micro, resume=False):
            emb = torch.nn.Embedding(20, 4, sparse=True)
            net = torch.nn.Linear(4, 1)
            emb.load_state_dict(initial[0])
            net.load_state_dict(initial[1])
            sparse = torch.optim.SparseAdam(emb.parameters(), lr=0.002)
            adam = torch.optim.AdamW(net.parameters(), lr=0.0002)
            for start in range(0, len(ids), 8):
                count = min(8, len(ids) - start)
                for cursor in range(start, start + count, micro):
                    end = min(start + count, cursor + micro)
                    loss = (net(emb(ids[cursor:end])) - target[cursor:end]).square().mean()
                    (loss * ((end - cursor) / count)).backward()
                emb.weight.grad = emb.weight.grad.coalesce()
                sparse.step()
                adam.step()
                sparse.zero_grad(set_to_none=True)
                adam.zero_grad(set_to_none=True)
                if resume and start == 0:
                    checkpoint = io.BytesIO()
                    torch.save((emb.state_dict(), net.state_dict(), sparse.state_dict(), adam.state_dict(), start + count, torch.get_rng_state()), checkpoint)
                    checkpoint.seek(0)
                    saved = torch.load(checkpoint, weights_only=False)
                    emb = torch.nn.Embedding(20, 4, sparse=True)
                    net = torch.nn.Linear(4, 1)
                    sparse = torch.optim.SparseAdam(emb.parameters(), lr=0.002)
                    adam = torch.optim.AdamW(net.parameters(), lr=0.0002)
                    emb.load_state_dict(saved[0])
                    net.load_state_dict(saved[1])
                    sparse.load_state_dict(saved[2])
                    adam.load_state_dict(saved[3])
                    self.assertEqual(saved[4], 8)
                    torch.set_rng_state(saved[5])
            return emb, net, sparse
        full, accumulated, resumed = run(8), run(2), run(2, True)
        for reference, actual in ((full, accumulated), (accumulated, resumed)):
            for first, second in zip(reference[:2], actual[:2]):
                for a, b in zip(first.parameters(), second.parameters()):
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-7)
        torch.testing.assert_close(accumulated[0].weight, resumed[0].weight, rtol=0, atol=0)
        self.assertTrue(next(iter(resumed[2].state.values()))["exp_avg"].count_nonzero())


class DownloadTests(unittest.TestCase):
    def test_pinned_range_resume_and_sha256(self):
        from muse_repro.download import download_one
        payload = bytes(range(256)) * 256
        ranges = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_GET(self):
                self.server.requested_path = self.path
                header = self.headers.get("Range")
                ranges.append(header)
                start = int(header.removeprefix("bytes=").removesuffix("-")) if header else 0
                self.send_response(206 if header else 200)
                self.send_header("Content-Length", str(len(payload) - start))
                if header:
                    self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                self.end_headers()
                self.wfile.write(payload[start:])
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                directory = Path(directory)
                (directory / "train").mkdir()
                partial = directory / "train/file.parquet.partial"
                partial.write_bytes(payload[:12345])
                entry = {"path": "train/file.parquet", "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
                manifest = {"revision": "0123456789abcdef0123456789abcdef01234567"}
                download_one(entry, manifest, directory, f"http://127.0.0.1:{server.server_port}")
                self.assertEqual((directory / entry["path"]).read_bytes(), payload)
                self.assertEqual(ranges, ["bytes=12345-"])
                self.assertIn("/resolve/" + manifest["revision"] + "/", server.requested_path)
                self.assertTrue((directory / (entry["path"] + ".verified.json")).exists())
                # A changed existing file must remain available for investigation.
                (directory / entry["path"]).write_bytes(b"corrupted")
                with self.assertRaises(RuntimeError):
                    download_one(entry, manifest, directory, f"http://127.0.0.1:{server.server_port}")
                self.assertEqual((directory / entry["path"]).read_bytes(), b"corrupted")
        finally:
            server.shutdown()
            server.server_close()
            worker.join()


if __name__ == "__main__":
    unittest.main()
