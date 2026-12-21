import unittest

import numpy as np
import pyarrow as pa
import torch
from torch import nn

from muse_repro.dien import AUGRUCell, DIEN, DIENForward, compact_histories, sample_negative_pairs
from muse_repro.dien_data import append_positive_pairs


class DIENTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(42)

    def test_augru_matches_reference_retention_gate(self):
        cell = AUGRUCell(4).double()
        value, state = torch.randn(5, 4, dtype=torch.float64), torch.randn(5, 4, dtype=torch.float64)
        attention = torch.rand(5, 1, dtype=torch.float64)
        joined = torch.cat((value, state), -1)
        gates = (joined @ cell.gates.weight.T + cell.gates.bias).sigmoid()
        reset, retention = gates[:, :4], gates[:, 4:]
        candidate = (torch.cat((value, reset * state), -1) @ cell.candidate.weight.T + cell.candidate.bias).tanh()
        expected = (1 - attention) * retention * state + (1 - (1 - attention) * retention) * candidate
        torch.testing.assert_close(cell(value, state, attention), expected)
        torch.testing.assert_close(cell(value, state, torch.ones_like(attention)), candidate)
        torch.autograd.gradcheck(cell, (value.requires_grad_(), state.requires_grad_(), attention.requires_grad_()))

    def test_padding_empty_sequences_and_auxiliary_gradients(self):
        dim, batch, steps = 4, 4, 6
        model = DIEN(dim)
        lengths = torch.tensor([0, 1, 3, 6])
        history = torch.randn(batch, steps, 2 * dim)
        target = torch.randn(batch, 2 * dim)
        static = torch.randn(batch, 7 * dim + 3 * (dim // 2))
        label = torch.eye(2)[torch.tensor([0, 1, 0, 1])]
        model.eval()
        loss, scores = model(static, target, history, lengths, label)
        changed = history.clone()
        for index, length in enumerate(lengths):
            changed[index, length:] = torch.randn_like(changed[index, length:]) * 1000
        _, expected = model(static, target, changed, lengths, label)
        torch.testing.assert_close(scores, expected)
        self.assertTrue(torch.isfinite(loss))
        torch.testing.assert_close(scores.sum(-1), torch.ones(batch))
        model.train()
        loss, _ = model(static, target, history, lengths, label, torch.randn_like(history), torch.ones(batch, steps, dtype=torch.bool))
        loss.backward()
        for name in ("extractor.weight_ih_l0", "attention.0.weight", "evolution.gates.weight", "auxiliary.1.weight"):
            gradient = dict(model.named_parameters())[name].grad
            self.assertIsNotNone(gradient, name)
            self.assertTrue(torch.isfinite(gradient).all(), name)
            self.assertGreater(float(gradient.abs().sum()), 0, name)

    def test_compaction_preserves_item_category_chronology(self):
        items = torch.tensor([[0, 7, 0, 8, 9], [0, 0, 0, 0, 0]])
        categories = torch.tensor([[0, 3, 0, 4, 5], [0, 0, 0, 0, 0]])
        item, category, lengths = compact_histories(items, categories)
        torch.testing.assert_close(item, torch.tensor([[7, 8, 9, 0, 0], [0, 0, 0, 0, 0]]))
        torch.testing.assert_close(category, torch.tensor([[3, 4, 5, 0, 0], [0, 0, 0, 0, 0]]))
        torch.testing.assert_close(lengths, torch.tensor([3, 0]))

    def test_negative_sampling_pairs_collisions_and_rng_resume(self):
        pool = torch.tensor([[1, 7], [2, 8], [3, 9]], dtype=torch.int32)
        positive = torch.tensor([[1, 2, 3]] * 30)
        state = torch.get_rng_state()
        pairs, valid = sample_negative_pairs(pool, positive)
        self.assertTrue((pairs[..., 0][valid] != positive[valid]).all())
        self.assertTrue((pairs[..., 1] == pairs[..., 0] + 6).all())
        torch.set_rng_state(state)
        repeat, repeat_valid = sample_negative_pairs(pool, positive)
        torch.testing.assert_close(pairs, repeat)
        torch.testing.assert_close(valid, repeat_valid)
        _, valid = sample_negative_pairs(torch.tensor([[1, 7], [1, 7]], dtype=torch.int32), torch.ones(2, 3, dtype=torch.int32))
        self.assertFalse(valid.any())

    def test_population_uses_only_positive_known_training_pairs(self):
        record = pa.RecordBatch.from_pylist([
            {"205": 10, "206": 4, "label_0": [0, 1]},
            {"205": 20, "206": 5, "label_0": [1, 0]},
            {"205": 10, "206": 4, "label_0": [0, 1]},
            {"205": 99, "206": 4, "label_0": [0, 1]},
        ])
        pairs = append_positive_pairs(record, np.array([10, 20]), np.array([4, 5]))
        np.testing.assert_array_equal(pairs, [[1, 1], [1, 1]])

    def test_forward_and_sparseadam_update_with_small_vocab(self):
        dim = 4
        class Embedding(nn.Module):
            def __init__(self):
                super().__init__()
                names = ("129_1", "130_1", "130_2", "130_3", "130_4", "130_5", "150_2_180", "151_2_180", "213", "214")
                self.embedding_layers = nn.ModuleDict({name: nn.Embedding(64, dim // 2 if name in ("130_3", "130_4", "130_5") else dim, sparse=True, padding_idx=0) for name in names})
                self.negative_pairs = torch.tensor([[i, i % 7 + 1] for i in range(1, 60)], dtype=torch.int32)
            def lookup(self, name, value):
                return value.int()
            def forward(self, raw):
                return {name: self.embedding_layers[{"205": "150_2_180", "206": "151_2_180"}.get(name, name)](value.int()) for name, value in raw.items()}
        embedding, model = Embedding(), DIEN(dim)
        raw = {name: torch.arange(1, 9) for name in ("129_1", "130_1", "130_2", "130_3", "130_4", "130_5", "205", "206", "213", "214")}
        raw["150_2_180"] = torch.tensor([[0, 0, 1, 2, 3, 4]] * 8)
        raw["151_2_180"] = torch.tensor([[0, 0, 3, 4, 5, 6]] * 8)
        raw["label"] = torch.eye(2)[torch.arange(8) % 2]
        forward = DIENForward({"keep_top": 6}, embedding, model)
        sparse = torch.optim.SparseAdam(embedding.parameters(), lr=0.002)
        dense = torch.optim.AdamW(model.parameters(), lr=0.0002)
        before = embedding.embedding_layers["150_2_180"].weight.detach().clone()
        loss, scores = forward(raw)
        loss.backward()
        self.assertTrue(torch.isfinite(scores).all())
        self.assertTrue(embedding.embedding_layers["150_2_180"].weight.grad.is_sparse)
        sparse.step()
        dense.step()
        self.assertFalse(torch.equal(before, embedding.embedding_layers["150_2_180"].weight))
        self.assertTrue(sparse.state)
        model.eval()
        with torch.no_grad():
            loss, score = forward(raw)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(score.shape, (8, 2))


if __name__ == "__main__":
    unittest.main()
