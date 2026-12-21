import random
import unittest

import numpy as np
import torch

from muse_repro.ablation import ESUMUSE, VARIANTS
from muse_repro.model import MUSE_DIN


def seed():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


def inputs(batch=4):
    generator = torch.Generator().manual_seed(51)
    tensor = lambda *shape: torch.randn(shape, generator=generator)
    user = [tensor(batch, width) for width in (16, 16, 16, 8, 8, 8)]
    ad = [tensor(batch, 16) for _ in range(4)] + [tensor(batch, 128)]
    long = [tensor(batch, 50, 16), tensor(batch, 50, 16), tensor(batch, 50, 128)]
    short = [tensor(batch, 50, 16), tensor(batch, 50, 16), tensor(batch, 50, 128)]
    labels = torch.nn.functional.one_hot(torch.arange(batch) % 2, 2).float()
    return user, ad, long, short, labels


class AblationTests(unittest.TestCase):
    def test_template_initialization_identical(self):
        seed()
        reference = MUSE_DIN({"method": "muse", "use_aux_loss": False}, D=16).state_dict()
        for variant in VARIANTS:
            seed()
            model = ESUMUSE({"method": "muse", "use_aux_loss": False, "esu_variant": variant})
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, reference[key]), (variant, key))

    def test_shared_muse_weights_exact_forward_and_gradient(self):
        seed()
        reference = MUSE_DIN({"method": "muse", "use_aux_loss": False}, D=16)
        variant = ESUMUSE({"method": "muse", "use_aux_loss": False, "esu_variant": "sa_ta_simtier"})
        variant.load_state_dict(reference.state_dict())
        data = inputs()
        a, pa = reference(*data)
        b, pb = variant(*data)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(pa, pb, rtol=0, atol=0)
        a.sum().backward()
        b.sum().backward()
        for (name, old), (_, new) in zip(reference.named_parameters(), variant.named_parameters()):
            self.assertEqual(old.grad is None, new.grad is None, name)
            if old.grad is not None:
                torch.testing.assert_close(old.grad, new.grad, rtol=0, atol=0, msg=name)

    def test_disabled_slots_and_common_background(self):
        seed()
        data = inputs()
        captured = {}
        models = {}
        for variant in VARIANTS:
            seed()
            model = ESUMUSE({"method": "muse", "use_aux_loss": False, "esu_variant": variant})
            model.fc_tower.register_forward_pre_hook(lambda module, args, key=variant: captured.__setitem__(key, args[0].detach().clone()))
            loss, prediction = model(*data)
            loss.sum().backward()
            self.assertTrue(torch.isfinite(prediction).all())
            models[variant] = model
        reference = captured["sa_ta_simtier"]
        for variant, features in captured.items():
            self.assertEqual(features.shape, (4, 308))
            torch.testing.assert_close(features[:, :32], reference[:, :32], rtol=0, atol=0)
            torch.testing.assert_close(features[:, 64:286], reference[:, 64:286], rtol=0, atol=0)
            if not VARIANTS[variant][1]:
                self.assertEqual(int(torch.count_nonzero(features[:, 286:])), 0)
                self.assertIsNone(models[variant].all_seq_image_res.module_lists[1].emb.grad)
            if VARIANTS[variant][0] is None:
                self.assertEqual(int(torch.count_nonzero(features[:, 32:64])), 0)
                self.assertTrue(all(p.grad is None for p in models[variant].uni_att_v2.parameters()))

    def test_ta_is_qkv_silu_dot_without_semantic_fusion(self):
        seed()
        model = ESUMUSE({"method": "muse", "use_aux_loss": False, "esu_variant": "ta_only"})
        q, fact = torch.randn(2, 1, 32), torch.randn(2, 50, 32)
        module = model.uni_att_v2
        observed = module(q, fact)
        # NumPy recomputes projections and attention independently of the layer's forward.
        project = lambda x, part: x @ part.linears[0].weight.detach().numpy().T + part.linears[0].bias.detach().numpy()
        silu = lambda x: x / (1 + np.exp(-x))
        query = silu(project(q.numpy(), module.query_layers[0]))
        key = silu(project(fact.numpy(), module.fact_layers[0]))
        value = silu(project(fact.numpy(), module.value_layers[0]))
        score = key @ query.swapaxes(-1, -2)
        weight = np.exp(score - score.max(axis=1, keepdims=True))
        weight = weight / weight.sum(axis=1, keepdims=True) + 1e-7
        expected = (value.swapaxes(-1, -2) @ weight).squeeze(-1)
        np.testing.assert_allclose(observed.detach().numpy(), expected, rtol=2e-5, atol=2e-6)
