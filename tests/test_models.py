import unittest

import torch

from models import MODELS, VARIANTS, make_model


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_branches_and_ablations(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                net = make_model("pharyn", variant).eval()
                image = torch.randn(1, 3, 56, 56)
                output = net(image)
                self.assertEqual(tuple(output.shape), (1, 1))
                output.sum().backward()
                for name, p in net.named_parameters():
                    self.assertIsNotNone(p.grad, name)

    def test_baselines(self):
        for name in MODELS:
            with self.subTest(name=name), torch.no_grad():
                net = make_model(name).eval()
                out = net(torch.zeros(1, 3, 224, 224))
                self.assertEqual(tuple(out.shape), (1, 1))
                self.assertTrue(torch.isfinite(out).all())

    def test_prose_depth(self):
        net = make_model("pharyn", depth=3)
        self.assertEqual(net.texture[-1].norm.normalized_shape, (96,))
