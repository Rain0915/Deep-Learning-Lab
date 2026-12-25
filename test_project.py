import unittest

import numpy as np
import torch
from ae_mnist import AutoEncoder
from pca_mnist import pca_fit, pca_transform, pca_inverse
from sentiment import Vocab, RNNClassifier


class LabTest(unittest.TestCase):
    def test_pca_roundtrip(self):
        x = np.random.default_rng(42).normal(size=(20, 4))
        mu, basis, _ = pca_fit(x)
        z = pca_transform(x, mu, basis, 4)
        np.testing.assert_allclose(pca_inverse(z, mu, basis, 4), x, atol=1e-6)

    def test_models(self):
        x, z = AutoEncoder(2)(torch.rand(3, 784))
        self.assertEqual((x.shape[1], z.shape[1]), (784, 2))
        vocab = Vocab()
        vocab.build(["good good"])
        self.assertEqual(vocab.encode("!"), [1])
        for kind in ("rnn", "gru", "lstm"):
            model = RNNClassifier(vocab_size=3, embed_dim=8, hidden_dim=8, rnn_type=kind)
            self.assertEqual(tuple(model(torch.tensor([[2]]), torch.tensor([1])).shape), (1, 2))
