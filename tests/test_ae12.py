"""Sanity tests. Run with:  pytest -q   (no dataset needed)"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ae12 import (ConvBottleneckAE, DeepConvAE, DenseAE, HandoutConvAE, TrainConfig, count_parameters,  # noqa: E402
                  image_metrics, train_autoencoder)
from ae12.probes import probe_sets  # noqa: E402


def test_handout_model_matches_keras_and_has_no_real_bottleneck():
    m = HandoutConvAE()
    assert count_parameters(m) == 74_497
    assert m.encode(torch.rand(2, 1, 28, 28)).shape == (2, 3136)  # 7*7*64 numbers > 784 input pixels


def test_all_models_reconstruct_input_shape_in_range():
    x = torch.rand(3, 1, 28, 28)
    for m in (HandoutConvAE(), DenseAE((), 32), DenseAE(), ConvBottleneckAE(16), DeepConvAE(32)):
        out = m.eval()(x)
        assert out.shape == x.shape and out.min() >= 0 and out.max() <= 1
        if hasattr(m, "encode") and not isinstance(m, HandoutConvAE):
            assert m.encode(x).shape == (3, m.code_size)


def test_probe_images():
    p = probe_sets(torch.rand(300, 1, 28, 28))
    for X in p.values():
        assert X.shape[1:] == (1, 28, 28) and X.min() >= 0 and X.max() <= 1
    assert p["shapes"].sum() > 0


def test_training_reduces_loss():
    torch.manual_seed(0)
    X = (torch.rand(256, 1, 28, 28) > 0.7).float()
    h = train_autoencoder(ConvBottleneckAE(8), X, X[:32], TrainConfig(epochs=3, batch_size=32), verbose=False)
    assert h.loss[-1] < h.loss[0]
    assert image_metrics(X, X)["ssim"] > 0.999
