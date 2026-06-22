import torch

from src.charset import CharsetEncoder
from src.model import CRNN


def test_forward_output_shape():
    enc = CharsetEncoder("abcde")
    model = CRNN(num_classes=enc.num_classes, img_height=32)
    x = torch.rand(2, 1, 32, 128)
    out = model(x)
    expected_t = model.sequence_length(128)
    assert out.shape == (expected_t, 2, enc.num_classes)


def test_output_is_log_probabilities():
    enc = CharsetEncoder("abc")
    model = CRNN(num_classes=enc.num_classes, img_height=32)
    x = torch.rand(1, 1, 32, 128)
    out = model(x)
    probs = out.exp().sum(dim=2)
    assert torch.allclose(probs, torch.ones_like(probs), atol=1e-4)


def test_invalid_height_rejected():
    try:
        CRNN(num_classes=5, img_height=30)
        assert False, "expected ValueError"
    except ValueError:
        pass
