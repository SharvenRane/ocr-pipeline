"""OCR pipeline: a small CRNN trained with CTC loss on synthetic word images."""

from .charset import CharsetEncoder
from .decode import greedy_decode
from .model import CRNN
from .synthetic import make_dataset, render_word
from .train import build_ctc_targets, overfit

__all__ = [
    "CharsetEncoder",
    "greedy_decode",
    "CRNN",
    "make_dataset",
    "render_word",
    "build_ctc_targets",
    "overfit",
]
