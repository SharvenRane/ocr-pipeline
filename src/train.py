"""Training helpers for overfitting a tiny CRNN on synthetic words.

These functions are small and deterministic so unit tests can overfit a handful
of images on CPU in a few seconds and verify that the CTC loss falls and that
greedy decoding reads a memorized sample.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn

from .charset import CharsetEncoder
from .model import CRNN
from .synthetic import make_dataset


def build_ctc_targets(
    labels: List[str], encoder: CharsetEncoder
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Flatten label strings into the (targets, target_lengths) CTC expects."""
    flat: List[int] = []
    lengths: List[int] = []
    for text in labels:
        ids = encoder.encode(text)
        flat.extend(ids)
        lengths.append(len(ids))
    targets = torch.tensor(flat, dtype=torch.long)
    target_lengths = torch.tensor(lengths, dtype=torch.long)
    return targets, target_lengths


def overfit(
    words: List[str],
    alphabet: str,
    steps: int = 200,
    lr: float = 1e-3,
    img_height: int = 32,
    img_width: int = 128,
    seed: int = 0,
) -> Tuple[CRNN, CharsetEncoder, List[float]]:
    """Overfit a CRNN on a small fixed set of synthetic words.

    Returns the trained model, the encoder, and the list of loss values at each
    step so callers can assert that the loss decreased.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    encoder = CharsetEncoder(alphabet)
    images_np, labels = make_dataset(words, height=img_height, width=img_width)
    images = torch.from_numpy(images_np)

    model = CRNN(num_classes=encoder.num_classes, img_height=img_height)
    model.train()

    criterion = nn.CTCLoss(blank=encoder.BLANK_INDEX, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    targets, target_lengths = build_ctc_targets(labels, encoder)

    batch = images.shape[0]
    seq_len = model.sequence_length(img_width)
    input_lengths = torch.full((batch,), seq_len, dtype=torch.long)

    losses: List[float] = []
    for _ in range(steps):
        optimizer.zero_grad()
        log_probs = model(images)  # (T, B, C)
        loss = criterion(log_probs, targets, input_lengths, target_lengths)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    return model, encoder, losses
