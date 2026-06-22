"""Greedy CTC decoding.

The standard greedy rule takes the most likely class at every timestep, then
collapses runs of repeated classes, then drops the blank symbol. This recovers
the predicted string from the network log probabilities.
"""

from __future__ import annotations

from typing import List

import torch

from .charset import CharsetEncoder


def greedy_decode(log_probs: torch.Tensor, encoder: CharsetEncoder) -> List[str]:
    """Decode a (T, batch, num_classes) log prob tensor into strings.

    For each item in the batch this performs argmax over classes, collapses
    consecutive duplicates, removes blanks, and maps indices back to chars.
    """
    if log_probs.dim() != 3:
        raise ValueError("log_probs must be (T, batch, num_classes)")

    # best class per timestep, shape (T, batch)
    best = log_probs.argmax(dim=2)
    t, batch = best.shape

    results: List[str] = []
    for b in range(batch):
        path = best[:, b].tolist()
        collapsed: List[int] = []
        prev = None
        for idx in path:
            if idx != prev:
                collapsed.append(idx)
            prev = idx
        # drop blanks and map to characters
        no_blank = [i for i in collapsed if i != encoder.BLANK_INDEX]
        results.append(encoder.decode_indices(no_blank))
    return results
