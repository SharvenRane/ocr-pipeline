"""Behavior tests for the core claims of the repo.

These overfit a tiny synthetic set on CPU and assert the CTC loss decreases and
greedy decoding reads a memorized sample correctly.
"""

import torch

from src.decode import greedy_decode
from src.synthetic import make_dataset
from src.train import overfit

ALPHABET = "abcdefghijklmnopqrstuvwxyz"
WORDS = ["cat", "dog", "bird"]


def test_ctc_loss_decreases_when_overfitting():
    _, _, losses = overfit(WORDS, ALPHABET, steps=800, lr=1e-3, seed=0)
    # average of the first few steps should be clearly above the last few
    early = sum(losses[:5]) / 5
    late = sum(losses[-5:]) / 5
    assert late < early
    # a tiny memorized set should drive the loss close to zero
    assert late < 0.1


def test_greedy_decode_reads_memorized_sample():
    model, encoder, _ = overfit(WORDS, ALPHABET, steps=800, lr=1e-3, seed=0)
    model.eval()

    images_np, labels = make_dataset(WORDS, height=32, width=128)
    images = torch.from_numpy(images_np)
    with torch.no_grad():
        log_probs = model(images)
    preds = greedy_decode(log_probs, encoder)

    assert preds == labels


def test_greedy_decode_single_word_exact():
    word = "hello"
    model, encoder, _ = overfit([word], ALPHABET, steps=800, lr=1e-3, seed=1)
    model.eval()
    images_np, _ = make_dataset([word], height=32, width=128)
    images = torch.from_numpy(images_np)
    with torch.no_grad():
        log_probs = model(images)
    pred = greedy_decode(log_probs, encoder)[0]
    assert pred == word
