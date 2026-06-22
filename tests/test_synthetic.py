import numpy as np

from src.synthetic import make_dataset, render_word


def test_render_shape_and_range():
    arr = render_word("hello", height=32, width=128)
    assert arr.shape == (32, 128)
    assert arr.dtype == np.float32
    assert arr.min() >= 0.0 and arr.max() <= 1.0


def test_render_is_deterministic():
    a = render_word("world")
    b = render_word("world")
    assert np.array_equal(a, b)


def test_render_has_dark_text_pixels():
    # white background with black text means some pixels are well below 1.0
    arr = render_word("text")
    assert arr.min() < 0.5


def test_make_dataset_stacks_with_channel():
    words = ["cat", "dog", "fish"]
    imgs, labels = make_dataset(words, height=32, width=128)
    assert imgs.shape == (3, 1, 32, 128)
    assert labels == words
