"""Synthetic word image generator.

This renders short text strings into fixed height grayscale images using a
bundled PIL bitmap font. It is fully offline so tests need no downloads. The
images are deterministic given the same text, which makes overfitting tests
reliable.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font() -> ImageFont.ImageFont:
    """Load a font. Falls back to the PIL default bitmap font when no
    TrueType font is available, which keeps the generator offline."""
    try:
        # DejaVuSans ships with Pillow in most installs.
        return ImageFont.truetype("DejaVuSans.ttf", 28)
    except Exception:
        return ImageFont.load_default()


_FONT = _load_font()


def render_word(
    text: str,
    height: int = 32,
    width: int = 128,
    pad: int = 4,
) -> np.ndarray:
    """Render a single word into a (height, width) float32 array in [0, 1].

    Black text on a white background. The text is drawn at a fixed left
    offset so the same string always yields the same pixels.
    """
    if text == "":
        raise ValueError("text must be non empty")

    img = Image.new("L", (width, height), color=255)
    draw = ImageDraw.Draw(img)
    draw.text((pad, pad), text, fill=0, font=_FONT)

    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr


def make_dataset(
    words: List[str],
    height: int = 32,
    width: int = 128,
) -> Tuple[np.ndarray, List[str]]:
    """Render a list of words into a stacked (N, 1, H, W) float32 array.

    Returns the image tensor and the list of label strings in the same order.
    """
    images = []
    for w in words:
        arr = render_word(w, height=height, width=width)
        images.append(arr[None, :, :])  # add channel dim
    stacked = np.stack(images, axis=0).astype(np.float32)
    return stacked, list(words)
