"""Character set and label encoding for CTC training.

The CTC blank token is reserved at index 0. Every real character maps to an
index starting at 1. Encoding turns a string into a list of integer indices,
and decoding turns indices back into a string.
"""

from __future__ import annotations

from typing import List


class CharsetEncoder:
    """Maps characters to integer indices and back.

    Index 0 is always the CTC blank. Real characters occupy indices 1..N.
    """

    BLANK_INDEX = 0

    def __init__(self, alphabet: str):
        if len(alphabet) == 0:
            raise ValueError("alphabet must be non empty")
        if len(set(alphabet)) != len(alphabet):
            raise ValueError("alphabet contains duplicate characters")

        self.alphabet = alphabet
        # index 0 reserved for blank, so characters start at 1
        self.char_to_index = {ch: i + 1 for i, ch in enumerate(alphabet)}
        self.index_to_char = {i + 1: ch for i, ch in enumerate(alphabet)}

    @property
    def num_classes(self) -> int:
        """Total class count including the blank symbol."""
        return len(self.alphabet) + 1

    def encode(self, text: str) -> List[int]:
        """Turn a string into a list of class indices (no blanks inserted)."""
        try:
            return [self.char_to_index[ch] for ch in text]
        except KeyError as exc:
            raise ValueError(f"character {exc} not in alphabet") from exc

    def decode_indices(self, indices: List[int]) -> str:
        """Turn a flat list of indices into a string, skipping blanks."""
        chars = []
        for idx in indices:
            if idx == self.BLANK_INDEX:
                continue
            chars.append(self.index_to_char[idx])
        return "".join(chars)
