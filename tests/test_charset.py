import pytest

from src.charset import CharsetEncoder


def test_blank_reserved_at_zero():
    enc = CharsetEncoder("abc")
    assert enc.BLANK_INDEX == 0
    assert 0 not in enc.index_to_char
    assert enc.num_classes == 4  # 3 chars + blank


def test_encode_decode_roundtrip():
    enc = CharsetEncoder("abcdef")
    ids = enc.encode("face")
    assert enc.decode_indices(ids) == "face"


def test_decode_skips_blank():
    enc = CharsetEncoder("ab")
    # insert a blank index in the middle
    ids = [enc.char_to_index["a"], enc.BLANK_INDEX, enc.char_to_index["b"]]
    assert enc.decode_indices(ids) == "ab"


def test_duplicate_alphabet_rejected():
    with pytest.raises(ValueError):
        CharsetEncoder("aab")


def test_unknown_char_rejected():
    enc = CharsetEncoder("abc")
    with pytest.raises(ValueError):
        enc.encode("z")
