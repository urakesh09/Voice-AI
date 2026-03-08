import pytest
from metrics.wer import calculate_wer, normalize_text

def test_normalization():
    assert normalize_text("Hello, World!") == "hello world"
    assert normalize_text("Speech to text... evaluation.") == "speech to text evaluation"

def test_wer_identical():
    ref = "this is a test"
    hyp = "this is a test"
    assert calculate_wer(ref, hyp) == 0.0

def test_wer_diff():
    ref = "the quick brown fox"
    hyp = "the fast brown-fox"
    # "quick" -> "fast", "fox" -> "brownfox" (if normalized loosely)
    # but with our current normalization: "the fast brownfox"
    # let's check exactness
    assert calculate_wer(ref, hyp) > 0.0
