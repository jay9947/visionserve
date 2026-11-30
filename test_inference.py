import pytest
from inference import predict
def test_high_confidence():
    assert predict(0.95) == "Accepted"

def test_low_confidence():
    assert predict(0.40) == "Human Review"

def test_boundary():
    assert predict(0.80) == "Accepted"

def test_invalid_input():
    with pytest.raises(ValueError):
        predict(1.5)
