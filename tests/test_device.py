import pytest

from proj.device import pick_device


def test_pick_device():
    assert pick_device("cpu") == "cpu"
    assert pick_device() in ("cuda", "mps", "cpu")
    with pytest.raises(ValueError):
        pick_device("tpu")
